"""Five in-process vector databases behind one small interface.

Each adapter builds a cosine-similarity index over unit vectors and supports the two metadata
filters the pipeline needs (a set of section ids, a page range), using each database's own
filtering. All run inside the Lambda process at no cost: there's no server to run or pay for.

- numpy: one matrix-vector product. The baseline: exact, and nothing to install.
- faiss: Meta's library, IndexFlatIP (exact inner product) wrapped in an id map.
- usearch: Unum's USearch HNSW graph (approximate), the index type most vector databases use.
- lancedb: Lance columnar tables in /tmp, exact (flat) search without an ANN index at this size.
- qdrant: Qdrant's local mode (`:memory:`), the same API as a Qdrant server.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

VECTOR_DBS = {
    "numpy": "NumPy (exact, matrix product)",
    "faiss": "FAISS (IndexFlatIP)",
    "usearch": "USearch (HNSW graph)",
    "lancedb": "LanceDB (Lance tables in /tmp)",
    "qdrant": "Qdrant (local mode)",
}


@dataclass(frozen=True)
class Filter:
    section_ids: frozenset[int] | None = None
    page_min: int | None = None
    page_max: int | None = None

    def allows(self, payload: dict[str, Any]) -> bool:
        if self.section_ids is not None and payload.get("section_id") not in self.section_ids:
            return False
        page = int(payload.get("page", 0))
        if self.page_min is not None and page < self.page_min:
            return False
        return not (self.page_max is not None and page > self.page_max)

    @property
    def empty(self) -> bool:
        return self.section_ids is None and self.page_min is None and self.page_max is None


class VectorStore(Protocol):
    kind: str

    def build(
        self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]
    ) -> None: ...

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]: ...

    def close(self) -> None: ...


class NumpyStore:
    kind = "numpy"

    def build(self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        self.ids = np.array(ids)
        self.vectors = vectors.astype(np.float32)
        self.payloads = payloads

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]:
        scores = self.vectors @ query.astype(np.float32)
        if where and not where.empty:
            mask = np.array([where.allows(p) for p in self.payloads], dtype=bool)
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(self.ids[i]), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def close(self) -> None:
        pass


class FaissStore:
    kind = "faiss"

    def build(self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        import faiss

        self.payloads = dict(zip(ids, payloads, strict=True))
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
        self.index.add_with_ids(
            np.ascontiguousarray(vectors, dtype=np.float32), np.array(ids, dtype=np.int64)
        )

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]:
        import faiss

        params = None
        if where and not where.empty:
            allowed = np.array(
                [i for i, p in self.payloads.items() if where.allows(p)], dtype=np.int64
            )
            if allowed.size == 0:
                return []
            selector = faiss.IDSelectorBatch(allowed)
            params = faiss.SearchParameters(sel=selector)  # ty: ignore[unknown-argument]
        scores, ids = self.index.search(
            np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32), k, params=params
        )
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def close(self) -> None:
        pass


class USearchStore:
    """USearch (Unum): an HNSW graph index, the approximate-nearest-neighbour structure most vector
    databases use. Metadata filters are applied to an over-fetched candidate list, falling back
    to scanning the whole graph when the filter is narrow."""

    kind = "usearch"

    def build(self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        from usearch.index import Index

        self.payloads = dict(zip(ids, payloads, strict=True))
        # Search breadth well above the defaults: at a few hundred vectors that costs microseconds
        # and keeps recall near exact. Single-threaded inserts make the graph reproducible.
        self.index = Index(
            ndim=vectors.shape[1],
            metric="cos",
            dtype="f32",
            connectivity=16,
            expansion_add=128,
            expansion_search=128,
        )
        self.index.add(
            np.array(ids, dtype=np.uint64),
            np.ascontiguousarray(vectors, dtype=np.float32),
            threads=1,
        )

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]:
        size = len(self.index)
        if size == 0:
            return []
        filtered = where is not None and not where.empty
        count = min(size, k * 10 if filtered else k)
        while True:
            matches = self.index.search(query.astype(np.float32), count)
            results = [
                (int(key), 1.0 - float(distance))
                for key, distance in zip(matches.keys, matches.distances, strict=True)
                if not filtered or (where is not None and where.allows(self.payloads[int(key)]))
            ]
            if len(results) >= k or count >= size:
                return results[:k]
            count = size

    def close(self) -> None:
        pass


class LanceStore:
    kind = "lancedb"

    def build(self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        import lancedb

        # Lambda's only writable path is /tmp; tempfile uses it there.
        self.directory = tempfile.mkdtemp(prefix="lance-")
        self.db = lancedb.connect(self.directory)
        rows = [
            {
                "id": int(i),
                "vector": vectors[n].tolist(),
                "section_id": _int(p.get("section_id")),
                "page": int(p["page"]),
            }
            for n, (i, p) in enumerate(zip(ids, payloads, strict=True))
        ]
        self.table = self.db.create_table("chunks", data=rows)

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]:
        search = self.table.search(query.tolist())
        search = search.distance_type("cosine").limit(k)  # ty: ignore[missing-attribute]
        clauses = []
        if where and where.section_ids is not None:
            ids = ", ".join(str(int(s)) for s in sorted(where.section_ids)) or "-2"
            clauses.append(f"section_id IN ({ids})")
        if where and where.page_min is not None:
            clauses.append(f"page >= {int(where.page_min)}")
        if where and where.page_max is not None:
            clauses.append(f"page <= {int(where.page_max)}")
        if clauses:
            search = search.where(" AND ".join(clauses), prefilter=True)
        return [(int(r["id"]), 1.0 - float(r["_distance"])) for r in search.to_list()]

    def close(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


class QdrantStore:
    kind = "qdrant"

    def build(self, ids: list[int], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        from qdrant_client import QdrantClient, models

        self.models = models
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "chunks",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self.client.upload_points(
            "chunks",
            [
                models.PointStruct(
                    id=int(i),
                    vector=vectors[n].tolist(),
                    payload={"section_id": _int(p.get("section_id")), "page": int(p["page"])},
                )
                for n, (i, p) in enumerate(zip(ids, payloads, strict=True))
            ],
        )

    def search(
        self, query: np.ndarray, k: int, where: Filter | None = None
    ) -> list[tuple[int, float]]:
        models = self.models
        must: list[Any] = []
        if where and where.section_ids is not None:
            must.append(
                models.FieldCondition(
                    key="section_id", match=models.MatchAny(any=sorted(where.section_ids))
                )
            )
        if where and (where.page_min is not None or where.page_max is not None):
            must.append(
                models.FieldCondition(
                    key="page", range=models.Range(gte=where.page_min, lte=where.page_max)
                )
            )
        result = self.client.query_points(
            "chunks",
            query=query.tolist(),
            limit=k,
            query_filter=models.Filter(must=must) if must else None,
        )
        return [(int(p.id), float(p.score)) for p in result.points]

    def close(self) -> None:
        self.client.close()


def _int(value: Any) -> int:
    return -1 if value is None else int(value)


_STORES: dict[str, type] = {
    "numpy": NumpyStore,
    "faiss": FaissStore,
    "usearch": USearchStore,
    "lancedb": LanceStore,
    "qdrant": QdrantStore,
}


def make_store(kind: str) -> VectorStore:
    if kind not in _STORES:
        raise ValueError(f"unknown vector database: {kind}")
    return _STORES[kind]()
