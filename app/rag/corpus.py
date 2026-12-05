"""Everything one RAG configuration searches over, built lazily from one document.

A `Corpus` is (document, chunking, embedder, vector database). Its chunk index is built up front;
the extra structures some RAG types need -- BM25, the sentence index, parent/child chunks,
hypothetical questions, section summaries -- are built the first time a strategy asks for them.

Embeddings and LLM-made artifacts are cached through `ArtifactCache` (S3 in AWS, a folder
locally), so a document is embedded once per chunking/embedder and LLM indexing is paid once.
Vector databases are rebuilt per warm instance from the cached vectors, and that build time is
reported, so the database comparison is honest.
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from app.llm import LLM, LLMUnavailableError, parse_json
from app.rag import chunking
from app.rag.models import Embedder
from app.rag.stores import VectorStore, make_store
from app.rag.types import Chunk, Document, Trace

# Some LLM indexing runs in batches inside a request; stop starting new batches after this many
# seconds so a request stays well under API Gateway's 29 s limit. Unfinished work continues on
# the next request (whatever was done is cached).
LLM_INDEX_BUDGET_SECONDS = 14.0
QUESTION_BATCH = 12
QUESTIONS_PER_CHUNK = 3
SUMMARY_BATCH = 12


class ArtifactCache(Protocol):
    def get(self, name: str) -> bytes | None: ...

    def put(self, name: str, data: bytes) -> None: ...


class MemoryCache:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    def get(self, name: str) -> bytes | None:
        return self.items.get(name)

    def put(self, name: str, data: bytes) -> None:
        self.items[name] = data


def _npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _from_npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


@dataclass
class Index:
    """Units (chunks, sentences, questions...) plus a vector store over them."""

    units: list[Chunk]
    store: VectorStore
    build_ms: float

    def search(self, vector: np.ndarray, k: int, where: Any = None) -> list[tuple[Chunk, float]]:
        by_id = {u.id: u for u in self.units}
        return [(by_id[i], s) for i, s in self.store.search(vector, k, where) if i in by_id]


@dataclass
class Corpus:
    doc: Document
    chunking: str
    embedder: Embedder
    db: str
    cache: ArtifactCache
    chunks: list[Chunk] = field(init=False)
    stats: dict[str, Any] = field(default_factory=dict)
    _indexes: dict[str, Index] = field(default_factory=dict)
    _bm25: Any = None
    _parents: list[Chunk] | None = None

    def __post_init__(self) -> None:
        self.chunks = chunking.chunk(self.doc, self.chunking)
        self.main = self._index(
            "chunks", self.chunks, f"vectors/{self.embedder.spec.key}/{self.chunking}.npy"
        )

    # --- vector indexes ---------------------------------------------------------------------

    def _vectors(self, texts: list[str], cache_name: str) -> np.ndarray:
        if cached := self.cache.get(cache_name):
            vectors = _from_npy(cached)
            if len(vectors) == len(texts):
                return vectors
        started = time.perf_counter()
        vectors = self.embedder.embed(texts)
        self.stats[f"embed_ms:{cache_name}"] = round((time.perf_counter() - started) * 1000, 1)
        self.cache.put(cache_name, _npy(vectors))
        return vectors

    def _index(
        self, name: str, units: list[Chunk], cache_name: str, texts: list[str] | None = None
    ) -> Index:
        vectors = self._vectors(texts or [u.text for u in units], cache_name)
        store = make_store(self.db)
        started = time.perf_counter()
        store.build(
            [u.id for u in units],
            vectors,
            [{"section_id": u.section_id, "page": u.page} for u in units],
        )
        index = Index(units, store, round((time.perf_counter() - started) * 1000, 1))
        self._indexes[name] = index
        return index

    def close(self) -> None:
        for index in self._indexes.values():
            index.store.close()

    @property
    def index_build_ms(self) -> float:
        return round(sum(i.build_ms for i in self._indexes.values()), 1)

    # --- lazily built structures ------------------------------------------------------------

    def bm25(self) -> Any:
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        return self._bm25

    def sentence_index(self) -> Index:
        if "sentences" not in self._indexes:
            units = chunking.sentences(self.doc)
            self._index("sentences", units, f"vectors/{self.embedder.spec.key}/sentences.npy")
        return self._indexes["sentences"]

    def parents(self) -> list[Chunk]:
        self.child_index()
        return self._parents or []

    def child_index(self) -> Index:
        if "children" not in self._indexes:
            parents, children = chunking.parent_child(self.doc)
            self._parents = parents
            self._index("children", children, f"vectors/{self.embedder.spec.key}/children.npy")
        return self._indexes["children"]

    def question_index(self, llm: LLM, trace: Trace) -> Index | None:
        """Hypothetical-question indexing (multi-vector): up to QUESTIONS_PER_CHUNK LLM-written
        questions per chunk, each embedded as its own unit pointing back at the chunk
        (`parent_id`), so a query is matched question-to-question. The chunk text itself stays
        searchable through the main index; the retriever fuses both. Returns None while no
        chunk has questions yet (no LLM, or the budget ran out before the first batch)."""
        if "questions" in self._indexes:
            return self._indexes["questions"]
        if stale := self._indexes.pop("questions-partial", None):
            stale.store.close()
        name = f"llm/questions-multi/{self.chunking}.json"
        questions: dict[str, list[str]] = json.loads(self.cache.get(name) or b"{}")
        missing = [c for c in self.chunks if str(c.id) not in questions]
        if missing:
            started = time.perf_counter()
            with trace.step("index: write hypothetical questions", f"{len(missing)} chunks"):
                for i in range(0, len(missing), QUESTION_BATCH):
                    if time.perf_counter() - started > LLM_INDEX_BUDGET_SECONDS:
                        break
                    batch = missing[i : i + QUESTION_BATCH]
                    try:
                        questions.update(_write_questions(llm, batch, trace))
                    except (LLMUnavailableError, ValueError):
                        break
            self.cache.put(name, json.dumps(questions).encode())
        units = [
            Chunk(
                id=c.id * QUESTIONS_PER_CHUNK + j,
                text=q,
                start=c.start,
                end=c.end,
                page=c.page,
                section_id=c.section_id,
                parent_id=c.id,
            )
            for c in self.chunks
            for j, q in enumerate(questions.get(str(c.id), [])[:QUESTIONS_PER_CHUNK])
        ]
        complete = sum(1 for c in self.chunks if str(c.id) in questions)
        self.stats["questions_indexed"] = f"{complete}/{len(self.chunks)}"
        if not units:
            return None
        texts = [u.text for u in units]
        key = (
            f"vectors/{self.embedder.spec.key}/questions-multi-{self.chunking}-{_digest(texts)}.npy"
        )
        index = self._index("questions", units, key)
        if complete < len(self.chunks):
            del self._indexes["questions"]  # rebuild next time, once more questions exist
            self._indexes["questions-partial"] = index
        return index

    def summary_index(self, llm: LLM, trace: Trace) -> Index:
        """Hierarchical indexing: one LLM summary per section, searched before the chunks."""
        if "summaries" in self._indexes:
            return self._indexes["summaries"]
        if stale := self._indexes.pop("summaries-partial", None):
            stale.store.close()
        name = "llm/summaries.json"
        summaries: dict[str, str] = json.loads(self.cache.get(name) or b"{}")
        sections = list(self.doc.sections)
        missing = [s for s in sections if str(s.id) not in summaries]
        if missing:
            started = time.perf_counter()
            with trace.step("index: summarise sections", f"{len(missing)} sections"):
                for i in range(0, len(missing), SUMMARY_BATCH):
                    if time.perf_counter() - started > LLM_INDEX_BUDGET_SECONDS:
                        break
                    try:
                        summaries.update(
                            _summarise(llm, self.doc, missing[i : i + SUMMARY_BATCH], trace)
                        )
                    except (LLMUnavailableError, ValueError):
                        break
            self.cache.put(name, json.dumps(summaries).encode())
        units = [
            Chunk(
                id=s.id,
                text=f"{s.title}: "
                + (summaries.get(str(s.id)) or self.doc.text[s.start : s.start + 600]),
                start=s.start,
                end=s.end,
                page=self.doc.page_at(s.start),
                section_id=s.id,
            )
            for s in sections
        ]
        done = sum(1 for s in sections if str(s.id) in summaries)
        self.stats["sections_summarised"] = f"{done}/{len(sections)}"
        key = f"vectors/{self.embedder.spec.key}/summaries-{_digest([u.text for u in units])}.npy"
        index = self._index("summaries", units, key)
        if done < len(sections):
            del self._indexes["summaries"]
            self._indexes["summaries-partial"] = index
        return index


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _digest(texts: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\x1f".join(texts).encode()).hexdigest()[:12]


def _write_questions(llm: LLM, chunks: list[Chunk], trace: Trace) -> dict[str, list[str]]:
    excerpts = "\n\n".join(f"<{c.id}>\n{c.text[:700]}" for c in chunks)
    reply = llm.complete(
        "You index document passages for search. For each passage, write "
        f"{QUESTIONS_PER_CHUNK} short, different questions that the passage answers, each about "
        "a different fact where possible, in the words a reader would use. Reply with JSON "
        'only: {"<id>": ["question", ...], ...} with every passage id.',
        excerpts,
        trace,
        max_tokens=45 * QUESTIONS_PER_CHUNK * len(chunks),
    )
    data = parse_json(reply)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    wanted = {str(c.id) for c in chunks}
    out: dict[str, list[str]] = {}
    for key, value in data.items():
        items = value if isinstance(value, list) else [value]
        kept = [str(q)[:300] for q in items if str(q).strip()][:QUESTIONS_PER_CHUNK]
        if str(key) in wanted and kept:
            out[str(key)] = kept
    return out


def _summarise(llm: LLM, doc: Document, sections: list[Any], trace: Trace) -> dict[str, str]:
    blocks = "\n\n".join(
        f"<{s.id}> {s.title}\n{doc.text[s.start : min(s.end, s.start + 1500)]}" for s in sections
    )
    reply = llm.complete(
        "Summarise each document section in one or two plain sentences that name its main "
        'topics. Reply with JSON only: {"<id>": "summary", ...} with every section id.',
        blocks,
        trace,
        max_tokens=70 * len(sections),
    )
    data = parse_json(reply)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    wanted = {str(s.id) for s in sections}
    return {str(k): str(v)[:500] for k, v in data.items() if str(k) in wanted and str(v).strip()}
