"""Where uploaded documents and their derived artifacts live, and how they get deleted.

In AWS: one private S3 bucket (`DOCS_BUCKET`), one prefix per document: `docs/<id>/doc.json` plus
cached embeddings and LLM artifacts. Locally: the same layout under `.data/docs/`.

A document is deleted an hour after upload: the API refuses older ones, a scheduled sweep
(`sweep`, run every 15 minutes by EventBridge) deletes them, and an S3 lifecycle rule removes
anything older than a day as a backstop. Ids are random UUIDv4s: knowing one is the only way in.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from app.core.config import settings
from app.rag.types import Document, Section

UUID4 = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"


class DocumentExpiredError(LookupError):
    """Unknown, expired or deleted document."""


class Backend(Protocol):
    def get(self, key: str) -> bytes | None: ...

    def put(self, key: str, data: bytes) -> None: ...

    def delete_prefix(self, prefix: str) -> None: ...

    def list_docs(self) -> dict[str, float]:
        """doc id -> created timestamp (epoch seconds)."""
        ...


class LocalBackend:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("bad key")
        return path

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.exists() else None

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self._path(prefix), ignore_errors=True)

    def list_docs(self) -> dict[str, float]:
        docs = self.root / "docs"
        if not docs.exists():
            return {}
        return {
            p.name: (p / "doc.json").stat().st_mtime
            for p in docs.iterdir()
            if (p / "doc.json").exists()
        }


class S3Backend:
    def __init__(self, bucket: str) -> None:
        import boto3

        self.bucket = bucket
        self.s3 = boto3.client("s3")

    def get(self, key: str) -> bytes | None:
        from botocore.exceptions import ClientError

        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                return None
            raise

    def put(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ServerSideEncryption="AES256")

    def delete_prefix(self, prefix: str) -> None:
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": keys, "Quiet": True})

    def list_docs(self) -> dict[str, float]:
        docs: dict[str, float] = {}
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix="docs/"):
            for obj in page.get("Contents", []):
                parts = obj["Key"].split("/")
                if len(parts) == 3 and parts[2] == "doc.json":
                    docs[parts[1]] = obj["LastModified"].timestamp()
        return docs


class DocCache:
    """ArtifactCache for one document's prefix."""

    def __init__(self, backend: Backend, prefix: str) -> None:
        self.backend = backend
        self.prefix = prefix

    def get(self, name: str) -> bytes | None:
        return self.backend.get(f"{self.prefix}/{name}")

    def put(self, name: str, data: bytes) -> None:
        self.backend.put(f"{self.prefix}/{name}", data)


class DocStore:
    def __init__(self, backend: Backend) -> None:
        self.backend = backend

    def create(self, doc: Document) -> tuple[str, float]:
        doc_id = str(uuid.uuid4())
        created = time.time()
        body = {
            "name": doc.name,
            "text": doc.text,
            "page_starts": list(doc.page_starts),
            "sections": [asdict(s) for s in doc.sections],
            "created": created,
        }
        self.backend.put(f"docs/{doc_id}/doc.json", json.dumps(body).encode())
        return doc_id, created + settings.DOC_TTL_SECONDS

    def load(self, doc_id: str) -> tuple[Document, float]:
        raw = self.backend.get(f"docs/{doc_id}/doc.json")
        if raw is None:
            raise DocumentExpiredError(doc_id)
        body = json.loads(raw)
        expires = float(body["created"]) + settings.DOC_TTL_SECONDS
        if time.time() > expires:
            self.delete(doc_id)
            raise DocumentExpiredError(doc_id)
        doc = Document(
            body["name"],
            body["text"],
            tuple(body["page_starts"]),
            tuple(Section(**s) for s in body["sections"]),
        )
        return doc, expires

    def cache(self, doc_id: str) -> DocCache:
        return DocCache(self.backend, f"docs/{doc_id}")

    def delete(self, doc_id: str) -> None:
        self.backend.delete_prefix(f"docs/{doc_id}/")

    def sweep(self, now: float | None = None) -> int:
        """Delete every document older than the TTL. Returns how many were deleted."""
        now = time.time() if now is None else now
        expired = [
            d
            for d, created in self.backend.list_docs().items()
            if now - created > settings.DOC_TTL_SECONDS
        ]
        for doc_id in expired:
            self.delete(doc_id)
        return len(expired)


class DirCache:
    """ArtifactCache over a plain folder (sample artifacts, the benchmark)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def get(self, name: str) -> bytes | None:
        path = self.directory / name
        return path.read_bytes() if path.is_file() else None

    def put(self, name: str, data: bytes) -> None:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class LayeredCache:
    """Read-only bundled artifacts first (sample docs ship pre-embedded in the image), then a
    writable cache for anything computed at runtime."""

    def __init__(self, bundled: Path) -> None:
        self.bundled = bundled
        self.memory: dict[str, bytes] = {}

    def get(self, name: str) -> bytes | None:
        path = self.bundled / name
        if path.is_file():
            return path.read_bytes()
        return self.memory.get(name)

    def put(self, name: str, data: bytes) -> None:
        self.memory[name] = data


_store: DocStore | None = None


def get_store() -> DocStore:
    global _store
    if _store is None:
        backend: Backend = (
            S3Backend(settings.DOCS_BUCKET)
            if settings.DOCS_BUCKET
            else LocalBackend(settings.LOCAL_STORE_DIR)
        )
        _store = DocStore(backend)
    return _store
