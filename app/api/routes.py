"""HTTP endpoints. Each handler finishes well inside API Gateway's 29 s limit: an evaluation is
driven by the client one question at a time, so the UI can show progress and nothing needs a
background job queue."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi import Path as PathParam

from app import samples
from app.core.config import settings
from app.eval import testset
from app.eval.metrics import judge
from app.eval.runner import RagConfig, evaluate_one, hits_json, run_question
from app.llm import DailyCap, LLMUnavailableError, get_llm
from app.rag.chunking import CHUNKING
from app.rag.corpus import ArtifactCache, Corpus
from app.rag.ingest import IngestError, load
from app.rag.models import EMBEDDERS, get_embedder
from app.rag.stores import VECTOR_DBS
from app.rag.strategies import RAG_TYPES
from app.rag.synthesis import SYNTHESIS
from app.rag.types import Document
from app.schemas import AskIn, DocumentOut, EvaluateIn, RowOut, TestsetOut
from app.storage import UUID4, DocumentExpiredError, LayeredCache, get_store

router = APIRouter()

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "eval" / "questions.json"
# Pre-built artifacts for the sample documents (embeddings, LLM-written questions and summaries),
# produced by training/benchmark.py and baked into the image, so samples cost no LLM calls.
SAMPLE_ARTIFACTS = ROOT / "data" / "sample_artifacts"
REPORT = ROOT / "reports" / "metrics.json"

DocId = Annotated[
    str, PathParam(pattern=rf"^(?:{UUID4[1:-1]}|sample-[a-z-]{{3,40}})$", max_length=48)
]

upload_cap = DailyCap()

UNAVAILABLE = "That document isn't available any more (uploads are deleted after an hour)."


# --- documents and their corpora --------------------------------------------------------------


def _resolve(doc_id: str) -> tuple[Document, ArtifactCache, float | None]:
    if doc_id.startswith("sample-"):
        slug = doc_id.removeprefix("sample-")
        try:
            return samples.document(slug), _sample_cache(slug), None
        except KeyError as error:
            raise HTTPException(404, "Unknown sample document.") from error
    store = get_store()
    try:
        doc, expires = store.load(doc_id)
    except DocumentExpiredError as error:
        raise HTTPException(404, UNAVAILABLE) from error
    return doc, store.cache(doc_id), expires


_sample_caches: dict[str, LayeredCache] = {}


def _sample_cache(slug: str) -> LayeredCache:
    if slug not in _sample_caches:
        _sample_caches[slug] = LayeredCache(SAMPLE_ARTIFACTS / slug)
    return _sample_caches[slug]


class _Corpora:
    """Built corpora per warm instance (building a vector DB takes up to a few seconds), least
    recently used evicted first."""

    def __init__(self, size: int = 6) -> None:
        self.size = size
        self.items: OrderedDict[tuple[str, ...], Corpus] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, doc_id: str, config: RagConfig) -> Corpus:
        key = (doc_id, config.chunking, config.embedder, config.db)
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        doc, cache, _ = _resolve(doc_id)
        corpus = Corpus(doc, config.chunking, get_embedder(config.embedder), config.db, cache)
        with self.lock:
            self.items[key] = corpus
            while len(self.items) > self.size:
                _, old = self.items.popitem(last=False)
                old.close()
        return corpus

    def drop(self, doc_id: str) -> None:
        with self.lock:
            for key in [k for k in self.items if k[0] == doc_id]:
                self.items.pop(key).close()


corpora = _Corpora()


def _doc_out(doc_id: str, doc: Document, expires: float | None) -> DocumentOut:
    return DocumentOut(
        id=doc_id,
        name=doc.name,
        chars=len(doc.text),
        pages=len(doc.page_starts),
        sections=[s.title for s in doc.sections][:200],
        expires_at=expires,
        sample=doc_id.startswith("sample-"),
    )


# --- endpoints ----------------------------------------------------------------------------------


@router.get("/schema")
def schema() -> dict[str, Any]:
    return {
        "rag_types": [
            {"key": t.key, "label": t.label, "summary": t.summary, "uses_llm": t.uses_llm}
            for t in RAG_TYPES.values()
        ],
        "vector_dbs": [{"key": k, "label": v} for k, v in VECTOR_DBS.items()],
        "chunking": list(CHUNKING),
        "embedders": [{"key": e.key, "label": e.label} for e in EMBEDDERS.values()],
        "synthesis": [{"key": k, "label": v} for k, v in SYNTHESIS.items()],
        "defaults": RagConfig().to_json(),
        "limits": {
            "max_upload_mb": settings.MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_pages": settings.MAX_PAGES,
            "max_chars": settings.MAX_CHARS,
            "doc_ttl_minutes": settings.DOC_TTL_SECONDS // 60,
            "max_top_k": settings.MAX_TOP_K,
            "testset_size": settings.TESTSET_SIZE,
        },
        "llm_available": get_llm().available(),
    }


@router.get("/samples")
def list_samples() -> dict[str, Any]:
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    return {
        "samples": [samples.meta(slug) | {"id": f"sample-{slug}"} for slug in samples.ORDER],
        "benchmark": report.get("summary", {}),
    }


@router.post("/documents", status_code=201)
def upload(file: Annotated[UploadFile, File()]) -> DocumentOut:
    data = file.file.read(settings.MAX_UPLOAD_BYTES + 1)
    name = (file.filename or "document")[:120]
    try:
        doc = load(name, data)
    except IngestError as error:
        raise HTTPException(422, str(error)) from error
    if not upload_cap.take(settings.DAILY_UPLOAD_CAP):
        raise HTTPException(
            429,
            "The demo has had its uploads for today. Try a sample document, or come back tomorrow.",
        )
    doc_id, expires = get_store().create(doc)
    return _doc_out(doc_id, doc, expires)


@router.get("/documents/{doc_id}")
def get_document(doc_id: DocId) -> DocumentOut:
    doc, _, expires = _resolve(doc_id)
    return _doc_out(doc_id, doc, expires)


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: DocId) -> None:
    if doc_id.startswith("sample-"):
        raise HTTPException(400, "Sample documents can't be deleted.")
    corpora.drop(doc_id)
    get_store().delete(doc_id)


def _testset(doc_id: str) -> tuple[Literal["hand-written", "llm-generated"], list[dict[str, Any]]]:
    if doc_id.startswith("sample-"):
        slug = doc_id.removeprefix("sample-")
        doc = samples.document(slug)
        from app.eval.metrics import locate

        items = []
        for item in json.loads(QUESTIONS.read_text())[slug]:
            span = locate(doc.text, item["quote"])
            if span:
                items.append(item | {"evidence": list(span), "quote": doc.text[span[0] : span[1]]})
        return "hand-written", items
    _, cache, _ = _resolve(doc_id)
    raw = cache.get("testset.json")
    if raw is None:
        raise HTTPException(409, "Create the test set first.")
    return "llm-generated", json.loads(raw)


@router.post("/documents/{doc_id}/testset")
def make_testset(doc_id: DocId) -> TestsetOut:
    if doc_id.startswith("sample-"):
        source, items = _testset(doc_id)
        return TestsetOut(source=source, items=items)
    doc, cache, _ = _resolve(doc_id)
    if existing := cache.get("testset.json"):
        return TestsetOut(source="llm-generated", items=json.loads(existing))
    from app.rag.types import Trace

    try:
        items = testset.generate(doc, settings.TESTSET_SIZE, get_llm(), Trace())
    except LLMUnavailableError as error:
        raise HTTPException(
            503,
            "The language model isn't available right now, so a test set can't be written. "
            "Try a sample document (they have hand-written questions).",
        ) from error
    except ValueError as error:
        raise HTTPException(
            502, "The model's test set couldn't be read. Please try again."
        ) from error
    if len(items) < 3:
        raise HTTPException(502, "Too few usable test questions came back. Please try again.")
    cache.put("testset.json", json.dumps(items).encode())
    return TestsetOut(source="llm-generated", items=items)


@router.post("/documents/{doc_id}/evaluate")
def evaluate(doc_id: DocId, body: EvaluateIn) -> RowOut:
    _, items = _testset(doc_id)
    if body.question_index >= len(items):
        raise HTTPException(422, "No test question with that number.")
    config = RagConfig(**body.config.model_dump())
    corpus = corpora.get(doc_id, config)
    row = evaluate_one(
        corpus, config, items[body.question_index], get_llm(), generate=body.generate
    )
    row["index"] = _index_info(corpus)
    return RowOut(**row)


@router.post("/documents/{doc_id}/ask")
def ask(doc_id: DocId, body: AskIn) -> RowOut:
    config = RagConfig(**body.config.model_dump())
    corpus = corpora.get(doc_id, config)
    llm = get_llm()
    hits, answer, trace, retrieval_ms = run_question(
        corpus, config, body.question, llm, generate=True
    )
    verdict = judge(body.question, answer, hits, None, llm, trace) if answer else None
    return RowOut(
        question=body.question,
        retrieval=None,
        retrieval_ms=retrieval_ms,
        answer=answer,
        judge=verdict,
        llm_calls=trace.llm_calls,
        llm_tokens=trace.llm_tokens,
        trace=trace.to_json(),
        sources=hits_json(hits),
        index=_index_info(corpus),
    )


def _index_info(corpus: Corpus) -> dict[str, Any]:
    return {
        "chunks": len(corpus.chunks),
        "build_ms": corpus.index_build_ms,
        **{k: v for k, v in corpus.stats.items() if not k.startswith("embed_ms")},
        "embed_ms": round(sum(v for k, v in corpus.stats.items() if k.startswith("embed_ms")), 1),
    }
