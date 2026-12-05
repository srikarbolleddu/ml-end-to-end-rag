"""Write a test set for an uploaded document with one LLM call.

The model sees ~10 excerpts spread across the document and writes, for each, a question, a short
reference answer and an exact supporting quote. A pair is kept only if its quote is really found
in the document, so every question has a located evidence span to score retrieval against.

Caveat shown in the UI: questions written from the document's own wording are easier than real
users' questions, so these scores flatter every retriever (keyword search most of all). The
published benchmark uses hand-written questions instead (eval/questions.json).
"""

from __future__ import annotations

from typing import Any

from app.eval.metrics import locate
from app.llm import LLM, parse_json
from app.rag import chunking
from app.rag.types import Document, Trace

MIN_EXCERPT = 250


def pick_excerpts(doc: Document, n: int) -> list[str]:
    chunks = [
        c for c in chunking.recursive(doc) if len(c.text) >= MIN_EXCERPT
    ] or chunking.recursive(doc)
    if len(chunks) <= n:
        return [c.text for c in chunks]
    step = len(chunks) / n
    return [chunks[int(i * step + step / 2)].text for i in range(n)]


def generate(doc: Document, n: int, llm: LLM, trace: Trace) -> list[dict[str, Any]]:
    excerpts = pick_excerpts(doc, n)
    numbered = "\n\n".join(f"<{i}>\n{text[:1200]}" for i, text in enumerate(excerpts, 1))
    with trace.step("LLM: write test questions", f"{len(excerpts)} excerpts"):
        reply = llm.complete(
            "Write a test set for a document search system. For EACH excerpt, write one question "
            "a reader might ask that the excerpt answers (don't copy its exact phrasing, and "
            "don't mention 'the excerpt'), a short reference answer, and an exact quote: one "
            "sentence copied character-for-character from the excerpt that supports the answer. "
            'Reply with JSON only: [{"question": "...", "answer": "...", "quote": "..."}, ...].',
            numbered,
            trace,
            max_tokens=120 * len(excerpts),
        )
    data = parse_json(reply)
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    items: list[dict[str, Any]] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        question = str(entry.get("question", "")).strip()[:400]
        span = locate(doc.text, str(entry.get("quote", "")))
        if question and span:
            items.append(
                {
                    "question": question,
                    "reference": str(entry.get("answer", "")).strip()[:600],
                    "evidence": list(span),
                    "quote": doc.text[span[0] : span[1]],
                }
            )
    return items
