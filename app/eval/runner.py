"""Run one configuration on one test question: retrieve, score, optionally answer and judge."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from app.eval.metrics import judge, score_retrieval
from app.llm import LLM, LLMUnavailableError
from app.rag import strategies, synthesis
from app.rag.corpus import Corpus
from app.rag.types import Hit, Trace


@dataclass(frozen=True)
class RagConfig:
    rag_type: str = "naive"
    db: str = "numpy"
    chunking: str = "recursive"
    embedder: str = "bge-small"
    k: int = 4
    synthesis: str = "stuff"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def hits_json(hits: list[Hit]) -> list[dict[str, Any]]:
    return [
        {
            "n": i,
            "text": h.chunk.text,
            "page": h.chunk.page,
            "start": h.chunk.start,
            "end": h.chunk.end,
            "score": round(h.score, 4),
        }
        for i, h in enumerate(hits, 1)
    ]


def run_question(
    corpus: Corpus, config: RagConfig, question: str, llm: LLM, *, generate: bool
) -> tuple[list[Hit], str | None, Trace, float]:
    trace = Trace()
    started = time.perf_counter()
    hits = strategies.retrieve(corpus, config.rag_type, question, config.k, llm, trace)
    retrieval_ms = round((time.perf_counter() - started) * 1000, 1)
    answer = None
    if generate:
        try:
            answer = synthesis.answer(question, hits, config.synthesis, llm, trace)
        except LLMUnavailableError:
            answer = None
    return hits, answer, trace, retrieval_ms


def evaluate_one(
    corpus: Corpus, config: RagConfig, item: dict[str, Any], llm: LLM, *, generate: bool = True
) -> dict[str, Any]:
    hits, answer, trace, retrieval_ms = run_question(
        corpus, config, item["question"], llm, generate=generate
    )
    evidence = (int(item["evidence"][0]), int(item["evidence"][1]))
    row: dict[str, Any] = {
        "question": item["question"],
        "retrieval": score_retrieval(hits, evidence).to_json(),
        "retrieval_ms": retrieval_ms,
        "answer": answer,
        "judge": None,
    }
    if answer is not None:
        row["judge"] = judge(item["question"], answer, hits, item.get("reference"), llm, trace)
    row["llm_calls"] = trace.llm_calls
    row["llm_tokens"] = trace.llm_tokens
    row["trace"] = trace.to_json()
    row["sources"] = hits_json(hits)
    return row
