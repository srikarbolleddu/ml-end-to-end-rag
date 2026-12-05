"""Score one RAG run against a test question.

Retrieval is scored without any model, from character spans: every chunk knows which part of the
document it came from, and every test question carries an evidence quote located in the document.
A retrieved chunk "finds the evidence" when it covers at least half of that quote.

- hit: some retrieved chunk finds the evidence (hit rate @ k, averaged over questions).
- reciprocal rank: 1 / position of the first chunk that finds it (MRR when averaged).
- context precision: share of retrieved chunks that touch the evidence at all.
- context recall: share of the evidence's characters covered by the retrieved chunks.

Answers are scored by an LLM judge (faithfulness, relevance, correctness); see judge().
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

from app.llm import LLM, LLMUnavailableError, parse_json
from app.rag.types import Hit, Trace

FIND_THRESHOLD = 0.5

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lower-cased text with runs of whitespace collapsed, plus a map back to original offsets."""
    out: list[str] = []
    index: list[int] = []
    previous_space = False
    for i, ch in enumerate(text.translate(_QUOTES)):
        if ch.isspace():
            if previous_space:
                continue
            out.append(" ")
            previous_space = True
        else:
            out.append(ch.lower())
            previous_space = False
        index.append(i)
    return "".join(out), index


def locate(text: str, quote: str) -> tuple[int, int] | None:
    """The span of `quote` in `text`, ignoring case, whitespace and curly quotes."""
    haystack, index = _normalise(text)
    needle, _ = _normalise(quote.strip().strip('"').strip())
    needle = re.sub(r"\s*(\.\.\.|…)\s*$", "", needle).strip()
    if len(needle) < 12:
        return None
    position = haystack.find(needle)
    if position == -1:
        return None
    return index[position], index[position + len(needle) - 1] + 1


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass
class RetrievalScore:
    hit: bool
    reciprocal_rank: float
    context_precision: float
    context_recall: float
    context_chars: int

    def to_json(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
            "context_chars": self.context_chars,
        }


def score_retrieval(hits: list[Hit], evidence: tuple[int, int]) -> RetrievalScore:
    length = max(evidence[1] - evidence[0], 1)
    rank = None
    touching = 0
    covered: list[tuple[int, int]] = []
    for position, hit in enumerate(hits, 1):
        span = (hit.chunk.start, hit.chunk.end)
        overlap = _overlap(span, evidence)
        if overlap > 0:
            touching += 1
            covered.append((max(span[0], evidence[0]), min(span[1], evidence[1])))
        if rank is None and overlap / length >= FIND_THRESHOLD:
            rank = position
    covered_chars = 0
    end = evidence[0]
    for a, b in sorted(covered):
        a = max(a, end)
        if b > a:
            covered_chars += b - a
            end = b
    return RetrievalScore(
        hit=rank is not None,
        reciprocal_rank=1.0 / rank if rank else 0.0,
        context_precision=touching / len(hits) if hits else 0.0,
        context_recall=min(covered_chars / length, 1.0),
        context_chars=sum(len(h.chunk.text) for h in hits),
    )


JUDGE_RULES = (
    "You grade a question-answering system. Score each criterion 0, 0.5 or 1.\n"
    "- faithfulness: every claim in the ANSWER is supported by the EXCERPTS (1), mostly (0.5), "
    "or it adds unsupported claims (0). An answer saying the document doesn't say is faithful.\n"
    "- relevance: the ANSWER addresses the QUESTION (1), partly (0.5), or not (0).\n"
    "- correctness: the ANSWER agrees with the REFERENCE answer (1), partly (0.5), or not (0).\n"
    'Reply with JSON only: {"faithfulness": x, "relevance": x, "correctness": x, '
    '"reason": "one short sentence"}.'
)


def judge(
    question: str, answer: str, hits: list[Hit], reference: str | None, llm: LLM, trace: Trace
) -> dict[str, Any] | None:
    """LLM-as-judge scores for one answer, or None if no LLM is available."""
    excerpts = "\n\n".join(f"[{i}] {h.chunk.text[:1500]}" for i, h in enumerate(hits, 1))
    try:
        with trace.step("LLM: judge the answer"):
            reply = llm.complete(
                JUDGE_RULES,
                f"QUESTION: {question}\n\nEXCERPTS:\n{excerpts or '(none)'}\n\nANSWER: {answer}\n\n"
                f"REFERENCE: {reference or '(none: score correctness as null)'}",
                trace,
                150,
                role="judge",
            )
        data = parse_json(reply)
    except (LLMUnavailableError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    def grade(key: str) -> float | None:
        value = data.get(key)
        try:
            return None if value is None else min(max(float(value), 0.0), 1.0)
        except (TypeError, ValueError):
            return None

    return {
        "faithfulness": grade("faithfulness"),
        "relevance": grade("relevance"),
        "correctness": grade("correctness") if reference else None,
        "reason": str(data.get("reason", ""))[:300],
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Averages over per-question rows (as produced by app.eval.runner.evaluate_one)."""

    def mean(key: str, source: str = "retrieval") -> float | None:
        values = [r[source][key] for r in rows if r.get(source) and r[source].get(key) is not None]
        return round(statistics.fmean(float(v) for v in values), 4) if values else None

    latencies = [float(r["retrieval_ms"]) for r in rows]
    return {
        "questions": len(rows),
        "hit_rate": mean("hit"),
        "mrr": mean("reciprocal_rank"),
        "context_precision": mean("context_precision"),
        "context_recall": mean("context_recall"),
        "context_chars": mean("context_chars"),
        "faithfulness": mean("faithfulness", "judge"),
        "relevance": mean("relevance", "judge"),
        "correctness": mean("correctness", "judge"),
        "retrieval_ms_p50": round(percentile(latencies, 0.5), 1),
        "retrieval_ms_p95": round(percentile(latencies, 0.95), 1),
        "llm_calls_per_question": round(statistics.fmean(r["llm_calls"] for r in rows), 2)
        if rows
        else 0,
        "llm_tokens_per_question": round(statistics.fmean(r["llm_tokens"] for r in rows), 1)
        if rows
        else 0,
    }
