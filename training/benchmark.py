"""The published benchmark: every RAG type, chunking strategy, embedder and vector database on the
three sample documents, scored against hand-written questions (eval/questions.json).

    uv run python training/benchmark.py            # needs GROQ_API_KEY (env or .env)
    uv run python training/benchmark.py --fast     # skip replaying recorded LLM latency

Writes reports/metrics.json (the only source for numbers quoted anywhere) and the samples' LLM
artifacts (hypothetical questions, section summaries) to data/sample_artifacts/, so the live demo
serves the samples without spending LLM calls.

Every LLM reply is cached in .data/llm-cache/ by prompt, so a rerun costs nothing and gives the
same numbers. A cached reply replays its recorded latency (unless --fast), so timings stay honest.
Groq's free tier limits tokens per day: when it says to wait longer than two minutes, the run
stops and saves what it has; run it again later and it resumes from the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import samples  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.eval.metrics import locate, summarise  # noqa: E402
from app.eval.runner import RagConfig, evaluate_one  # noqa: E402
from app.llm import GroqLLM, LLMRateLimitedError, LLMUnavailableError, model_for  # noqa: E402
from app.rag import corpus as corpus_module  # noqa: E402
from app.rag.chunking import CHUNKING  # noqa: E402
from app.rag.corpus import Corpus  # noqa: E402
from app.rag.models import EMBEDDERS, get_embedder  # noqa: E402
from app.rag.stores import VECTOR_DBS  # noqa: E402
from app.rag.strategies import RAG_TYPES  # noqa: E402
from app.rag.synthesis import SYNTHESIS  # noqa: E402
from app.rag.types import Trace  # noqa: E402
from app.storage import DirCache  # noqa: E402

CACHE_DIR = ROOT / ".data" / "llm-cache"
ARTIFACTS = ROOT / "data" / "sample_artifacts"
REPORT = ROOT / "reports" / "metrics.json"
QUESTIONS = ROOT / "eval" / "questions.json"
GENERATION_QUESTIONS = 4  # per document, for the answer-quality runs (LLM-heavy)
MIN_SECONDS_BETWEEN_CALLS = 2.1  # Groq free tier: 30 requests a minute


class PausedError(RuntimeError):
    pass


class CachedLLM:
    def __init__(self, replay_latency: bool) -> None:
        self.inner = GroqLLM()
        self.replay_latency = replay_latency
        self.last_call = 0.0
        self.real_calls = 0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def available(self) -> bool:
        return self.inner.available()

    def complete(
        self, system: str, user: str, trace: Trace, max_tokens: int = 700, role: str = "utility"
    ) -> str:
        model = model_for(role)
        key = hashlib.sha256(json.dumps([model, system, user, max_tokens]).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        if path.exists():
            entry = json.loads(path.read_text())
            if self.replay_latency:
                time.sleep(entry["ms"] / 1000)
            trace.llm_calls += 1
            trace.llm_tokens += entry["tokens"]
            return entry["text"]
        for _ in range(6):
            wait = MIN_SECONDS_BETWEEN_CALLS - (time.monotonic() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            before = trace.llm_tokens
            started = time.perf_counter()
            try:
                self.last_call = time.monotonic()
                text = self.inner.complete(system, user, trace, max_tokens, role)
            except LLMRateLimitedError as error:
                if error.retry_after > 120:
                    raise PausedError(
                        f"Groq daily limit reached (retry in {error.retry_after / 60:.0f} min)"
                    ) from error
                print(f"  rate limited, waiting {error.retry_after:.0f}s", flush=True)
                time.sleep(error.retry_after + 1)
                continue
            ms = (time.perf_counter() - started) * 1000
            self.real_calls += 1
            path.write_text(
                json.dumps({"text": text, "tokens": trace.llm_tokens - before, "ms": round(ms)})
            )
            return text
        raise LLMUnavailableError("still rate limited after retries")


def load_questions(slug: str) -> list[dict[str, Any]]:
    doc = samples.document(slug)
    items = []
    for item in json.loads(QUESTIONS.read_text())[slug]:
        span = locate(doc.text, item["quote"])
        if span is None:
            raise SystemExit(f"{slug}: quote not found: {item['quote'][:60]}")
        items.append(item | {"evidence": list(span)})
    return items


def spread(items: list[Any], n: int) -> list[Any]:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


class Bench:
    def __init__(self, llm: CachedLLM) -> None:
        self.llm = llm
        self.corpora: dict[tuple[str, str, str, str], Corpus] = {}
        self.results: list[dict[str, Any]] = []

    def corpus(self, slug: str, config: RagConfig) -> tuple[Corpus, float]:
        key = (slug, config.chunking, config.embedder, config.db)
        if key in self.corpora:
            return self.corpora[key], 0.0
        started = time.perf_counter()
        corpus = Corpus(
            samples.document(slug),
            config.chunking,
            get_embedder(config.embedder),
            config.db,
            DirCache(ARTIFACTS / slug),
        )
        self.corpora[key] = corpus
        return corpus, (time.perf_counter() - started) * 1000

    def run(
        self, experiment: str, config: RagConfig, *, generate: bool, per_doc: int | None = None
    ) -> None:
        rows_all: list[dict[str, Any]] = []
        per_doc_summary = {}
        for slug in samples.ORDER:
            items = load_questions(slug)
            if per_doc:
                items = spread(items, per_doc)
            corpus, _ = self.corpus(slug, config)
            rows = [
                evaluate_one(corpus, config, item, self.llm, generate=generate) for item in items
            ]
            rows_all.extend(rows)
            per_doc_summary[slug] = summarise(rows)
            misses = [r["question"] for r in rows if not r["retrieval"]["hit"]]
            per_doc_summary[slug]["misses"] = misses
        summary = summarise(rows_all)
        self.results.append(
            {"experiment": experiment, "config": config.to_json(), "generate": generate}
            | {"overall": summary, "by_document": per_doc_summary}
        )
        print(
            f"{experiment:12s} {config.rag_type:22s} {config.chunking:9s} {config.embedder:9s} "
            f"{config.db:8s} hit={summary['hit_rate']} mrr={summary['mrr']} "
            f"faith={summary['faithfulness']} p50={summary['retrieval_ms_p50']}ms "
            f"(real LLM calls so far: {self.llm.real_calls})",
            flush=True,
        )

    def vector_dbs(self) -> list[dict[str, Any]]:
        """Build and query timing per database (same vectors, same questions)."""
        table = []
        for db in VECTOR_DBS:
            builds, queries, hits = [], [], []
            for slug in samples.ORDER:
                config = RagConfig(db=db)
                corpus = Corpus(
                    samples.document(slug),
                    config.chunking,
                    get_embedder(config.embedder),
                    db,
                    DirCache(ARTIFACTS / slug),
                )
                builds.append(corpus.main.build_ms)
                for item in load_questions(slug):
                    vector = corpus.embedder.embed_query(item["question"])
                    started = time.perf_counter()
                    found = corpus.main.search(vector, config.k)
                    queries.append((time.perf_counter() - started) * 1000)
                    evidence = item["evidence"]
                    hits.append(
                        any(
                            min(c.end, evidence[1]) - max(c.start, evidence[0])
                            >= 0.5 * (evidence[1] - evidence[0])
                            for c, _ in found
                        )
                    )
                corpus.close()
            table.append(
                {
                    "db": db,
                    "label": VECTOR_DBS[db],
                    "build_ms_mean": round(statistics.fmean(builds), 1),
                    "query_ms_p50": round(statistics.median(queries), 3),
                    "query_ms_p95": round(sorted(queries)[int(len(queries) * 0.95)], 3),
                    "hit_rate": round(statistics.fmean(hits), 4),
                }
            )
            print(f"db {db:8s} {table[-1]}", flush=True)
        return table


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="don't replay recorded LLM latency")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="only the RAG types and experiments that need no LLM (no Groq key required)",
    )
    args = parser.parse_args()
    llm = CachedLLM(replay_latency=not args.fast)
    if not args.no_llm and not llm.available():
        print(
            "No Groq key: set GROQ_API_KEY in the environment or .env, or use --no-llm.",
            file=sys.stderr,
        )
        return 1
    types = [t for t in RAG_TYPES if not (args.no_llm and RAG_TYPES[t].uses_llm)]

    # Index the samples completely (the per-request time budget is for the live API).
    corpus_module.LLM_INDEX_BUDGET_SECONDS = float("inf")
    bench = Bench(llm)
    report: dict[str, Any] = {}
    try:
        # 1. Every RAG type, retrieval only, default chunking/embedder/database.
        for rag_type in types:
            bench.run("rag_types", RagConfig(rag_type=rag_type), generate=False)
        # 2. Chunking strategies x the retrieval-only types.
        for chunking in CHUNKING:
            for rag_type in ("naive", "hybrid", "rerank", "sentence_window", "parent_document"):
                if chunking != "recursive":
                    bench.run(
                        "chunking", RagConfig(rag_type=rag_type, chunking=chunking), generate=False
                    )
        # 3. Embedders.
        for embedder in EMBEDDERS:
            if embedder != "bge-small":
                for rag_type in ("naive", "hybrid", "rerank"):
                    bench.run(
                        "embedders", RagConfig(rag_type=rag_type, embedder=embedder), generate=False
                    )
        # 4. Vector databases.
        report["vector_dbs"] = bench.vector_dbs()
        if args.no_llm:
            raise PausedError("--no-llm: answer-quality runs skipped")
        # 5. Answer quality per RAG type (answers + judge), on a subset of questions.
        for rag_type in RAG_TYPES:
            bench.run(
                "answers", RagConfig(rag_type=rag_type), generate=True, per_doc=GENERATION_QUESTIONS
            )
        # 6. Answer strategies.
        for synthesis in SYNTHESIS:
            if synthesis != "stuff":
                bench.run(
                    "synthesis",
                    RagConfig(synthesis=synthesis),
                    generate=True,
                    per_doc=GENERATION_QUESTIONS,
                )
        complete = True
    except PausedError as error:
        print(f"\nPaused: {error}. Run again later to resume from the cache.", file=sys.stderr)
        complete = False

    report |= {
        "complete": complete,
        "llm_runs": not args.no_llm,
        "models": {
            "answers": settings.GROQ_MODEL,
            "utility": settings.GROQ_FAST_MODEL,
            "judge": settings.GROQ_JUDGE_MODEL,
        },
        "documents": [
            samples.meta(s) | {"questions": len(load_questions(s))} for s in samples.ORDER
        ],
        "results": bench.results,
        "summary": headline(bench.results),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {REPORT.relative_to(ROOT)} ({llm.real_calls} new LLM calls)")
    return 0 if complete else 2


def headline(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-RAG-type rows for the UI and the case study."""
    by_type: dict[str, dict[str, Any]] = {}
    for result in results:
        rag_type = result["config"]["rag_type"]
        overall = result["overall"]
        if result["experiment"] == "rag_types":
            by_type.setdefault(rag_type, {}).update(
                {
                    "hit_rate": overall["hit_rate"],
                    "mrr": overall["mrr"],
                    "context_precision": overall["context_precision"],
                    "context_chars": overall["context_chars"],
                    "retrieval_ms_p50": overall["retrieval_ms_p50"],
                    "llm_calls_per_question": overall["llm_calls_per_question"],
                }
            )
        elif result["experiment"] == "answers":
            by_type.setdefault(rag_type, {}).update(
                {
                    "faithfulness": overall["faithfulness"],
                    "relevance": overall["relevance"],
                    "correctness": overall["correctness"],
                }
            )
    return {"by_rag_type": by_type}


if __name__ == "__main__":
    sys.exit(main())
