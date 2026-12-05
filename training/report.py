"""Write the README's Results section from reports/metrics.json (the only source for numbers).

uv run python training/report.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "metrics.json"
README = ROOT / "README.md"
LABELS = {
    "naive": "Naive",
    "hybrid": "Hybrid (BM25 + vectors)",
    "rerank": "Two-stage rerank",
    "hyde": "HyDE",
    "hypothetical_questions": "Hypothetical questions",
    "sentence_window": "Sentence window",
    "parent_document": "Parent document",
    "hierarchical": "Hierarchical",
    "self_query": "Self-query",
    "multi_hop": "Multi-hop",
    "corrective": "Corrective RAG",
    "agentic": "Agentic",
}


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def num(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def results(report: dict[str, Any], experiment: str) -> list[dict[str, Any]]:
    return [r for r in report["results"] if r["experiment"] == experiment]


def render(report: dict[str, Any]) -> str:
    out: list[str] = []
    questions = sum(d["questions"] for d in report["documents"])
    rows = results(report, "rag_types")
    answers = {r["config"]["rag_type"]: r["overall"] for r in results(report, "answers")}
    out.append(
        f"**Every RAG type, default options** (recursive chunking, bge-small, NumPy, k=4), "
        f"{questions} hand-written questions across the three samples:\n"
    )
    out.append(
        "| RAG type | Hit rate @4 | MRR | Context precision | Faithfulness | Correctness | Retrieval p50 | LLM calls / question |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: -(r["overall"]["mrr"] or 0)):
        o = r["overall"]
        a = answers.get(r["config"]["rag_type"], {})
        out.append(
            f"| {LABELS.get(r['config']['rag_type'], r['config']['rag_type'])} | {pct(o['hit_rate'])} "
            f"| {num(o['mrr'])} | {pct(o['context_precision'])} | {pct(a.get('faithfulness'))} "
            f"| {pct(a.get('correctness'))} | {o['retrieval_ms_p50']:.0f} ms "
            f"| {o['llm_calls_per_question']:.1f} |"
        )
    if not report.get("llm_runs", True):
        out.append(
            "\nLLM-based types and answer quality are not in this run yet (it was made without a "
            "Groq key); they appear after `training/benchmark.py` runs with one."
        )

    chunking = results(report, "chunking") + [
        r
        for r in rows
        if r["config"]["rag_type"]
        in {"naive", "hybrid", "rerank", "sentence_window", "parent_document"}
    ]
    if chunking:
        out.append("\n**Chunking** (hit rate @4 / MRR):\n")
        types = ["naive", "hybrid", "rerank", "sentence_window", "parent_document"]
        out.append("| Chunking | " + " | ".join(LABELS[t] for t in types) + " |")
        out.append("|---|" + "---|" * len(types))
        for strategy in ("fixed", "recursive", "sentence"):
            cells = []
            for t in types:
                match = next(
                    (
                        r
                        for r in chunking
                        if r["config"]["rag_type"] == t and r["config"]["chunking"] == strategy
                    ),
                    None,
                )
                cells.append(
                    f"{pct(match['overall']['hit_rate'])} / {num(match['overall']['mrr'])}"
                    if match
                    else "–"
                )
            out.append(f"| {strategy} | " + " | ".join(cells) + " |")

    embedders = results(report, "embedders")
    if embedders:
        out.append("\n**Embedding model** (hit rate @4 / MRR):\n")
        out.append("| RAG type | bge-small-en-v1.5 | all-MiniLM-L6-v2 |")
        out.append("|---|---|---|")
        for e in embedders:
            t = e["config"]["rag_type"]
            base = next(r for r in rows if r["config"]["rag_type"] == t)
            out.append(
                f"| {LABELS[t]} | {pct(base['overall']['hit_rate'])} / {num(base['overall']['mrr'])} "
                f"| {pct(e['overall']['hit_rate'])} / {num(e['overall']['mrr'])} |"
            )

    if dbs := report.get("vector_dbs"):
        out.append("\n**Vector database** (naive search, same vectors and questions):\n")
        out.append("| Database | Index build (mean) | Query p50 | Query p95 | Hit rate @4 |")
        out.append("|---|---|---|---|---|")
        for d in dbs:
            out.append(
                f"| {d['label']} | {d['build_ms_mean']:.0f} ms | {d['query_ms_p50']:.2f} ms "
                f"| {d['query_ms_p95']:.2f} ms | {pct(d['hit_rate'])} |"
            )

    synthesis = results(report, "synthesis")
    if synthesis and "naive" in answers:
        out.append("\n**Answer strategy** (naive retrieval):\n")
        out.append("| Strategy | Faithfulness | Correctness | LLM calls / question |")
        out.append("|---|---|---|---|")
        out.append(
            f"| stuff | {pct(answers['naive']['faithfulness'])} | {pct(answers['naive']['correctness'])} "
            f"| {answers['naive']['llm_calls_per_question']:.1f} |"
        )
        for s in synthesis:
            o = s["overall"]
            out.append(
                f"| {s['config']['synthesis']} | {pct(o['faithfulness'])} | {pct(o['correctness'])} "
                f"| {o['llm_calls_per_question']:.1f} |"
            )
    return "\n".join(out)


def main() -> None:
    report = json.loads(REPORT.read_text())
    section = render(report)
    text = README.read_text()
    text = re.sub(
        r"(<!-- RESULTS:START.*?-->\n).*?(<!-- RESULTS:END -->)",
        lambda m: f"{m.group(1)}{section}\n{m.group(2)}",
        text,
        flags=re.DOTALL,
    )
    README.write_text(text)
    print(section)


if __name__ == "__main__":
    main()
