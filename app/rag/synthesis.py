"""Turn retrieved passages into a cited answer: the article's response-synthesizer options.

- stuff: every passage in one prompt (one LLM call). The default.
- refine: answer from the first passage, then revise with each next one (one call per passage).
- tree: answer from pairs of passages, then combine the partial answers (about k/2 + 1 calls).
"""

from __future__ import annotations

from app.llm import LLM
from app.rag.types import Hit, Trace

SYNTHESIS = {
    "stuff": "Stuff: all passages in one prompt",
    "refine": "Refine: revise the answer passage by passage",
    "tree": "Tree summarize: answer pairs, then combine",
}

ANSWER_RULES = (
    "Answer the question using ONLY the numbered document excerpts. Cite the excerpts you use "
    "as [1], [2]. Be concise (at most about 120 words). If the excerpts don't contain the "
    'answer, say exactly: "The document doesn\'t say."'
)
NO_ANSWER = "The document doesn't say."


def _numbered(hits: list[Hit], offset: int = 0) -> str:
    return "\n\n".join(
        f"[{offset + i}] (page {h.chunk.page})\n{h.chunk.text[:2500]}"
        for i, h in enumerate(hits, 1)
    )


def answer(question: str, hits: list[Hit], strategy: str, llm: LLM, trace: Trace) -> str:
    if not hits:
        return NO_ANSWER
    if strategy == "refine":
        return _refine(question, hits, llm, trace)
    if strategy == "tree":
        return _tree(question, hits, llm, trace)
    with trace.step("LLM: answer (stuff)"):
        return llm.complete(
            ANSWER_RULES,
            f"Excerpts:\n\n{_numbered(hits)}\n\nQuestion: {question}",
            trace,
            400,
            role="answer",
        )


def _refine(question: str, hits: list[Hit], llm: LLM, trace: Trace) -> str:
    draft = ""
    for i, hit in enumerate(hits):
        excerpt = _numbered([hit], offset=i)
        with trace.step(f"LLM: refine with excerpt {i + 1}"):
            if not draft:
                draft = llm.complete(
                    ANSWER_RULES,
                    f"Excerpts:\n\n{excerpt}\n\nQuestion: {question}",
                    trace,
                    400,
                    role="answer",
                )
            else:
                draft = llm.complete(
                    ANSWER_RULES + " Improve the existing answer with the new excerpt; keep its "
                    "citations; leave it unchanged if the excerpt doesn't help.",
                    f"Existing answer:\n{draft}\n\nNew excerpt:\n\n{excerpt}\n\n"
                    f"Question: {question}",
                    trace,
                    400,
                    role="answer",
                )
    return draft


def _tree(question: str, hits: list[Hit], llm: LLM, trace: Trace) -> str:
    partials = []
    for i in range(0, len(hits), 2):
        pair = hits[i : i + 2]
        with trace.step(f"LLM: answer excerpts {i + 1}-{i + len(pair)}"):
            partials.append(
                llm.complete(
                    ANSWER_RULES,
                    f"Excerpts:\n\n{_numbered(pair, offset=i)}\n\nQuestion: {question}",
                    trace,
                    300,
                    role="answer",
                )
            )
    if len(partials) == 1:
        return partials[0]
    useful = [p for p in partials if NO_ANSWER not in p] or partials
    with trace.step("LLM: combine partial answers"):
        return llm.complete(
            "Combine these partial answers into one concise answer to the question. Keep their "
            f'[n] citations. If none answers it, say exactly: "{NO_ANSWER}"',
            "\n\n".join(f"Partial answer {i}:\n{p}" for i, p in enumerate(useful, 1))
            + f"\n\nQuestion: {question}",
            trace,
            400,
            role="answer",
        )
