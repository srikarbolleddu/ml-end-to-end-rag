"""Twelve RAG retrieval techniques behind one function signature.

Each strategy takes a question and returns the passages to answer from, recording its steps,
timings and LLM calls in the trace. Strategies that need an LLM degrade instead of failing when
none is available (no key, daily cap): they fall back to the plain search they build on, and say
so in the trace.

Techniques follow Superteams' "Mastering RAG applications" article; the cited papers are linked
in the README.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from app.llm import LLM, LLMUnavailableError, parse_json
from app.rag import chunking
from app.rag.corpus import QUESTIONS_PER_CHUNK, Corpus, tokenize
from app.rag.models import get_reranker
from app.rag.stores import Filter
from app.rag.types import Chunk, Hit, Trace

CANDIDATES = 20  # first-stage pool for hybrid, rerank and CRAG
RRF_K = 60  # reciprocal rank fusion constant (Cormack et al., 2009)
WINDOW = 2  # sentences either side in sentence-window retrieval
MAX_HOPS = 3
MAX_AGENT_STEPS = 4


@dataclass(frozen=True)
class RagType:
    key: str
    label: str
    summary: str
    uses_llm: bool


RAG_TYPES: dict[str, RagType] = {
    t.key: t
    for t in [
        RagType("naive", "Naive RAG", "Embed the question, take the top-k closest chunks.", False),
        RagType(
            "hybrid",
            "Hybrid search",
            "Keyword (BM25) and vector results merged with reciprocal rank fusion.",
            False,
        ),
        RagType(
            "rerank",
            "Two-stage rerank",
            "Vector search for 20 candidates, then a cross-encoder re-scores them.",
            False,
        ),
        RagType(
            "hyde",
            "HyDE",
            "An LLM drafts hypothetical answers; their embedding is what gets searched.",
            True,
        ),
        RagType(
            "hypothetical_questions",
            "Hypothetical questions",
            "Each chunk is also indexed by 3 LLM-written questions it answers; question matches "
            "and plain chunk matches are fused.",
            True,
        ),
        RagType(
            "sentence_window",
            "Sentence window",
            "Search single sentences, then return each hit with its neighbouring sentences.",
            False,
        ),
        RagType(
            "parent_document",
            "Parent document",
            "Search small child chunks; when several share a parent, return the larger parent.",
            False,
        ),
        RagType(
            "hierarchical",
            "Hierarchical",
            "Find the best sections by their LLM summaries, then search chunks inside them.",
            True,
        ),
        RagType(
            "self_query",
            "Self-query",
            "An LLM turns the question into a search phrase plus section/page filters.",
            True,
        ),
        RagType(
            "multi_hop",
            "Multi-hop",
            "Retrieve, let an LLM ask a follow-up search, repeat up to three hops.",
            True,
        ),
        RagType(
            "corrective",
            "Corrective RAG",
            "A reranker grades the evidence; weak results trigger a rewritten search, and only "
            "relevant sentences are kept (no web search in this demo).",
            True,
        ),
        RagType(
            "agentic",
            "Agentic RAG",
            "A ReAct agent decides which searches to run and when it has enough.",
            True,
        ),
    ]
}


Retriever = Callable[[Corpus, str, int, LLM, Trace], list[Hit]]


# --- building blocks ----------------------------------------------------------------------------


def dense(
    corpus: Corpus, question: str, k: int, trace: Trace, where: Filter | None = None
) -> list[Hit]:
    with trace.step("embed question"):
        vector = corpus.embedder.embed_query(question)
    with trace.step(f"vector search ({corpus.db})", f"top {k}"):
        return [Hit(c, s) for c, s in corpus.main.search(vector, k, where)]


def keyword(corpus: Corpus, question: str, k: int, trace: Trace) -> list[Hit]:
    with trace.step("keyword search (BM25)", f"top {k}"):
        scores = corpus.bm25().get_scores(tokenize(question))
        order = np.argsort(-scores)[:k]
        return [Hit(corpus.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


def rerank(question: str, hits: list[Hit], k: int, trace: Trace) -> list[Hit]:
    with trace.step("cross-encoder rerank", f"{len(hits)} → {k}"):
        scores = get_reranker().score(question, [h.chunk.text for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [Hit(h.chunk, float(s)) for h, s in ranked[:k]]


def _dedupe(hits: list[Hit]) -> list[Hit]:
    seen: set[tuple[int, int]] = set()
    unique = []
    for hit in hits:
        key = (hit.chunk.start, hit.chunk.end)
        if key not in seen:
            seen.add(key)
            unique.append(hit)
    return unique


def _span_chunk(corpus: Corpus, start: int, end: int, id_: int) -> Chunk:
    section = corpus.doc.section_at(start)
    return Chunk(
        id=id_,
        text=corpus.doc.text[start:end].strip(),
        start=start,
        end=end,
        page=corpus.doc.page_at(start),
        section_id=section.id if section else None,
    )


def _llm_or_none(
    llm: LLM, trace: Trace, name: str, system: str, user: str, max_tokens: int
) -> str | None:
    try:
        with trace.step(name):
            return llm.complete(system, user, trace, max_tokens=max_tokens)
    except LLMUnavailableError:
        trace.steps.append(_skipped(name))
        return None


def _skipped(name: str):  # noqa: ANN202 - a Step
    from app.rag.types import Step

    return Step(f"{name} (skipped: LLM unavailable)", 0.0)


# --- the twelve strategies ----------------------------------------------------------------------


def naive(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:  # noqa: ARG001
    return dense(corpus, question, k, trace)


def hybrid(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:  # noqa: ARG001
    vector_hits = dense(corpus, question, CANDIDATES, trace)
    keyword_hits = keyword(corpus, question, CANDIDATES, trace)
    with trace.step("reciprocal rank fusion"):
        return fuse([vector_hits, keyword_hits], k)


def fuse(rankings: list[list[Hit]], k: int) -> list[Hit]:
    """Reciprocal rank fusion of several rankings of the same chunks."""
    fused: dict[int, float] = {}
    chunks: dict[int, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (RRF_K + rank + 1)
            chunks[hit.chunk.id] = hit.chunk
    best = sorted(fused, key=lambda i: -fused[i])[:k]
    return [Hit(chunks[i], fused[i]) for i in best]


def two_stage(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:  # noqa: ARG001
    return rerank(question, dense(corpus, question, CANDIDATES, trace), k, trace)


def hyde(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    reply = _llm_or_none(
        llm,
        trace,
        "LLM: write hypothetical passages",
        "Write three different short passages (2-3 sentences each) that could appear in a "
        "document answering the question. Invent plausible details if needed. Reply with JSON "
        'only: ["passage", "passage", "passage"].',
        question,
        350,
    )
    passages: list[str] = []
    if reply:
        try:
            data = parse_json(reply)
            passages = (
                [str(p) for p in data if str(p).strip()][:5] if isinstance(data, list) else []
            )
        except ValueError:
            passages = []
    with trace.step("embed hypothetical passages", f"{len(passages)} + question"):
        # Passages are embedded as documents (no query prefix); the question keeps its own
        # embedding in the average, as in the HyDE paper.
        vectors = [corpus.embedder.embed_query(question)]
        if passages:
            vectors.extend(corpus.embedder.embed(passages))
        mean = np.mean(np.vstack(vectors), axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
    with trace.step(f"vector search ({corpus.db})", f"top {k}"):
        return [Hit(c, s) for c, s in corpus.main.search(mean.astype(np.float32), k)]


def hypothetical_questions(
    corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace
) -> list[Hit]:
    index = corpus.question_index(llm, trace)
    chunk_hits = dense(corpus, question, CANDIDATES, trace)
    if index is None:
        return chunk_hits[:k]
    with trace.step("embed question"):
        # Question-to-question matching is symmetric, so no query prefix on either side.
        vector = corpus.embedder.embed([question])[0]
    by_id = {c.id: c for c in corpus.chunks}
    with trace.step(f"search question index ({corpus.db})", f"top {CANDIDATES} chunks"):
        question_hits: list[Hit] = []
        seen: set[int] = set()
        for unit, score in index.search(vector, CANDIDATES * QUESTIONS_PER_CHUNK):
            if unit.parent_id is not None and unit.parent_id not in seen:
                seen.add(unit.parent_id)
                question_hits.append(Hit(by_id[unit.parent_id], score))
    with trace.step("reciprocal rank fusion"):
        return fuse([question_hits[:CANDIDATES], chunk_hits], k)


def sentence_window(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:  # noqa: ARG001
    index = corpus.sentence_index()
    with trace.step("embed question"):
        vector = corpus.embedder.embed_query(question)
    with trace.step(f"sentence search ({corpus.db})", f"top {k}"):
        found = index.search(vector, k)
    with trace.step("expand windows", f"±{WINDOW} sentences"):
        sentences = index.units
        hits: list[Hit] = []
        for unit, score in found:
            lo = sentences[max(unit.id - WINDOW, 0)].start
            hi = sentences[min(unit.id + WINDOW, len(sentences) - 1)].end
            hits.append(Hit(_span_chunk(corpus, lo, hi, unit.id), score))
        return _merge_overlaps(corpus, hits)


def _merge_overlaps(corpus: Corpus, hits: list[Hit]) -> list[Hit]:
    merged: list[Hit] = []
    for hit in hits:
        for i, kept in enumerate(merged):
            if hit.chunk.start < kept.chunk.end and kept.chunk.start < hit.chunk.end:
                lo, hi = min(hit.chunk.start, kept.chunk.start), max(hit.chunk.end, kept.chunk.end)
                merged[i] = Hit(_span_chunk(corpus, lo, hi, kept.chunk.id), kept.score)
                break
        else:
            merged.append(hit)
    return merged


def parent_document(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:  # noqa: ARG001
    index = corpus.child_index()
    parents = corpus.parents()
    with trace.step("embed question"):
        vector = corpus.embedder.embed_query(question)
    with trace.step(f"child search ({corpus.db})", f"top {k * 3}"):
        children = index.search(vector, k * 3)
    with trace.step("swap in parents", "2+ children from one parent → parent"):
        counts: dict[int, int] = {}
        for child, _ in children:
            if child.parent_id is not None:
                counts[child.parent_id] = counts.get(child.parent_id, 0) + 1
        hits: list[Hit] = []
        used_parents: set[int] = set()
        for child, score in children:
            pid = child.parent_id
            if pid is not None and counts.get(pid, 0) >= 2:
                if pid not in used_parents:
                    used_parents.add(pid)
                    hits.append(Hit(parents[pid], score))
            else:
                hits.append(Hit(child, score))
            if len(hits) == k:
                break
        return hits


def hierarchical(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    summaries = corpus.summary_index(llm, trace)
    with trace.step("embed question"):
        vector = corpus.embedder.embed_query(question)
    with trace.step(f"section search ({corpus.db})", "top 3 sections"):
        sections = summaries.search(vector, 3)
    ids = frozenset(s.section_id for s, _ in sections if s.section_id is not None)
    with trace.step(f"chunk search in those sections ({corpus.db})", f"top {k}"):
        hits = [Hit(c, s) for c, s in corpus.main.search(vector, k, Filter(section_ids=ids))]
    return hits if hits else dense(corpus, question, k, trace)


def self_query(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    titles = "\n".join(f"- {s.title}" for s in corpus.doc.sections[:80])
    reply = _llm_or_none(
        llm,
        trace,
        "LLM: extract search phrase + filters",
        "Turn the user's question into a structured search over one document. Use a filter only "
        "when the question clearly names a section or page. Reply with JSON only: "
        '{"query": "search phrase", "section": "exact section title or null", '
        '"page_min": null or int, "page_max": null or int}.',
        f"Document pages: {len(corpus.doc.page_starts)}\nSections:\n{titles}\n\n"
        f"Question: {question}",
        200,
    )
    query, where = question, None
    if reply:
        try:
            data = parse_json(reply)
            if isinstance(data, dict):
                query = str(data.get("query") or question)[:500]
                where = _filter_from(corpus, data)
        except ValueError:
            pass
    hits = dense(corpus, query, k, trace, where)
    if where and len(hits) < k:  # a too-narrow filter: top up without it
        hits = _dedupe(hits + dense(corpus, query, k, trace))[:k]
    return hits


def _filter_from(corpus: Corpus, data: dict) -> Filter | None:
    section_ids = None
    wanted = str(data.get("section") or "").strip().lower()
    if wanted and wanted != "null":
        matches = frozenset(
            s.id
            for s in corpus.doc.sections
            if wanted in s.title.lower() or s.title.lower() in wanted
        )
        section_ids = matches or None

    def page(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int | str):
            return None
        try:
            return int(value)
        except ValueError:
            return None

    result = Filter(section_ids, page(data.get("page_min")), page(data.get("page_max")))
    return None if result.empty else result


def multi_hop(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    per_hop = max(2, math.ceil(k / 2))
    found = dense(corpus, question, per_hop, trace)
    query = question
    for hop in range(2, MAX_HOPS + 1):
        context = "\n\n".join(f"[{i}] {h.chunk.text[:600]}" for i, h in enumerate(found, 1))
        reply = _llm_or_none(
            llm,
            trace,
            f"LLM: plan hop {hop}",
            "You are gathering evidence to answer a question from one document. Given what was "
            "found so far, decide if it is enough. Reply with JSON only: "
            '{"enough": true} or {"enough": false, "next_query": "a new, specific search"}.',
            f"Question: {question}\nPrevious search: {query}\n\nFound so far:\n{context}",
            120,
        )
        if not reply:
            break
        try:
            data = parse_json(reply)
        except ValueError:
            break
        if not isinstance(data, dict) or data.get("enough") or not data.get("next_query"):
            break
        query = str(data["next_query"])[:300]
        found = _dedupe(found + dense(corpus, query, per_hop, trace))
    return found[:k]


def corrective(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    graded = rerank(question, dense(corpus, question, 10, trace), 10, trace)
    with trace.step("grade evidence") as step:
        confidence = [1 / (1 + math.exp(-h.score)) for h in graded]
        correct = [h for h, c in zip(graded, confidence, strict=True) if c >= 0.5]
        verdict = (
            "correct"
            if correct
            else ("ambiguous" if max(confidence, default=0) >= 0.1 else "incorrect")
        )
        step.detail = verdict
    kept = correct[:k] if correct else graded[:2]
    if verdict == "incorrect":
        # The paper falls back to web search; this demo has none, so it rewrites the query and
        # searches the document again instead.
        reply = _llm_or_none(
            llm,
            trace,
            "LLM: rewrite the search",
            "The search found nothing relevant. Rewrite the question as a better search query "
            "for a document: key terms and synonyms. Reply with the query only.",
            question,
            60,
        )
        if reply:
            kept = rerank(question, dense(corpus, reply.strip()[:300], 10, trace), k, trace)
    return _strip(corpus, question, kept, trace)


def _strip(corpus: Corpus, question: str, hits: list[Hit], trace: Trace) -> list[Hit]:
    """CRAG's decompose-then-recompose: split evidence into sentences, keep the relevant ones."""
    with trace.step("keep relevant sentences"):
        refined: list[Hit] = []
        for hit in hits:
            spans = chunking.sentence_spans(corpus.doc.text, hit.chunk.start, hit.chunk.end)
            if len(spans) <= 2:
                refined.append(hit)
                continue
            scores = get_reranker().score(question, [corpus.doc.text[a:b] for a, b in spans])
            keep = [span for span, s in zip(spans, scores, strict=True) if s > -2.0] or [
                spans[int(np.argmax(scores))]
            ]
            refined.append(
                Hit(_span_chunk(corpus, keep[0][0], keep[-1][1], hit.chunk.id), hit.score)
            )
        return refined


def agentic(corpus: Corpus, question: str, k: int, llm: LLM, trace: Trace) -> list[Hit]:
    """ReAct: the model reasons, picks a tool (search / read_section / finish), sees the result,
    and repeats. Gathered chunks are what it chose to keep."""
    sections = "; ".join(s.title for s in corpus.doc.sections[:60])
    gathered: dict[int, Hit] = {}
    scratchpad = ""
    for step in range(1, MAX_AGENT_STEPS + 1):
        reply = _llm_or_none(
            llm,
            trace,
            f"agent step {step}",
            "You answer questions about one document by using tools. Tools: "
            "search(query) returns passages with ids; read_section(title) returns passages from "
            "that section; finish(ids) ends with the passage ids that answer the question. "
            'Reply with JSON only: {"thought": "...", "tool": "search|read_section|finish", '
            '"input": "query, section title, or list of ids"}.',
            f"Question: {question}\nSections: {sections}\n\n"
            f"So far:\n{scratchpad or '(nothing yet)'}",
            200,
        )
        if not reply:
            break
        try:
            action = parse_json(reply)
        except ValueError:
            break
        if not isinstance(action, dict):
            break
        tool = str(action.get("tool", ""))
        arg = action.get("input")
        if tool == "finish":
            ids = arg if isinstance(arg, list) else []
            chosen = [
                gathered[int(i)] for i in ids if str(i).lstrip("-").isdigit() and int(i) in gathered
            ]
            if chosen:
                return chosen[:k]
            break
        if tool == "read_section":
            title = str(arg or "").lower()
            section = next(
                (s for s in corpus.doc.sections if title and title in s.title.lower()), None
            )
            results = (
                [Hit(c, 0.0) for c in corpus.chunks if c.section_id == section.id][:3]
                if section
                else []
            )
        else:
            results = dense(corpus, str(arg or question)[:300], 3, trace)
        for hit in results:
            gathered.setdefault(hit.chunk.id, hit)
        observation = (
            "\n".join(f"<{h.chunk.id}> {h.chunk.text[:300]}" for h in results) or "no results"
        )
        scratchpad += (
            f"\nThought: {action.get('thought', '')}\nAction: {tool}({arg})\n"
            f"Observation:\n{observation}\n"
        )
    # Out of steps or no LLM: keep what was gathered, or fall back to a plain search.
    hits = sorted(gathered.values(), key=lambda h: -h.score)[:k]
    return hits or dense(corpus, question, k, trace)


RETRIEVERS: dict[str, Retriever] = {
    "naive": naive,
    "hybrid": hybrid,
    "rerank": two_stage,
    "hyde": hyde,
    "hypothetical_questions": hypothetical_questions,
    "sentence_window": sentence_window,
    "parent_document": parent_document,
    "hierarchical": hierarchical,
    "self_query": self_query,
    "multi_hop": multi_hop,
    "corrective": corrective,
    "agentic": agentic,
}


def retrieve(
    corpus: Corpus, rag_type: str, question: str, k: int, llm: LLM, trace: Trace
) -> list[Hit]:
    if rag_type not in RETRIEVERS:
        raise ValueError(f"unknown RAG type: {rag_type}")
    return RETRIEVERS[rag_type](corpus, question, k, llm, trace)
