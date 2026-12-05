"""Split a document into chunks. Every chunk keeps its character span in the document, so
evaluation can tell exactly whether a retrieved chunk holds the evidence for an answer.

Strategies (the article's "optimise your chunking" advice, made comparable):
- fixed: ~800-character windows with 120 characters of overlap, cut at whitespace.
- recursive: paragraphs merged up to ~900 characters; an oversized paragraph splits at sentences.
- sentence: groups of whole sentences up to ~450 characters (small, precise chunks).

Plus the two structures some RAG types need:
- sentences(): every sentence on its own (sentence-window retrieval).
- parent_child(): ~2000-character parents, each split into ~400-character children.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.rag.types import Chunk, Document

CHUNKING = ("fixed", "recursive", "sentence")

# A sentence ends at . ! or ? followed by whitespace and a capital, digit or quote; common
# abbreviations ("e.g.", "U.S.", "Sec.") don't count.
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "U.S.",
    "Sec.",
    "No.",
    "Fig.",
    "vs.",
    "Mr.",
    "Dr.",
    "etc.",
    "Art.",
)


def _spans(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in pattern.finditer(text):
        piece = text[start : match.start()]
        if piece.rstrip().endswith(_ABBREVIATIONS):
            continue
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence spans in text[start:end]; paragraph breaks always end a sentence."""
    end = len(text) if end is None else end
    result: list[tuple[int, int]] = []
    for para_start, para_end in paragraph_spans(text, start, end):
        para = text[para_start:para_end]
        result.extend((para_start + a, para_start + b) for a, b in _spans(para, _SENTENCE_END))
    return result


def paragraph_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    spans = []
    for match in re.finditer(r"[^\n](?:.|\n(?!\n))*", text[start:end]):
        spans.append((start + match.start(), start + match.end()))
    return spans


def _make(doc: Document, spans: list[tuple[int, int]], **extra: int | None) -> list[Chunk]:
    chunks = []
    for i, (a, b) in enumerate(spans):
        # Trim whitespace while keeping offsets exact.
        while a < b and doc.text[a].isspace():
            a += 1
        while b > a and doc.text[b - 1].isspace():
            b -= 1
        section = doc.section_at(a)
        chunks.append(
            Chunk(
                id=i,
                text=doc.text[a:b],
                start=a,
                end=b,
                page=doc.page_at(a),
                section_id=section.id if section else None,
                **extra,
            )
        )
    return chunks


def _merge(units: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    """Greedily merge consecutive spans while the merged span stays within `limit` chars."""
    merged: list[tuple[int, int]] = []
    for a, b in units:
        if merged and b - merged[-1][0] <= limit:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def fixed(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    text = doc.text
    spans = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > start else end
        spans.append((start, end))
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        space = text.find(" ", nxt, end)
        start = space + 1 if space != -1 else nxt
    return _make(doc, spans)


def recursive(doc: Document, size: int = 900) -> list[Chunk]:
    units: list[tuple[int, int]] = []
    for a, b in paragraph_spans(doc.text):
        if b - a <= size:
            units.append((a, b))
        else:
            units.extend(_merge(sentence_spans(doc.text, a, b), size))
    return _make(doc, _merge(units, size))


def sentence(doc: Document, size: int = 450) -> list[Chunk]:
    return _make(doc, _merge(sentence_spans(doc.text), size))


def sentences(doc: Document) -> list[Chunk]:
    return _make(doc, sentence_spans(doc.text))


def parent_child(
    doc: Document, parent_size: int = 2000, child_size: int = 400
) -> tuple[list[Chunk], list[Chunk]]:
    parents = recursive(doc, parent_size)
    children: list[Chunk] = []
    for parent in parents:
        spans = _merge(sentence_spans(doc.text, parent.start, parent.end), child_size)
        for child in _make(doc, spans, parent_id=parent.id):
            children.append(
                Chunk(
                    id=len(children),
                    text=child.text,
                    start=child.start,
                    end=child.end,
                    page=child.page,
                    section_id=child.section_id,
                    parent_id=parent.id,
                )
            )
    return parents, children


STRATEGIES: dict[str, Callable[[Document], list[Chunk]]] = {
    "fixed": fixed,
    "recursive": recursive,
    "sentence": sentence,
}


def chunk(doc: Document, strategy: str) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy: {strategy}")
    return STRATEGIES[strategy](doc)
