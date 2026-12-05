"""Plain data shared by every stage of the pipeline."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Section:
    """A heading and the span of the document text it covers."""

    id: int
    title: str
    start: int
    end: int


@dataclass(frozen=True)
class Document:
    name: str
    text: str
    # Character offset where each page starts (page 1 at index 0). One entry for TXT/MD.
    page_starts: tuple[int, ...]
    sections: tuple[Section, ...]

    def page_at(self, offset: int) -> int:
        page = 1
        for i, start in enumerate(self.page_starts, 1):
            if start <= offset:
                page = i
        return page

    def section_at(self, offset: int) -> Section | None:
        for section in self.sections:
            if section.start <= offset < section.end:
                return section
        return None


@dataclass(frozen=True)
class Chunk:
    """A span of the document. `start`/`end` index into Document.text, which is what lets the
    evaluation check whether a retrieved chunk really contains the evidence for an answer."""

    id: int
    text: str
    start: int
    end: int
    page: int
    section_id: int | None = None
    parent_id: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "page": self.page,
            "section_id": self.section_id,
            "parent_id": self.parent_id,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class Step:
    name: str
    ms: float
    detail: str = ""


@dataclass
class Trace:
    """What a retrieval or answer did: timed steps, LLM calls and tokens."""

    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    llm_tokens: int = 0

    @contextmanager
    def step(self, name: str, detail: str = "") -> Generator[Step]:
        record = Step(name, 0.0, detail)
        started = time.perf_counter()
        try:
            yield record
        finally:
            record.ms = round((time.perf_counter() - started) * 1000, 2)
            self.steps.append(record)

    @property
    def total_ms(self) -> float:
        return round(sum(s.ms for s in self.steps), 2)

    def to_json(self) -> dict[str, Any]:
        return {
            "steps": [{"name": s.name, "ms": s.ms, "detail": s.detail} for s in self.steps],
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
            "total_ms": self.total_ms,
        }
