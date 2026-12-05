"""The three bundled sample documents (public domain), loaded from data/samples/*.json."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.rag.ingest import build_document
from app.rag.types import Document

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
ORDER = ("us-constitution", "nist-ai-rmf", "alice-in-wonderland")


@lru_cache(maxsize=4)
def _record(slug: str) -> dict[str, Any]:
    if slug not in ORDER:
        raise KeyError(slug)
    return json.loads((SAMPLES_DIR / f"{slug}.json").read_text(encoding="utf-8"))


def meta(slug: str) -> dict[str, Any]:
    return {k: v for k, v in _record(slug).items() if k != "pages"}


@lru_cache(maxsize=4)
def document(slug: str) -> Document:
    record = _record(slug)
    # Samples are curated, so the upload size limits don't apply to them.
    return build_document(record["title"], record["pages"], limits=False)
