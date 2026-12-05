"""Embed the sample documents for every chunking strategy and embedder (plus the sentence and
parent/child indexes) into data/sample_artifacts/, where the API reads them. Run at image build."""

from __future__ import annotations

import sys
from pathlib import Path

# Run from the repo root (locally) or the Lambda task root (image build).
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from app import samples  # noqa: E402
from app.api.routes import SAMPLE_ARTIFACTS  # noqa: E402
from app.rag.chunking import CHUNKING  # noqa: E402
from app.rag.corpus import Corpus  # noqa: E402
from app.rag.models import EMBEDDERS, get_embedder  # noqa: E402
from app.storage import DirCache  # noqa: E402


def main() -> None:
    for slug in samples.ORDER:
        cache = DirCache(SAMPLE_ARTIFACTS / slug)
        for embedder in EMBEDDERS:
            for chunking in CHUNKING:
                corpus = Corpus(
                    samples.document(slug), chunking, get_embedder(embedder), "numpy", cache
                )
                corpus.sentence_index()
                corpus.child_index()
                corpus.close()
        print(f"{slug}: embedded", flush=True)


if __name__ == "__main__":
    main()
