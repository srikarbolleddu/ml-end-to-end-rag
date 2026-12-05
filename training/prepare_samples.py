"""Build the three sample documents (all public domain) from their original downloads.

    python training/prepare_samples.py RAW_DIR

RAW_DIR holds the files as published (fetch them with the URLs below). Output goes to
data/samples/<slug>.json as {slug, title, source, licence, kind, pages[]}: text per page, so the
PDF sample keeps its page numbers. Project Gutenberg's licence header and footer are removed, as
its terms require when redistributing the public-domain text without the trademark.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"

SAMPLES = [
    {
        "slug": "us-constitution",
        "title": "The U.S. Constitution",
        "file": "constitution-pg5.txt",
        "source": "https://www.gutenberg.org/ebooks/5",
        "licence": "Public domain (U.S. founding document; Project Gutenberg eBook #5)",
        "kind": "legal text with articles and amendments",
    },
    {
        "slug": "nist-ai-rmf",
        "title": "NIST AI Risk Management Framework 1.0",
        "file": "nist-ai-rmf-1.0.pdf",
        "source": "https://doi.org/10.6028/NIST.AI.100-1",
        "licence": "Public domain (work of the U.S. federal government, NIST AI 100-1)",
        "kind": "48-page technical PDF",
    },
    {
        "slug": "alice-in-wonderland",
        "title": "Alice's Adventures in Wonderland, chapters I-VI",
        "file": "alice-pg11.txt",
        "source": "https://www.gutenberg.org/ebooks/11",
        "licence": "Public domain (Lewis Carroll, 1865; Project Gutenberg eBook #11)",
        "kind": "narrative fiction",
    },
]


def gutenberg_body(text: str) -> str:
    start = re.search(r"\*\*\* START OF TH[EI]S? PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* END OF TH[EI]S? PROJECT GUTENBERG EBOOK", text)
    if not start or not end:
        raise ValueError("Project Gutenberg markers not found")
    return text[start.end() : end.start()].strip()


def main() -> int:
    raw = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    for sample in SAMPLES:
        path = raw / sample["file"]
        if path.suffix == ".pdf":
            from pypdf import PdfReader

            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        else:
            body = gutenberg_body(path.read_text(encoding="utf-8")).replace("\r\n", "\n")
            if sample["slug"] == "alice-in-wonderland":
                body = body[body.index("\nCHAPTER I.\n") : body.index("\nCHAPTER VII.\n")].strip()
            pages = [body]
        record = {k: v for k, v in sample.items() if k != "file"} | {"pages": pages}
        (OUT / f"{sample['slug']}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1)
        )
        print(f"{sample['slug']}: {len(pages)} pages, {sum(map(len, pages)):,} chars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
