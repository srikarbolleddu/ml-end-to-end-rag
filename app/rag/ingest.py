"""Turn an uploaded PDF, TXT or Markdown file into clean text with page and section metadata.

Uploads are untrusted: size, page and character limits are checked before and after parsing, the
file type comes from its bytes (not its name), and parser failures become a plain ValueError.
"""

from __future__ import annotations

import io
import re

from app.core.config import settings
from app.rag.types import Document, Section

PDF_MAGIC = b"%PDF-"
# Lines that look like headings in plain text and PDFs: "Article I.", "Section 2", "1.3 Scope",
# "MAP 1.1", or a short line in Title Case / ALL CAPS with no final full stop.
_NUMBERED = re.compile(
    r"^(?:(?:article|section|chapter|part|appendix)\s+[\w.]+|\d+(?:\.\d+)*\.?\s+[A-Z]).{0,80}$",
    re.IGNORECASE,
)
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
FALLBACK_SECTION_CHARS = 6000


class IngestError(ValueError):
    """The file can't be used; the message is safe to show to the visitor."""


def load(name: str, data: bytes) -> Document:
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise IngestError(f"File is larger than {settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if data.startswith(PDF_MAGIC):
        pages = _pdf_pages(data)
        markdown = False
    else:
        if b"\x00" in data[:4096]:
            raise IngestError("Only PDF, TXT and Markdown files are supported.")
        text = data.decode("utf-8", errors="replace")
        pages = [text]
        markdown = name.lower().endswith((".md", ".markdown"))
    return build_document(name, pages, markdown=markdown)


def _pdf_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs aren't supported.")
        if len(reader.pages) > settings.MAX_PAGES:
            raise IngestError(f"PDF has more than {settings.MAX_PAGES} pages.")
        return [page.extract_text() or "" for page in reader.pages]
    except IngestError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as error:
        raise IngestError("Couldn't read that PDF.") from error


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated across lines
    text = re.sub(r"[  ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_document(
    name: str, pages: list[str], *, markdown: bool = False, limits: bool = True
) -> Document:
    cleaned = [clean(p) for p in pages]
    starts: list[int] = []
    parts: list[str] = []
    offset = 0
    for page in cleaned:
        starts.append(offset)
        parts.append(page)
        offset += len(page) + 2
    text = "\n\n".join(parts)
    if limits and len(text) > settings.MAX_CHARS:
        raise IngestError(f"Document has more than {settings.MAX_CHARS:,} characters of text.")
    if len(text) < settings.MIN_CHARS:
        raise IngestError(
            "Not enough text found (scanned PDFs without a text layer can't be used)."
        )
    return Document(name, text, tuple(starts), detect_sections(text, markdown=markdown))


def _is_heading(line: str, markdown: bool) -> str | None:
    line = line.strip()
    if markdown:
        match = _MD_HEADING.match(line)
        return match.group(1) if match else None
    if (
        not 3 <= len(line) <= 90
        or line.endswith((".", ",", ";", ":"))
        and not _NUMBERED.match(line)
    ):
        return None
    if _NUMBERED.match(line):
        return line.rstrip(".")
    words = [w for w in re.split(r"\s+", line) if w[:1].isalpha()]
    if not words or len(words) > 12:
        return None
    if line.isupper() and len(words) >= 1:
        return line
    small = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
    if all(w[0].isupper() or w.lower() in small for w in words) and words[0][0].isupper():
        return line
    return None


def detect_sections(text: str, *, markdown: bool = False) -> tuple[Section, ...]:
    """Sections from headings; if a document has too few, fixed-size pseudo-sections instead,
    so hierarchical retrieval and self-query filters always have something to work with."""
    headings: list[tuple[int, str]] = []
    offset = 0
    # A heading has to start a new line of thought: the line before it is blank, ends a
    # sentence, or is itself a heading. That keeps wrapped body text from passing as headings.
    boundary = True
    for line in text.split("\n"):
        stripped = line.strip()
        title = _is_heading(stripped, markdown) if (boundary or markdown) else None
        if title:
            headings.append((offset, title))
        boundary = (
            stripped == "" or bool(title) or stripped.endswith((".", ":", ";", "!", "?", ")"))
        )
        offset += len(line) + 1

    # Drop headings with almost nothing under them (tables of contents, running headers).
    kept: list[tuple[int, str]] = []
    for i, (start, title) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        if end - start >= 200:
            kept.append((start, title))
    if len(kept) < 2:
        kept = [
            (start, f"Part {i + 1}")
            for i, start in enumerate(range(0, len(text), FALLBACK_SECTION_CHARS))
        ]
    if kept[0][0] > 0:
        kept.insert(0, (0, "Introduction"))
    sections = []
    for i, (start, title) in enumerate(kept):
        end = kept[i + 1][0] if i + 1 < len(kept) else len(text)
        sections.append(Section(i, title[:120], start, end))
    return tuple(sections)
