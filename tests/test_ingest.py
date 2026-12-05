import pytest

from app.core.config import settings
from app.rag.ingest import IngestError, build_document, clean, detect_sections, load
from tests.conftest import TEXT


def _pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one text line per page (no PDF library needed)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = "%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode()


def test_text_upload_keeps_sections_and_offsets():
    doc = load("handbook.txt", TEXT.encode())
    titles = [s.title for s in doc.sections]
    assert "Section 1. The Lamp" in titles and "Section 2. The Logbook" in titles
    lamp = next(s for s in doc.sections if s.title == "Section 1. The Lamp")
    assert "whale oil" in doc.text[lamp.start : lamp.end]
    assert doc.page_starts == (0,)


def test_markdown_headings():
    md = (
        "# Guide\n\n"
        + "Intro text here. " * 20
        + "\n\n## Setup\n\n"
        + "Setup words. " * 30
        + "\n\n## Usage\n\n"
        + "Usage words. " * 30
    )
    doc = load("guide.md", md.encode())
    assert [s.title for s in doc.sections] == ["Guide", "Setup", "Usage"]


def test_pdf_pages_are_tracked():
    body = "word " * 60
    doc = load("doc.pdf", _pdf([f"Page one {body}", f"Page two {body}", f"Page three {body}"]))
    assert len(doc.page_starts) == 3
    assert doc.page_at(doc.text.index("Page two")) == 2
    assert doc.page_at(len(doc.text) - 1) == 3


def test_pdf_page_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_PAGES", 2)
    with pytest.raises(IngestError, match="more than 2 pages"):
        load("doc.pdf", _pdf(["a " * 200, "b " * 200, "c " * 200]))


def test_broken_pdf_is_a_clean_error():
    with pytest.raises(IngestError, match="Couldn't read"):
        load("doc.pdf", b"%PDF-1.4 this is not really a pdf")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x00\x01\x02binary", "Only PDF"),
        (b"too short", "Not enough text"),
    ],
)
def test_rejects_bad_files(data, message):
    with pytest.raises(IngestError, match=message):
        load("x.txt", data)


def test_size_limits(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100)
    with pytest.raises(IngestError, match="larger than"):
        load("x.txt", b"a" * 101)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 10_000_000)
    monkeypatch.setattr(settings, "MAX_CHARS", 300)
    with pytest.raises(IngestError, match="more than 300"):
        build_document("x", ["word " * 100])
    assert build_document("x", ["word " * 100], limits=False).text


def test_clean_joins_hyphenated_words_and_spaces():
    assert clean("institu-\ntional  text\r\n\n\n\nnext") == "institutional text\n\nnext"


def test_no_headings_falls_back_to_parts():
    sections = detect_sections("plain words " * 1500)
    assert [s.title for s in sections][:2] == ["Part 1", "Part 2"]
    assert sections[-1].end == len("plain words " * 1500)
