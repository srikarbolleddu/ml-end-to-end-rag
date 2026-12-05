import pytest

from app.rag import chunking


@pytest.mark.parametrize("strategy", chunking.CHUNKING)
def test_chunks_are_exact_spans(doc, strategy):
    chunks = chunking.chunk(doc, strategy)
    assert chunks
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text
        assert c.text == c.text.strip()
    # Every word of the document lands in some chunk.
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    letters = [i for i, ch in enumerate(doc.text) if ch.isalpha()]
    assert all(i in covered for i in letters)


def test_sizes(doc):
    assert max(len(c.text) for c in chunking.chunk(doc, "sentence")) <= 450 + 200
    assert max(len(c.text) for c in chunking.fixed(doc, size=200, overlap=40)) <= 200
    with pytest.raises(ValueError, match="unknown chunking"):
        chunking.chunk(doc, "magic")


def test_fixed_overlaps(doc):
    chunks = chunking.fixed(doc, size=200, overlap=40)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))


def test_sentences_and_abbreviations(doc):
    sentences = chunking.sentences(doc)
    assert any(s.text.startswith("The lamp burned whale oil until 1860") for s in sentences)
    spans = chunking.sentence_spans("He met Dr. Smith. Then he left.")
    assert len(spans) == 2


def test_parent_child(doc):
    parents, children = chunking.parent_child(doc, parent_size=400, child_size=120)
    assert len(children) >= len(parents) >= 2
    for child in children:
        assert child.parent_id is not None
        parent = parents[child.parent_id]
        assert parent.start <= child.start and child.end <= parent.end
    assert [c.id for c in children] == list(range(len(children)))
