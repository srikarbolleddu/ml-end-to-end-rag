import pytest

from app.rag import strategies, synthesis
from app.rag.corpus import Corpus, MemoryCache
from app.rag.models import get_embedder
from app.rag.types import Trace
from tests.conftest import DeadLLM, FakeLLM

QUESTION = "When did kerosene replace whale oil?"


@pytest.fixture
def corpus(doc):
    c = Corpus(doc, "sentence", get_embedder("bge-small"), "numpy", MemoryCache())
    yield c
    c.close()


@pytest.mark.parametrize("rag_type", list(strategies.RETRIEVERS))
@pytest.mark.parametrize("llm_factory", [FakeLLM, DeadLLM])
def test_every_type_returns_spans_from_the_document(corpus, rag_type, llm_factory):
    trace = Trace()
    hits = strategies.retrieve(corpus, rag_type, QUESTION, 3, llm_factory(), trace)
    assert 1 <= len(hits) <= 4
    for hit in hits:
        assert corpus.doc.text[hit.chunk.start : hit.chunk.end].strip() == hit.chunk.text
    assert trace.steps
    if llm_factory is DeadLLM and strategies.RAG_TYPES[rag_type].uses_llm:
        assert trace.llm_calls == 0


@pytest.mark.parametrize(
    "rag_type", ["naive", "hybrid", "rerank", "hyde", "sentence_window", "corrective"]
)
def test_finds_the_kerosene_passage(corpus, rag_type):
    hits = strategies.retrieve(corpus, rag_type, QUESTION, 3, FakeLLM(), Trace())
    assert any("kerosene" in h.chunk.text for h in hits)


def test_llm_types_record_calls(corpus):
    for rag_type in [
        "hyde",
        "self_query",
        "multi_hop",
        "agentic",
        "hypothetical_questions",
        "hierarchical",
    ]:
        trace = Trace()
        strategies.retrieve(corpus, rag_type, QUESTION, 3, FakeLLM(), trace)
        assert trace.llm_calls >= 1, rag_type


def test_self_query_applies_the_section_filter(corpus):
    hits = strategies.retrieve(corpus, "self_query", "what goes in the log?", 1, FakeLLM(), Trace())
    logbook = next(s for s in corpus.doc.sections if "Logbook" in s.title)
    assert all(h.chunk.section_id == logbook.id for h in hits)


def test_agentic_returns_what_it_chose(corpus):
    hits = strategies.retrieve(corpus, "agentic", QUESTION, 3, FakeLLM(), Trace())
    assert len(hits) == 1


def test_parent_document_swaps_in_parents(doc):
    c = Corpus(doc, "recursive", get_embedder("bge-small"), "numpy", MemoryCache())
    hits = strategies.retrieve(
        c, "parent_document", "lighthouse keeper duties", 3, DeadLLM(), Trace()
    )
    parents = c.parents()
    assert any(h.chunk in parents for h in hits) or all(h.chunk.parent_id is not None for h in hits)


def test_hypothetical_questions_are_cached(doc):
    cache = MemoryCache()
    fake = FakeLLM()
    c1 = Corpus(doc, "sentence", get_embedder("bge-small"), "numpy", cache)
    strategies.retrieve(c1, "hypothetical_questions", QUESTION, 3, fake, Trace())
    first = fake.calls
    c2 = Corpus(doc, "sentence", get_embedder("bge-small"), "faiss", cache)
    strategies.retrieve(c2, "hypothetical_questions", QUESTION, 3, fake, Trace())
    assert fake.calls == first  # second corpus reuses the cached questions
    assert (
        c1.stats["questions_indexed"].split("/")[0] == c1.stats["questions_indexed"].split("/")[1]
    )


def test_unknown_type(corpus):
    with pytest.raises(ValueError, match="unknown RAG type"):
        strategies.retrieve(corpus, "magic", QUESTION, 3, FakeLLM(), Trace())


@pytest.mark.parametrize("strategy", list(synthesis.SYNTHESIS))
def test_synthesis_strategies(corpus, strategy):
    hits = strategies.retrieve(corpus, "naive", QUESTION, 4, DeadLLM(), Trace())
    trace = Trace()
    fake = FakeLLM()
    answer = synthesis.answer(QUESTION, hits, strategy, fake, trace)
    assert "1860" in answer
    assert set(fake.roles) == {"answer"}
    expected = {
        "stuff": 1,
        "refine": len(hits),
        "tree": (len(hits) + 1) // 2 + (1 if len(hits) > 2 else 0),
    }
    assert trace.llm_calls == expected[strategy]
    assert synthesis.answer(QUESTION, [], strategy, FakeLLM(), Trace()) == synthesis.NO_ANSWER


def test_hypothetical_questions_fuse_questions_with_chunk_text(doc):
    c = Corpus(doc, "recursive", get_embedder("bge-small"), "numpy", MemoryCache())
    hits = strategies.retrieve(c, "hypothetical_questions", QUESTION, 3, FakeLLM(), Trace())
    index = c.question_index(FakeLLM(), Trace())
    assert index is not None
    # Several question units per chunk, all pointing back at real chunks.
    assert len(index.units) > len(c.chunks)
    assert {u.parent_id for u in index.units} <= {ch.id for ch in c.chunks}
    # Results are chunks (not question units), without duplicates.
    ids = [h.chunk.id for h in hits]
    assert len(ids) == len(set(ids)) and all(h.chunk in c.chunks for h in hits)


def test_hypothetical_questions_without_llm_is_plain_search(doc):
    c = Corpus(doc, "recursive", get_embedder("bge-small"), "numpy", MemoryCache())
    hits = strategies.retrieve(c, "hypothetical_questions", QUESTION, 3, DeadLLM(), Trace())
    naive = strategies.retrieve(c, "naive", QUESTION, 3, DeadLLM(), Trace())
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in naive]
