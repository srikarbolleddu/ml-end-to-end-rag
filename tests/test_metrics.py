import pytest

from app.eval import metrics, testset
from app.rag.types import Chunk, Hit, Trace
from tests.conftest import DeadLLM, FakeLLM


def _hit(start: int, end: int) -> Hit:
    return Hit(Chunk(0, "x" * (end - start), start, end, 1), 1.0)


def test_locate_ignores_case_spacing_and_curly_quotes():
    text = "Alice said, “Well,  I’ll eat it,”\nand did."
    span = metrics.locate(text, '"well, i\'ll eat it," and did')
    assert span is not None and text[span[0] : span[1]].startswith("Well")
    assert metrics.locate(text, "short") is None
    assert metrics.locate(text, "this sentence is not there") is None


def test_score_retrieval():
    evidence = (100, 200)
    score = metrics.score_retrieval([_hit(0, 50), _hit(90, 180), _hit(150, 400)], evidence)
    assert score.hit and score.reciprocal_rank == pytest.approx(1 / 2)
    assert score.context_precision == pytest.approx(2 / 3)
    assert score.context_recall == pytest.approx(1.0)
    miss = metrics.score_retrieval([_hit(0, 120)], evidence)  # covers only 20% of the evidence
    assert not miss.hit and miss.reciprocal_rank == 0 and miss.context_recall == pytest.approx(0.2)
    assert metrics.score_retrieval([], evidence).context_precision == 0


def test_judge():
    result = metrics.judge("q", "a", [_hit(0, 10)], "ref", FakeLLM(), Trace())
    assert result == {"faithfulness": 1.0, "relevance": 0.5, "correctness": 1.0, "reason": "ok"}
    no_reference = metrics.judge("q", "a", [], None, FakeLLM(), Trace())
    assert no_reference is not None and no_reference["correctness"] is None
    assert metrics.judge("q", "a", [], "r", DeadLLM(), Trace()) is None


def test_summarise_and_percentiles():
    rows = [
        {
            "retrieval": {
                "hit": True,
                "reciprocal_rank": 1.0,
                "context_precision": 0.5,
                "context_recall": 1.0,
                "context_chars": 100,
            },
            "judge": {"faithfulness": 1.0, "relevance": 1.0, "correctness": None},
            "retrieval_ms": 10,
            "llm_calls": 2,
            "llm_tokens": 50,
        },
        {
            "retrieval": {
                "hit": False,
                "reciprocal_rank": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
                "context_chars": 300,
            },
            "judge": None,
            "retrieval_ms": 30,
            "llm_calls": 0,
            "llm_tokens": 0,
        },
    ]
    summary = metrics.summarise(rows)
    assert summary["hit_rate"] == 0.5 and summary["mrr"] == 0.5
    assert summary["faithfulness"] == 1.0 and summary["correctness"] is None
    assert summary["retrieval_ms_p50"] == 20.0 and summary["llm_calls_per_question"] == 1
    assert metrics.percentile([], 0.5) == 0


def test_testset_keeps_only_located_quotes(doc):
    items = testset.generate(doc, 5, FakeLLM(), Trace())
    assert len(items) == 3  # the made-up quote is dropped
    for item in items:
        a, b = item["evidence"]
        assert doc.text[a:b] == item["quote"]
    assert 1 <= len(testset.pick_excerpts(doc, 3)) <= 3
