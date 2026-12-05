import numpy as np
import pytest

from app.rag.stores import VECTOR_DBS, Filter, make_store


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(120, 32)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    payloads = [{"section_id": i % 5, "page": 1 + i // 10} for i in range(120)]
    query = vectors[17] + 0.05 * rng.normal(size=32).astype(np.float32)
    return vectors, payloads, query / np.linalg.norm(query)


@pytest.mark.parametrize("kind", VECTOR_DBS)
def test_every_database_agrees_with_numpy(kind, data):
    vectors, payloads, query = data
    reference = make_store("numpy")
    reference.build(list(range(120)), vectors, payloads)
    store = make_store(kind)
    store.build(list(range(120)), vectors, payloads)
    try:
        got = store.search(query, 5)
        want = reference.search(query, 5)
        assert [i for i, _ in got] == [i for i, _ in want]
        assert got[0][1] == pytest.approx(want[0][1], abs=1e-3)

        where = Filter(section_ids=frozenset({2, 3}), page_min=3, page_max=8)
        filtered = store.search(query, 6, where)
        assert filtered
        assert all(
            payloads[i]["section_id"] in (2, 3) and 3 <= payloads[i]["page"] <= 8
            for i, _ in filtered
        )
        assert [i for i, _ in filtered] == [i for i, _ in reference.search(query, 6, where)]
    finally:
        store.close()


def test_filter_logic():
    assert Filter().empty
    f = Filter(section_ids=frozenset({1}), page_min=2)
    assert f.allows({"section_id": 1, "page": 3})
    assert not f.allows({"section_id": 1, "page": 1})
    assert not f.allows({"section_id": 2, "page": 3})
    with pytest.raises(ValueError, match="unknown vector database"):
        make_store("pinecone")


def test_empty_filter_result():
    store = make_store("faiss")
    store.build([0, 1], np.eye(2, dtype=np.float32), [{"section_id": 0, "page": 1}] * 2)
    assert (
        store.search(np.array([1, 0], dtype=np.float32), 2, Filter(section_ids=frozenset({9})))
        == []
    )
