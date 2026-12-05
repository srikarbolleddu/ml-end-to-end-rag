import time

import pytest

from app.core.config import settings
from app.storage import get_store
from tests.conftest import TEXT

API = settings.API_V1_STR


def _upload(client, text: str = TEXT, name: str = "handbook.txt"):
    return client.post(f"{API}/documents", files={"file": (name, text.encode(), "text/plain")})


def test_schema_and_samples(client):
    body = client.get(f"{API}/schema").json()
    assert len(body["rag_types"]) == 12 and len(body["vector_dbs"]) == 5
    assert body["defaults"]["rag_type"] == "naive"
    assert body["llm_available"] is False
    samples = client.get(f"{API}/samples").json()["samples"]
    assert [s["id"] for s in samples] == [
        "sample-us-constitution",
        "sample-nist-ai-rmf",
        "sample-alice-in-wonderland",
    ]
    assert all("pages" not in s for s in samples)


def test_upload_testset_evaluate_ask_delete(client, fake_llm):
    doc = _upload(client).json()
    doc_id = doc["id"]
    assert doc["sample"] is False and doc["expires_at"] > time.time()

    tests = client.post(f"{API}/documents/{doc_id}/testset").json()
    assert tests["source"] == "llm-generated" and len(tests["items"]) == 3
    calls = fake_llm.calls
    assert client.post(f"{API}/documents/{doc_id}/testset").json() == tests
    assert fake_llm.calls == calls  # cached

    config = {"rag_type": "hybrid", "db": "faiss", "chunking": "sentence", "k": 3}
    row = client.post(
        f"{API}/documents/{doc_id}/evaluate", json={"config": config, "question_index": 0}
    ).json()
    assert row["retrieval"]["hit"] is True
    assert row["answer"] and row["judge"]["faithfulness"] == 1.0
    assert row["sources"] and row["trace"]["steps"]
    assert row["index"]["chunks"] > 0

    answer = client.post(
        f"{API}/documents/{doc_id}/ask",
        json={"config": config, "question": "When was kerosene used?"},
    ).json()
    assert "1860" in answer["answer"] and answer["judge"]["correctness"] is None

    assert client.delete(f"{API}/documents/{doc_id}").status_code == 204
    assert client.get(f"{API}/documents/{doc_id}").status_code == 404


def test_sample_document_uses_hand_written_questions(client, fake_llm):
    tests = client.post(f"{API}/documents/sample-us-constitution/testset").json()
    assert tests["source"] == "hand-written" and len(tests["items"]) == 14
    row = client.post(
        f"{API}/documents/sample-us-constitution/evaluate",
        json={"question_index": 0, "generate": False},
    ).json()
    assert row["answer"] is None and "hit" in row["retrieval"]
    assert fake_llm.calls == 0
    assert client.delete(f"{API}/documents/sample-us-constitution").status_code == 400
    assert client.get(f"{API}/documents/sample-nope").status_code == 404


def test_no_llm_degrades(client):
    doc_id = _upload(client).json()["id"]
    assert client.post(f"{API}/documents/{doc_id}/testset").status_code == 503
    assert (
        client.post(f"{API}/documents/{doc_id}/evaluate", json={"question_index": 0}).status_code
        == 409
    )
    row = client.post(
        f"{API}/documents/{doc_id}/ask", json={"question": "When was kerosene used?"}
    ).json()
    assert row["answer"] is None and row["sources"]


def test_expired_documents_are_refused_and_swept(client, monkeypatch):
    doc_id = _upload(client).json()["id"]
    monkeypatch.setattr(settings, "DOC_TTL_SECONDS", -1)
    assert client.get(f"{API}/documents/{doc_id}").status_code == 404
    doc_id = _upload(client).json()["id"]
    assert get_store().sweep() == 1
    monkeypatch.setattr(settings, "DOC_TTL_SECONDS", 3600)
    assert client.get(f"{API}/documents/{doc_id}").status_code == 404


@pytest.mark.parametrize(
    "bad", ["not-a-uuid", "12345678-1234-1234-1234-123456789012", "sample-../../etc"]
)
def test_rejects_bad_ids(client, bad):
    assert client.get(f"{API}/documents/{bad}").status_code in (404, 422)


def test_validation_and_limits(client, monkeypatch):
    assert _upload(client, "\x00binary").status_code == 422
    doc_id = _upload(client).json()["id"]
    assert (
        client.post(f"{API}/documents/{doc_id}/ask", json={"question": "x" * 600}).status_code
        == 422
    )
    assert (
        client.post(
            f"{API}/documents/{doc_id}/ask", json={"question": "ok?", "config": {"db": "pinecone"}}
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"{API}/documents/{doc_id}/ask", json={"question": "ok?", "config": {"k": 99}}
        ).status_code
        == 422
    )
    big = client.post(
        f"{API}/documents/{doc_id}/ask",
        content=b"{" + b" " * 20000 + b"}",
        headers={"content-type": "application/json"},
    )
    assert big.status_code == 413
    monkeypatch.setattr(settings, "DAILY_UPLOAD_CAP", 0)
    assert _upload(client).status_code == 429


def test_rate_limit_and_headers(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 1)
    assert _upload(client).status_code == 201
    response = _upload(client)
    assert response.status_code == 429 and response.headers["retry-after"] == "60"
    health = client.get(f"{API}/health")
    assert health.json() == {"status": "ok"}
    assert (
        health.headers["cache-control"] == "no-store"
        and health.headers["x-content-type-options"] == "nosniff"
    )


def test_lambda_sweep_event(monkeypatch):
    from app import lambda_handler

    monkeypatch.setattr(
        lambda_handler, "get_store", lambda: type("S", (), {"sweep": lambda self: 3})()
    )
    assert lambda_handler.handler({"source": "aws.events"}, None) == {"deleted": 3}
