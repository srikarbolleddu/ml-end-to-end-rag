"""Record API responses for the sample documents into web/src/fixture.json.

The standalone demo page (and the portfolio's mock mode) replay these when no live API is
connected. Recorded: the schema, the samples + benchmark, each sample's test set, and evaluation
rows for the retrieval-only RAG types with default options. With GROQ_API_KEY set, it also records
answers for the first suggested questions (the Ask tab); without it those are sources only.

    uv run python scripts/export_web_fixture.py [OUT]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from app.samples import ORDER  # noqa: E402

OUT = ROOT / "web" / "src" / "fixture.json"
RECORDED_TYPES = ("naive", "hybrid", "rerank", "sentence_window", "parent_document")
ASK_QUESTIONS = 4
SOURCE_CHARS = 500


def trim(row: dict) -> dict:
    for source in row["sources"]:
        if len(source["text"]) > SOURCE_CHARS:
            source["text"] = source["text"][:SOURCE_CHARS].rsplit(" ", 1)[0] + "…"
    return row


def key(doc_id: str, config: dict, index: int | str) -> str:
    parts = [config["rag_type"], config["db"], config["chunking"], config["embedder"], config["k"]]
    return f"{doc_id}|{','.join(str(p) for p in parts)}|{index}"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    client = TestClient(app)
    api = "/api/v1"
    schema = client.get(f"{api}/schema").json()
    defaults = schema["defaults"]
    fixture: dict = {
        "schema": schema | {"llm_available": False},
        "samples": client.get(f"{api}/samples").json(),
        "documents": {},
        "testsets": {},
        "rows": {},
        "answers": {},
    }
    for slug in ORDER:
        doc_id = f"sample-{slug}"
        testset = client.post(f"{api}/documents/{doc_id}/testset").json()
        fixture["testsets"][doc_id] = testset
        for rag_type in RECORDED_TYPES:
            config = defaults | {"rag_type": rag_type}
            for i in range(len(testset["items"])):
                row = client.post(
                    f"{api}/documents/{doc_id}/evaluate",
                    json={"config": config, "question_index": i, "generate": False},
                ).json()
                fixture["rows"][key(doc_id, config, i)] = trim(row)
        for item in testset["items"][:ASK_QUESTIONS]:
            row = client.post(
                f"{api}/documents/{doc_id}/ask",
                json={"config": defaults, "question": item["question"]},
            ).json()
            fixture["answers"][f"{doc_id}|{item['question']}"] = trim(row)
        print(f"{slug}: {len(testset['items'])} questions recorded", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False) + "\n")
    answered = sum(1 for r in fixture["answers"].values() if r["answer"])
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {answered} recorded answers)")


if __name__ == "__main__":
    main()
