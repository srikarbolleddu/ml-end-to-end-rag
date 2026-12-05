"""Smoke-test a deployed RAG lab API: `python3 scripts/smoke_http.py https://<api-id>.execute-api...`"""

import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

BASE = sys.argv[1].rstrip("/") + "/api/v1"
SAMPLE = "sample-us-constitution"


def call(path: str, body: dict | None = None) -> tuple[int, Any]:
    time.sleep(0.4)  # stay under the API Gateway burst limit; this tests the API, not the throttle
    data = json.dumps(body).encode() if body is not None else None
    headers = {"content-type": "application/json"} if data is not None else {}
    method = "POST" if data is not None else "GET"
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=40) as response:  # nosec B310
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def main() -> None:
    checks = []
    checks.append(("health", call("/health")[0] == 200))
    status, schema = call("/schema")
    checks.append(("schema", status == 200 and len(schema.get("rag_types", [])) == 12))
    print(
        f"      llm available: {schema.get('llm_available') if isinstance(schema, dict) else '?'}"
    )
    status, samples = call("/samples")
    checks.append(("samples", status == 200 and len(samples.get("samples", [])) == 3))
    status, tests = call(f"/documents/{SAMPLE}/testset", {})
    checks.append(("testset", status == 200 and len(tests.get("items", [])) > 5))
    for db in ("numpy", "faiss", "usearch", "lancedb", "qdrant"):
        status, row = call(
            f"/documents/{SAMPLE}/evaluate",
            {"config": {"db": db, "rag_type": "hybrid"}, "question_index": 0, "generate": False},
        )
        checks.append((f"evaluate on {db}", status == 200 and row.get("retrieval") is not None))
    checks.append(
        (
            "rejects bad config",
            call(f"/documents/{SAMPLE}/ask", {"question": "hi there", "config": {"k": 99}})[0]
            == 422,
        )
    )
    checks.append(
        (
            "unknown upload is gone",
            call("/documents/6f1c1f1e-1111-4111-8111-111111111111")[0] == 404,
        )
    )
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
