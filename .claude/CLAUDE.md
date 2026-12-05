# ml-end-to-end-rag

End-to-end RAG lab: 12 retrieval-augmented generation techniques × 5 in-process vector databases
× 3 chunking strategies × 2 embedders, measured on the visitor's own document (or one of three
public-domain samples). FastAPI on Lambda + a demo UI (`web/`, ml-demo-kit's `RagLabDemo`).

## Layout
- `app/rag/` -- ingest (PDF/TXT/MD) · chunking (spans into the doc text) · models (ONNX embedders
  + reranker) · stores (numpy, faiss, usearch, lancedb, qdrant) · corpus (lazy indexes, artifact
  cache) · strategies (the 12 RAG types) · synthesis (stuff/refine/tree).
- `app/eval/` -- testset (LLM-written, quote-located) · metrics (span-based retrieval scores, LLM
  judge) · runner.
- `app/api/routes.py` -- upload / testset / evaluate (one question per request) / ask / delete.
- `app/storage.py` -- S3 (or `.data/docs`) per-document prefix; 1-hour TTL + scheduled sweep.
- `training/benchmark.py` -- the published numbers (`reports/metrics.json`) on hand-written
  questions (`eval/questions.json`, never generated from the corpus).

## Commands
- `uv sync` · `uv run python scripts/fetch_models.py` · `uv run fastapi dev app/main.py`
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run coverage run -m pytest && uv run coverage report && uv run bandit -q -r app training scripts && uv run pip-audit --skip-editable`

## Rules
- Numbers quoted anywhere (README, portfolio, blog) come from `reports/metrics.json` only.
- Never read, print or commit the Groq key. Tests never call Groq or AWS (`tests/conftest.py`).
- Uploaded documents are untrusted: keep the size/page limits, the 1-hour deletion, and the
  prompt guard against instructions inside documents. Answers render as plain text.
- No security-scan exceptions (that's why Chroma was replaced by USearch).
- Infra changes go through the `terraform-aws-deploy` skill and `infra-reviewer` before `apply`;
  dev first, prod only when the owner asks.
