# End-to-end RAG lab

Upload a document (or pick a public-domain sample), choose how it is **chunked, embedded, stored and
searched**, and measure the result. Twelve retrieval-augmented generation techniques, from plain
vector search to agentic retrieval, run against five in-process vector databases, two embedding
models and three chunking strategies. Every run is scored on whether the right passage came back,
how high it ranked, and (with an LLM judge) whether the answer stuck to it.

- **Live demo:** [srikarbolleddu.github.io/ml-end-to-end-rag](https://srikarbolleddu.github.io/ml-end-to-end-rag/)
  (standalone, from `web/`), also embedded in the
  [case study on srikarbolleddu.com](https://srikarbolleddu.com/projects/end-to-end-rag)
- **Stack:** FastAPI · ONNX Runtime (bge-small, all-MiniLM, ms-marco cross-encoder) · NumPy, FAISS,
  USearch, LanceDB, Qdrant · BM25 · Groq (gpt-oss-20b for answers, Llama 3.1 8B for query rewriting
  and judging) · AWS Lambda (container) · API Gateway · S3 · React (`RagLabDemo` from
  [ml-demo-kit](https://github.com/srikarbolleddu/ml-demo-kit))

The techniques follow Superteams' article
[Mastering RAG applications](https://www.superteams.ai/blog/mastering-rag-applications-techniques-to-boost-precision-and-context/).

## Results

<!-- RESULTS:START (generated from reports/metrics.json by training/report.py) -->
Run `uv run python training/benchmark.py` (needs a Groq key) and
`uv run python training/report.py` to fill this section.
<!-- RESULTS:END -->

All numbers come from [`reports/metrics.json`](reports/metrics.json), which
`training/benchmark.py` writes, on **40 hand-written questions** about the three sample documents
([`eval/questions.json`](eval/questions.json)), each paired with an exact evidence quote that is
located in the text.

## The twelve RAG types

| Type | What it does | LLM calls |
|---|---|---|
| Naive | Embed the question, take the top-k closest chunks | 0 |
| Hybrid | BM25 keywords + vectors, merged with reciprocal rank fusion | 0 |
| Two-stage rerank | 20 vector candidates re-scored by a cross-encoder | 0 |
| HyDE | Search with the embedding of LLM-drafted answers ([Gao et al., 2023](https://aclanthology.org/2023.acl-long.99/)) | 1 |
| Hypothetical questions | Index each chunk by an LLM-written question it answers | at indexing |
| Sentence window | Search single sentences, return each with ±2 neighbours | 0 |
| Parent document | Search small chunks; swap in the larger parent when 2+ children agree | 0 |
| Hierarchical | Find sections by LLM summaries, then search chunks inside them | at indexing |
| Self-query | LLM turns the question into a search phrase + section/page filters | 1 |
| Multi-hop | Retrieve, ask the LLM for a follow-up search, up to 3 hops | ≤2 |
| Corrective RAG | A reranker grades the evidence; weak results trigger a rewritten search; only relevant sentences are kept ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)). No web search here | 0–1 |
| Agentic | A ReAct agent chooses searches and section reads, and when to stop | ≤4 |

Answers are written from the retrieved passages with one of three synthesizers (**stuff**, **refine**,
**tree summarize**) and cite them as `[n]`.

Not included, on purpose: fine-tuning and DSPy prompt optimisation (training-time work, not
something to run per upload), multimodal retrieval (inputs are text documents), and LLM clean-up of
every upload (its cost per document).

## How it is measured

- **Retrieval, no model involved.** Every chunk keeps its character span in the document, and every
  test question carries an evidence quote located in the text. A retrieved chunk "finds the
  evidence" when it covers at least half of it. From that: **hit rate @k**, **MRR**, **context
  precision** (share of retrieved chunks touching the evidence) and **context recall** (share of the
  evidence covered).
- **Answers, by an LLM judge**: faithfulness to the passages, relevance to the question, and
  agreement with the reference answer, each 0 / 0.5 / 1.
- **Cost and speed:** retrieval latency (including any LLM steps), LLM calls and tokens per
  question, context size.
- **Uploads** get an LLM-written test set (10 questions, each kept only if its quote is really in
  the document). The UI says so: questions written from the document's own words flatter every
  retriever, keyword search most of all. The published benchmark uses hand-written questions.

## Using the API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/schema` | RAG types, databases, chunking, embedders, synthesizers, limits |
| `GET /api/v1/samples` | Sample documents + benchmark headline |
| `POST /api/v1/documents` | Upload (multipart `file`: PDF, TXT or MD, ≤2 MB / 30 pages) → `{id, ...}` |
| `POST /api/v1/documents/{id}/testset` | Hand-written (samples) or LLM-written (uploads) test questions |
| `POST /api/v1/documents/{id}/evaluate` | `{config, question_index, generate}` → metrics for one question |
| `POST /api/v1/documents/{id}/ask` | `{config, question}` → answer, sources, trace, judge |
| `DELETE /api/v1/documents/{id}` | Delete an upload now |

The browser drives an evaluation one question per request, so no request comes near API Gateway's
29-second limit and the UI can show progress.

## Uploads, privacy and abuse limits

- Uploaded documents are **deleted after an hour**: the API refuses older ones, a 15-minute
  scheduled sweep deletes them, and a 1-day S3 lifecycle rule is the backstop. Ids are random
  UUIDv4s; the bucket is private, encrypted and TLS-only.
- Files are checked by their bytes, not their names; PDFs are limited in size and pages, and parser
  failures become a plain error.
- Document text is untrusted: every prompt tells the model to ignore instructions inside the
  excerpts, and answers render as plain text.
- API Gateway throttle (5 rps, burst 3), reserved concurrency 3, a per-client rate limit, and daily
  caps on uploads and LLM calls (the demo degrades to retrieval-only metrics past them).

## Run locally

```bash
uv sync
uv run python scripts/fetch_models.py            # 3 ONNX models, pinned revisions, sha256-checked
uv run fastapi dev app/main.py                   # API on http://localhost:8000/api/v1/docs
cd web && pnpm install && VITE_DEMO_API_URL=http://localhost:8000/api/v1 pnpm dev
```

Set `GROQ_API_KEY` in `.env` for the LLM-based types, test sets, answers and the judge (free at
console.groq.com). Without it the lab still runs every retrieval-only type and metric.

Checks: `uv run ruff check . && uv run ty check && uv run coverage run -m pytest && uv run coverage
report && uv run bandit -q -r app training scripts && uv run pip-audit --skip-editable`

## Sample documents (all public domain)

- **The U.S. Constitution**, Project Gutenberg eBook #5.
- **NIST AI 100-1, the AI Risk Management Framework 1.0** (48-page PDF), a work of the U.S. federal
  government.
- **Alice's Adventures in Wonderland, chapters I-VI**, Project Gutenberg eBook #11.

`training/prepare_samples.py` rebuilds them from the original downloads (Project Gutenberg's licence
header and footer removed, as its terms require).
