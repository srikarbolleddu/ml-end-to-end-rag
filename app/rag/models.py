"""The three small ONNX models: two embedders to compare and a cross-encoder reranker.

All run on CPU through ONNX Runtime (no PyTorch), so they fit in the Lambda image and load in
about a second. Files come from scripts/fetch_models.py (pinned revisions, sha256-checked).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS_DIR = Path(__file__).resolve().parents[1] / "model_artifacts"


@dataclass(frozen=True)
class EmbedderSpec:
    key: str
    label: str
    pooling: str  # "cls" or "mean"
    query_prefix: str
    max_tokens: int


EMBEDDERS = {
    "bge-small": EmbedderSpec(
        "bge-small",
        "BGE small en v1.5 (384-d)",
        "cls",
        # bge v1.5's recommended instruction for short queries searching longer passages.
        "Represent this sentence for searching relevant passages: ",
        512,
    ),
    "minilm": EmbedderSpec("minilm", "all-MiniLM-L6-v2 (384-d)", "mean", "", 256),
}


def _session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 0
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Embedder:
    BATCH = 32

    def __init__(self, spec: EmbedderSpec, directory: Path | None = None) -> None:
        directory = directory or MODELS_DIR / spec.key
        self.spec = spec
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(spec.max_tokens)
        self.tokenizer.enable_padding()
        self.session = _session(directory / "model.onnx")
        self.input_names = {i.name for i in self.session.get_inputs()}
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-length embeddings, float32, shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        parts = [
            self._embed_batch(texts[i : i + self.BATCH]) for i in range(0, len(texts), self.BATCH)
        ]
        return np.vstack(parts)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            encodings = self.tokenizer.encode_batch(texts)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        outputs = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})
        hidden = np.asarray(outputs[0], dtype=np.float32)
        if self.spec.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            weights = mask[:, :, None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.maximum(norms, 1e-12)).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.spec.query_prefix + text])[0]


class Reranker:
    """ms-marco MiniLM cross-encoder: reads the query and a passage together and scores how well
    the passage answers it. Far more precise than comparing two embeddings, and far slower, which
    is why it only re-scores the top candidates."""

    def __init__(self, directory: Path | None = None) -> None:
        directory = directory or MODELS_DIR / "reranker"
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding()
        self.session = _session(directory / "model.onnx")
        self.input_names = {i.name for i in self.session.get_inputs()}
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance logits (higher is better), one per passage."""
        if not passages:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            encodings = self.tokenizer.encode_batch([(query, p) for p in passages])
        feed = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        outputs = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1)


@lru_cache(maxsize=2)
def get_embedder(key: str) -> Embedder:
    if key not in EMBEDDERS:
        raise ValueError(f"unknown embedder: {key}")
    return Embedder(EMBEDDERS[key])


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
