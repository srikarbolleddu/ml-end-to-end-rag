from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import settings

RagType = Literal[
    "naive",
    "hybrid",
    "rerank",
    "hyde",
    "hypothetical_questions",
    "sentence_window",
    "parent_document",
    "hierarchical",
    "self_query",
    "multi_hop",
    "corrective",
    "agentic",
]
VectorDb = Literal["numpy", "faiss", "usearch", "lancedb", "qdrant"]
Chunking = Literal["fixed", "recursive", "sentence"]
EmbedderKey = Literal["bge-small", "minilm"]
Synthesis = Literal["stuff", "refine", "tree"]


class ConfigIn(BaseModel):
    rag_type: RagType = "naive"
    db: VectorDb = "numpy"
    chunking: Chunking = "recursive"
    embedder: EmbedderKey = "bge-small"
    k: int = Field(default=settings.DEFAULT_TOP_K, ge=1, le=settings.MAX_TOP_K)
    synthesis: Synthesis = "stuff"


class EvaluateIn(BaseModel):
    config: ConfigIn = ConfigIn()
    question_index: int = Field(ge=0, lt=50)
    generate: bool = True


class AskIn(BaseModel):
    config: ConfigIn = ConfigIn()
    question: str = Field(min_length=3, max_length=settings.MAX_QUESTION_CHARS)


class DocumentOut(BaseModel):
    id: str
    name: str
    chars: int
    pages: int
    sections: list[str]
    expires_at: float | None
    sample: bool


class TestItemOut(BaseModel):
    question: str
    reference: str
    quote: str
    evidence: list[int]


class TestsetOut(BaseModel):
    source: Literal["hand-written", "llm-generated"]
    items: list[TestItemOut]


class RowOut(BaseModel):
    question: str
    retrieval: dict[str, Any] | None = None
    retrieval_ms: float
    answer: str | None
    judge: dict[str, Any] | None
    llm_calls: int
    llm_tokens: int
    trace: dict[str, Any]
    sources: list[dict[str, Any]]
    index: dict[str, Any] = {}
