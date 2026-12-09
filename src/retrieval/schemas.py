from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RetrievedContext(BaseModel):
    """Single retrieved chunk with provenance and scoring metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(
        ...,
        min_length=1,
        description="Deterministic chunk identifier.",
    )
    doc_id: str = Field(
        ...,
        min_length=1,
        description="Source document identifier.",
    )
    section_header: str = Field(
        default="",
        description="Nearest enclosing section heading for the chunk.",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="1-indexed page numbers spanned by this chunk.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Retrieved chunk text content.",
    )
    score: float = Field(
        ...,
        description="Relevance or fusion score assigned by the retrieval branch.",
    )
    source_branch: Literal["vector", "hybrid_vector", "graph"] = Field(
        ...,
        description="Retrieval branch that surfaced this context.",
    )


class RAGResponse(BaseModel):
    """End-to-end RAG response with retrieved contexts, latency telemetry, and graph evidence."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="Original user query.",
    )
    answer: str = Field(
        ...,
        description="Generated answer grounded in retrieved contexts.",
    )
    contexts: list[RetrievedContext] = Field(
        default_factory=list,
        description="Ordered list of retrieved contexts used for generation.",
    )
    route_used: str = Field(
        ...,
        min_length=1,
        description="Pipeline route executed (e.g., 'naive_vector', 'hybrid_graph').",
    )
    retrieval_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Time spent in retrieval in milliseconds.",
    )
    generation_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Time spent in LLM answer generation in milliseconds.",
    )
    total_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Total end-to-end latency in milliseconds.",
    )
    subgraph_triples: list[dict[str, str]] = Field(
        default_factory=list,
        description="Optional knowledge-graph triples retrieved as structured evidence.",
    )
