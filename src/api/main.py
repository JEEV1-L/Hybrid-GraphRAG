import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import networkx as nx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import settings
from src.retrieval.baseline_rag import NaiveVectorRAG
from src.retrieval.entity_linker import load_unified_graph
from src.retrieval.graph_rag import HybridGraphRAG
from src.retrieval.schemas import RAGResponse
from src.retrieval.vector_retriever import (
    get_shared_dense_embedder,
    get_shared_qdrant_client,
)

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    """Request payload for Hybrid GraphRAG and Naive Vector RAG queries."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        description="Technical question to answer.",
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=15,
        description="Maximum number of retrieved contexts to return.",
    )
    mode: Literal["hybrid_graph", "naive_vector"] = Field(
        default="hybrid_graph",
        description="Retrieval pipeline mode to execute.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared HybridGraphRAG, NaiveVectorRAG, and graph state once at startup."""
    hybrid_rag = HybridGraphRAG()
    naive_rag = NaiveVectorRAG(
        qdrant_client=get_shared_qdrant_client(),
        embedder=get_shared_dense_embedder(),
    )
    graph = load_unified_graph()

    app.state.hybrid_rag = hybrid_rag
    app.state.naive_rag = naive_rag
    app.state.graph = graph

    try:
        yield
    finally:
        hybrid_rag.close()


app = FastAPI(
    title="Hybrid GraphRAG API",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_graph(fast_app: FastAPI) -> nx.MultiDiGraph:
    """Retrieve the cached graph from app state or load it on demand."""
    graph: nx.MultiDiGraph | None = getattr(fast_app.state, "graph", None)
    if graph is None:
        graph = load_unified_graph()
        fast_app.state.graph = graph
    return graph


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health, Qdrant collection name, and knowledge graph dimensions."""
    try:
        graph = _get_graph(app)
        return {
            "status": "ok",
            "qdrant_collection": settings.qdrant_collection,
            "graph_nodes": graph.number_of_nodes(),
            "graph_edges": graph.number_of_edges(),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Health check failed.")
        raise HTTPException(status_code=500, detail=f"Health check error: {exc}") from exc


@app.post("/query", response_model=RAGResponse)
def query_rag(request: QueryRequest) -> RAGResponse:
    """Execute a RAG query in either hybrid_graph or naive_vector mode."""
    try:
        if request.mode == "hybrid_graph":
            hybrid_rag: HybridGraphRAG | None = getattr(app.state, "hybrid_rag", None)
            if hybrid_rag is None:
                raise HTTPException(
                    status_code=503,
                    detail="HybridGraphRAG service is not initialized.",
                )
            return hybrid_rag.query(request.question, top_k=request.top_k)

        naive_rag: NaiveVectorRAG | None = getattr(app.state, "naive_rag", None)
        if naive_rag is None:
            raise HTTPException(
                status_code=503,
                detail="NaiveVectorRAG service is not initialized.",
            )
        return naive_rag.query(request.question, top_k=request.top_k)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Query execution failed.")
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.get("/graph/stats")
def graph_stats() -> dict[str, Any]:
    """Return node count, edge count, and top-10 highest-degree hub entities."""
    try:
        graph = _get_graph(app)
        ranked_hubs = sorted(
            graph.degree(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )[:10]

        top_hub_entities = [
            {
                "node_id": str(node_id),
                "name": str(graph.nodes[node_id].get("name") or node_id),
                "entity_type": str(graph.nodes[node_id].get("entity_type") or ""),
                "degree": int(degree),
            }
            for node_id, degree in ranked_hubs
        ]

        return {
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "top_hub_entities": top_hub_entities,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to compute graph stats.")
        raise HTTPException(status_code=500, detail=f"Graph stats error: {exc}") from exc
