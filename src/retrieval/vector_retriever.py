from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import settings
from src.retrieval.router import GraphRAGState
from src.retrieval.schemas import RetrievedContext


@lru_cache(maxsize=1)
def get_shared_qdrant_client() -> QdrantClient:
    """Return a singleton QdrantClient to avoid local storage lock collisions."""
    return settings.get_qdrant_client()


@lru_cache(maxsize=1)
def get_shared_dense_embedder() -> TextEmbedding:
    """Return a cached dense FastEmbed model instance."""
    return TextEmbedding(model_name=settings.dense_model_name)


@lru_cache(maxsize=1)
def get_shared_sparse_embedder() -> SparseTextEmbedding:
    """Return a cached sparse BM25 FastEmbed model instance."""
    return SparseTextEmbedding(model_name=settings.sparse_model_name)


class HybridVectorRetriever:
    """Hybrid dense + sparse BM25 retriever with Qdrant Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        dense_embedder: TextEmbedding | None = None,
        sparse_embedder: SparseTextEmbedding | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.client = qdrant_client or get_shared_qdrant_client()
        self.dense_embedder = dense_embedder or get_shared_dense_embedder()
        self.sparse_embedder = sparse_embedder or get_shared_sparse_embedder()
        self.collection_name = collection_name or settings.qdrant_collection

    def search(self, queries: list[str], top_k: int = 8) -> list[RetrievedContext]:
        """Run hybrid dense+sparse RRF search across sub-queries and deduplicate by chunk_id."""
        cleaned_queries = [q.strip() for q in queries if q and q.strip()]
        if not cleaned_queries or top_k <= 0:
            return []

        best_by_chunk: dict[str, RetrievedContext] = {}

        for query in cleaned_queries:
            dense_vec = next(iter(self.dense_embedder.embed([query]))).tolist()
            sparse_emb = next(iter(self.sparse_embedder.embed([query])))
            sparse_vec = models.SparseVector(
                indices=sparse_emb.indices.tolist(),
                values=sparse_emb.values.tolist(),
            )

            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(query=dense_vec, using="dense", limit=top_k * 2),
                    models.Prefetch(query=sparse_vec, using="sparse", limit=top_k * 2),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

            for point in response.points:
                payload = point.payload or {}
                text = str(
                    payload.get("text") or payload.get("contextualized_text") or ""
                ).strip()
                if not text:
                    continue

                chunk_id = str(payload.get("chunk_id") or point.id)
                doc_id = str(payload.get("doc_id") or "unknown")
                section_header = str(payload.get("section_header") or "")
                raw_pages = payload.get("page_numbers") or []
                page_numbers = [int(p) for p in raw_pages if isinstance(p, int)]
                score = float(point.score or 0.0)

                candidate = RetrievedContext(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    section_header=section_header,
                    page_numbers=page_numbers,
                    text=text,
                    score=score,
                    source_branch="hybrid_vector",
                )

                existing = best_by_chunk.get(chunk_id)
                if existing is None or candidate.score > existing.score:
                    best_by_chunk[chunk_id] = candidate

        ranked = sorted(
            best_by_chunk.values(),
            key=lambda item: item.score,
            reverse=True,
        )
        return ranked[:top_k]


@lru_cache(maxsize=1)
def get_shared_hybrid_retriever() -> HybridVectorRetriever:
    """Return a singleton HybridVectorRetriever sharing cached client and embedders."""
    return HybridVectorRetriever()


def vector_search_node(state: GraphRAGState) -> dict[str, list[RetrievedContext]]:
    """LangGraph node that executes hybrid vector search over decomposed sub-queries."""
    route_decision = state.get("route_decision")
    if route_decision is not None and route_decision.sub_queries:
        queries = route_decision.sub_queries
    else:
        queries = [state["query"]]

    retriever = get_shared_hybrid_retriever()
    results = retriever.search(queries=queries)
    return {"vector_contexts": results}
