import logging
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.config import settings
from src.retrieval.router import GraphRAGState
from src.retrieval.schemas import RetrievedContext

logger = logging.getLogger(__name__)

_DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> TextCrossEncoder:
    """Lazily load and cache a FastEmbed TextCrossEncoder model."""
    return TextCrossEncoder(model_name=model_name)


def _select_with_doc_diversity(
    scored: list[RetrievedContext],
    top_k: int,
    max_per_doc: int = 3,
) -> list[RetrievedContext]:
    """Select top_k contexts in descending score order with a per-doc cap when >= 2 docs exist."""
    if top_k <= 0 or not scored:
        return []

    distinct_docs = {ctx.doc_id for ctx in scored}
    if len(distinct_docs) < 2:
        return scored[:top_k]

    selected: list[RetrievedContext] = []
    selected_ids: set[str] = set()
    doc_counts: dict[str, int] = {}

    for ctx in scored:
        if len(selected) >= top_k:
            break
        if doc_counts.get(ctx.doc_id, 0) < max_per_doc:
            selected.append(ctx)
            selected_ids.add(ctx.chunk_id)
            doc_counts[ctx.doc_id] = doc_counts.get(ctx.doc_id, 0) + 1

    if len(selected) < top_k:
        for ctx in scored:
            if len(selected) >= top_k:
                break
            if ctx.chunk_id not in selected_ids:
                selected.append(ctx)
                selected_ids.add(ctx.chunk_id)

    return selected


class CrossEncoderReranker:
    """Merges, deduplicates, and cross-encoder reranks vector and graph contexts."""

    def __init__(
        self,
        model_name: str | None = None,
        cross_encoder: TextCrossEncoder | None = None,
    ) -> None:
        self.model_name = model_name or getattr(
            settings, "reranker_model_name", _DEFAULT_RERANKER_MODEL
        )
        self._cross_encoder = cross_encoder

    def _get_model(self) -> TextCrossEncoder:
        """Return injected or lazily cached TextCrossEncoder instance."""
        if self._cross_encoder is None:
            self._cross_encoder = _load_cross_encoder(self.model_name)
        return self._cross_encoder

    def rerank(
        self,
        query: str,
        vector_contexts: list[RetrievedContext],
        graph_contexts: list[RetrievedContext],
        top_k: int = 6,
    ) -> list[RetrievedContext]:
        """Deduplicate contexts by chunk_id and rerank using a cross-encoder."""
        if top_k <= 0:
            return []

        merged: dict[str, RetrievedContext] = {}
        for ctx in graph_contexts:
            existing = merged.get(ctx.chunk_id)
            if existing is None or ctx.score > existing.score:
                merged[ctx.chunk_id] = ctx

        for ctx in vector_contexts:
            existing = merged.get(ctx.chunk_id)
            if existing is None:
                merged[ctx.chunk_id] = ctx
            elif existing.source_branch != "graph" and ctx.score > existing.score:
                merged[ctx.chunk_id] = ctx

        if not merged:
            return []

        candidates = list(merged.values())
        cleaned_query = query.strip()
        if not cleaned_query:
            return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k]

        try:
            model = self._get_model()
            documents = [ctx.text for ctx in candidates]
            scores = [float(s) for s in model.rerank(cleaned_query, documents)]
            if len(scores) != len(candidates):
                raise ValueError(
                    f"Cross-encoder returned {len(scores)} scores for {len(candidates)} candidates."
                )
            scored = [
                ctx.model_copy(update={"score": score})
                for ctx, score in zip(candidates, scores, strict=True)
            ]
        except Exception as exc:
            logger.warning(
                "Cross-encoder reranking failed (%s); falling back to retrieval scores.",
                exc,
            )
            scored = candidates

        scored.sort(key=lambda item: item.score, reverse=True)
        return _select_with_doc_diversity(scored, top_k=top_k, max_per_doc=3)


@lru_cache(maxsize=1)
def get_shared_reranker() -> CrossEncoderReranker:
    """Return a singleton CrossEncoderReranker instance."""
    return CrossEncoderReranker()


def rerank_node(state: GraphRAGState) -> dict[str, list[RetrievedContext]]:
    """LangGraph node that merges and reranks vector and graph contexts."""
    reranker = get_shared_reranker()
    top_contexts = reranker.rerank(
        query=state["query"],
        vector_contexts=state.get("vector_contexts") or [],
        graph_contexts=state.get("graph_contexts") or [],
    )
    return {"reranked_contexts": top_contexts}
