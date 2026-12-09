import argparse
import logging
import time

from fastembed import TextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient

from src.config import settings
from src.retrieval.schemas import RAGResponse, RetrievedContext

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise technical assistant. Answer the user's question strictly "
    "using ONLY the provided context passages. If the context does not contain "
    "enough information, explicitly state what is missing. Cite every factual "
    "claim inline using [doc_id, Page X]."
)


def _build_sync_llm_client(provider: str | None = None) -> tuple[OpenAI, str]:
    """Construct a synchronous OpenAI client and model name for Ollama or Gemini."""
    resolved = (provider or settings.llm_provider).strip().lower()
    if resolved == "gemini":
        return (
            OpenAI(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
            ),
            settings.gemini_model,
        )
    if resolved == "ollama":
        return (
            OpenAI(
                api_key="ollama",
                base_url=settings.ollama_base_url,
            ),
            settings.ollama_model,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER={resolved!r}. Expected 'ollama' or 'gemini'."
    )


class NaiveVectorRAG:
    """Dense-only top-k vector RAG baseline using Qdrant and FastEmbed."""

    def __init__(
        self,
        qdrant_client: QdrantClient | None = None,
        embedder: TextEmbedding | None = None,
        llm_client: OpenAI | None = None,
        model_name: str | None = None,
        provider: str | None = None,
    ) -> None:
        self._owns_qdrant = qdrant_client is None
        self.client = qdrant_client or settings.get_qdrant_client()
        self.embedder = embedder or TextEmbedding(model_name=settings.dense_model_name)
        if llm_client is not None:
            self.llm_client = llm_client
            self.model_name = model_name or settings.ollama_model
        else:
            self.llm_client, default_model = _build_sync_llm_client(provider=provider)
            self.model_name = model_name or default_model

    def close(self) -> None:
        """Close owned Qdrant client to release Windows local storage locks."""
        if self._owns_qdrant and self.client is not None:
            self.client.close()

    def __enter__(self) -> "NaiveVectorRAG":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedContext]:
        """Embed query with dense model and fetch top-k hits from Qdrant."""
        dense_vec = next(iter(self.embedder.embed([query]))).tolist()
        response = self.client.query_points(
            collection_name=settings.qdrant_collection,
            query=dense_vec,
            using="dense",
            limit=top_k,
            with_payload=True,
        )

        contexts: list[RetrievedContext] = []
        for point in response.points:
            payload = point.payload or {}
            text = str(payload.get("text") or payload.get("contextualized_text") or "").strip()
            if not text:
                continue
            raw_pages = payload.get("page_numbers") or []
            page_numbers = [int(p) for p in raw_pages if isinstance(p, int)]
            contexts.append(
                RetrievedContext(
                    chunk_id=str(payload.get("chunk_id") or point.id),
                    doc_id=str(payload.get("doc_id") or "unknown"),
                    section_header=str(payload.get("section_header") or ""),
                    page_numbers=page_numbers,
                    text=text,
                    score=float(point.score),
                    source_branch="vector",
                )
            )
        return contexts

    def query(self, question: str, top_k: int = 5) -> RAGResponse:
        """Run dense-only retrieval and LLM answer generation with latency telemetry."""
        t_start = time.perf_counter()

        t_ret_start = time.perf_counter()
        contexts = self.retrieve(question, top_k=top_k)
        retrieval_latency_ms = (time.perf_counter() - t_ret_start) * 1000.0

        context_blocks: list[str] = []
        for idx, ctx in enumerate(contexts, start=1):
            pages_str = ", ".join(str(p) for p in ctx.page_numbers) if ctx.page_numbers else "?"
            context_blocks.append(
                f"[{idx}] [doc_id={ctx.doc_id}, Page {pages_str}] "
                f"(Section: {ctx.section_header or 'Root'})\n{ctx.text}"
            )

        user_prompt = (
            "Context Passages:\n"
            + ("\n\n".join(context_blocks) if context_blocks else "No context retrieved.")
            + f"\n\nQuestion: {question}"
        )

        t_gen_start = time.perf_counter()
        completion = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        generation_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        answer = (completion.choices[0].message.content or "").strip()

        return RAGResponse(
            query=question,
            answer=answer,
            contexts=contexts,
            route_used="naive_vector",
            retrieval_latency_ms=round(retrieval_latency_ms, 2),
            generation_latency_ms=round(generation_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run dense-only Naive Vector RAG baseline query."
    )
    parser.add_argument(
        "--question",
        type=str,
        default="Which sensors support SPI and operate at 3.3V alongside the ESP32-S3?",
        help="Question to evaluate against the dense vector index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top dense chunks to retrieve.",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini"],
        default=None,
        help="Override LLM_PROVIDER from .env (ollama or gemini).",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    with NaiveVectorRAG(provider=args.provider) as rag:
        result = rag.query(args.question, top_k=args.top_k)

    print(f"\nRoute: {result.route_used}")
    print(f"Question: {result.query}\n")
    print(f"Answer:\n{result.answer}\n")
    print("Retrieved Sources:")
    for i, ctx in enumerate(result.contexts, start=1):
        pages = ",".join(str(p) for p in ctx.page_numbers) or "?"
        print(
            f"  {i}. [{ctx.doc_id}, Page {pages}] "
            f"section={ctx.section_header!r} score={ctx.score:.4f}"
        )
    print(
        f"\nLatency: retrieval={result.retrieval_latency_ms:.2f}ms | "
        f"generation={result.generation_latency_ms:.2f}ms | "
        f"total={result.total_latency_ms:.2f}ms"
    )
