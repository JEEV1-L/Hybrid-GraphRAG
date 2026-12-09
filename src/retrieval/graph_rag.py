import argparse
import logging
import re
import time
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from openai import OpenAI

from src.config import settings
from src.retrieval.entity_linker import link_entities_node
from src.retrieval.graph_retriever import graph_search_node
from src.retrieval.reranker import rerank_node
from src.retrieval.router import GraphRAGState, analyze_and_route
from src.retrieval.schemas import RAGResponse, RetrievedContext
from src.retrieval.vector_retriever import get_shared_qdrant_client, vector_search_node

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a senior hardware and embedded-systems engineering assistant. "
    "Answer the user's question strictly using the provided retrieved context passages "
    "and structured knowledge-graph triples.\n"
    "Rules:\n"
    "1. Synthesize complementary facts across multiple datasheets and graph triples—do NOT "
    "refuse just because no single chunk contains the entire multi-hop answer. Combine "
    "compatible interfaces, pins, and voltage/electrical specs across documents.\n"
    "2. Cite EVERY factual claim inline using the exact format [doc_id, Page X] "
    "(e.g., [esp32_s3_datasheet, Page 14]).\n"
    "3. Only if a specific required parameter is absent from ALL provided contexts and "
    "triples, explicitly state which parameter is missing—never guess or extrapolate."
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


def _format_contexts_block(contexts: list[RetrievedContext]) -> str:
    """Format reranked contexts with explicit source, section, page, and branch headers."""
    if not contexts:
        return "No context passages retrieved."

    blocks: list[str] = []
    for ctx in contexts:
        pages = ", ".join(str(p) for p in ctx.page_numbers) if ctx.page_numbers else "N/A"
        section = ctx.section_header.strip() or "N/A"
        header = (
            f"[Source: {ctx.doc_id} | Section: {section} | "
            f"Page: {pages} | Branch: {ctx.source_branch}]"
        )
        blocks.append(f"{header}\n{ctx.text}")
    return "\n\n---\n\n".join(blocks)


def _format_triples_block(triples: list[dict[str, str]], max_triples: int = 15) -> str:
    """Serialize up to 15 knowledge-graph triples as structured relational evidence."""
    if not triples:
        return "No knowledge-graph triples retrieved."

    lines: list[str] = []
    for triple in triples[:max_triples]:
        subj = triple.get("subject", "")
        pred = triple.get("predicate", "")
        obj = triple.get("object", "")
        doc_id = triple.get("doc_id", "unknown")
        evidence = triple.get("evidence", "").strip()
        line = f"- ({subj}) -[{pred}]-> ({obj}) [doc_id={doc_id}]"
        if evidence:
            line += f' | Evidence: "{evidence}"'
        lines.append(line)
    return "\n".join(lines)


def synthesize_answer_node(state: GraphRAGState) -> dict[str, Any]:
    """LangGraph node that synthesizes a grounded, cited RAGResponse from contexts and triples."""
    query = state["query"]
    route_decision = state.get("route_decision")
    route_used = route_decision.route if route_decision is not None else "multi_hop_graph"
    reranked_contexts = state.get("reranked_contexts") or []
    subgraph_triples = state.get("subgraph_triples") or []

    contexts_text = _format_contexts_block(reranked_contexts)
    triples_text = _format_triples_block(subgraph_triples, max_triples=15)

    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Structured Knowledge-Graph Triples (up to 15):\n{triples_text}\n\n"
        f"Retrieved Context Passages:\n{contexts_text}\n\n"
        "Provide a clear, engineering-grade answer with inline [doc_id, Page X] citations."
    )

    logger.info(
        "Synthesizing answer from %d reranked contexts and %d subgraph triples.",
        len(reranked_contexts),
        len(subgraph_triples),
    )

    t_gen_start = time.perf_counter()
    try:
        client, model_name = _build_sync_llm_client()
        create_kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": _SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if settings.llm_provider.strip().lower() == "ollama":
            create_kwargs["extra_body"] = {"reasoning_effort": "none"}

        completion = client.chat.completions.create(**create_kwargs)
        choice = completion.choices[0] if completion.choices else None
        message = choice.message if choice is not None else None
        raw_content = (message.content or "") if message is not None else ""
        answer = _THINK_BLOCK_RE.sub("", raw_content).strip()
        if not answer and message is not None:
            reasoning_fallback = (
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
                or ""
            )
            answer = _THINK_BLOCK_RE.sub("", str(reasoning_fallback)).strip()
        if not answer:
            finish_reason = getattr(choice, "finish_reason", None)
            logger.warning(
                "LLM returned empty synthesis content (model=%s, finish_reason=%s, contexts=%d, triples=%d).",
                model_name,
                finish_reason,
                len(reranked_contexts),
                len(subgraph_triples),
            )
            answer = (
                f"LLM ({model_name}) returned an empty response "
                f"(finish_reason={finish_reason}) despite {len(reranked_contexts)} "
                f"contexts and {len(subgraph_triples)} graph triples."
            )
    except Exception as exc:
        logger.exception("Answer synthesis LLM call failed for query=%r.", query)
        answer = f"Answer synthesis failed ({type(exc).__name__}): {exc}"
    generation_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0

    response = RAGResponse(
        query=query,
        answer=answer,
        contexts=reranked_contexts,
        route_used=route_used,
        retrieval_latency_ms=0.0,
        generation_latency_ms=generation_latency_ms,
        total_latency_ms=generation_latency_ms,
        subgraph_triples=subgraph_triples,
    )
    return {"final_response": response}


def build_graph_rag_workflow() -> CompiledStateGraph:
    """Build and compile the parallel LangGraph Hybrid GraphRAG workflow."""
    workflow = StateGraph(GraphRAGState)

    workflow.add_node("analyze_and_route", analyze_and_route)
    workflow.add_node("vector_search", vector_search_node)
    workflow.add_node("link_entities", link_entities_node)
    workflow.add_node("graph_search", graph_search_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("synthesize_answer", synthesize_answer_node)

    workflow.add_edge(START, "analyze_and_route")
    workflow.add_edge("analyze_and_route", "vector_search")
    workflow.add_edge("analyze_and_route", "link_entities")
    workflow.add_edge("link_entities", "graph_search")
    workflow.add_edge(["vector_search", "graph_search"], "rerank")
    workflow.add_edge("rerank", "synthesize_answer")
    workflow.add_edge("synthesize_answer", END)

    return workflow.compile()


class HybridGraphRAG:
    """End-to-end Hybrid GraphRAG orchestrator wrapping the compiled LangGraph workflow."""

    def __init__(self, workflow: CompiledStateGraph | None = None) -> None:
        # Pre-initialize shared Qdrant client before parallel branch execution.
        get_shared_qdrant_client()
        self.workflow = workflow or build_graph_rag_workflow()

    def close(self) -> None:
        """Close the shared Qdrant client to release local storage locks."""
        get_shared_qdrant_client().close()

    def __enter__(self) -> "HybridGraphRAG":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def query(self, question: str, top_k: int = 6) -> RAGResponse:
        """Execute the Hybrid GraphRAG workflow and return a timed RAGResponse."""
        initial_state: GraphRAGState = {
            "query": question,
            "route_decision": None,
            "linked_node_ids": [],
            "vector_contexts": [],
            "graph_contexts": [],
            "subgraph_triples": [],
            "reranked_contexts": [],
            "final_response": None,
        }

        t_start = time.perf_counter()
        final_state = self.workflow.invoke(initial_state)
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        response: RAGResponse | None = final_state.get("final_response")
        if response is None:
            raise RuntimeError("Workflow completed without producing final_response.")

        retrieval_latency_ms = max(0.0, total_latency_ms - response.generation_latency_ms)
        bounded_contexts = response.contexts[:top_k] if top_k > 0 else []

        return response.model_copy(
            update={
                "contexts": bounded_contexts,
                "retrieval_latency_ms": retrieval_latency_ms,
                "total_latency_ms": total_latency_ms,
            }
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Hybrid GraphRAG LangGraph pipeline on a technical question."
    )
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Technical question to answer using Hybrid GraphRAG.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Maximum number of reranked contexts to include in the response.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    with HybridGraphRAG() as rag:
        result = rag.query(args.question, top_k=args.top_k)
        print(f"Route: {result.route_used}")
        print(
            f"Latency: total={result.total_latency_ms:.1f}ms "
            f"(retrieval={result.retrieval_latency_ms:.1f}ms, "
            f"generation={result.generation_latency_ms:.1f}ms)"
        )
        print(f"Contexts ({len(result.contexts)}):")
        for ctx in result.contexts:
            print(
                f"  - [{ctx.source_branch}] {ctx.doc_id} (p.{ctx.page_numbers}) "
                f"score={ctx.score:.4f}"
            )
        print(f"Subgraph Triples: {len(result.subgraph_triples)}")
        print("\nAnswer:\n" + result.answer)
