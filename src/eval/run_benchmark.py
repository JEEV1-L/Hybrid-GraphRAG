"""Head-to-head Ragas benchmark: NaiveVectorRAG vs HybridGraphRAG."""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from openai import OpenAI
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness, LLMContextRecall

from src.config import settings
from src.retrieval.baseline_rag import NaiveVectorRAG, _build_sync_llm_client
from src.retrieval.graph_rag import HybridGraphRAG
from src.retrieval.vector_retriever import (
    get_shared_dense_embedder,
    get_shared_qdrant_client,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path("data/eval/benchmark_qa.json")
DEFAULT_OUTPUT_PATH = Path("data/eval/benchmark_results.json")


def _build_fast_naive_client(provider: str) -> tuple[OpenAI, str]:
    """Build an OpenAI client for NaiveVectorRAG that disables Ollama thinking tokens."""
    client, model_name = _build_sync_llm_client(provider=provider)
    if provider == "ollama":
        orig_create = client.chat.completions.create

        def _create_no_think(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("extra_body", {"reasoning_effort": "none"})
            return orig_create(*args, **kwargs)

        client.chat.completions.create = _create_no_think  # type: ignore[method-assign]
    return client, model_name


class _FastEmbedAdapter(Embeddings):
    """LangChain Embeddings adapter around shared FastEmbed TextEmbedding with string model name."""

    def __init__(self, model_name: str) -> None:
        self._embedder = get_shared_dense_embedder()
        self.model = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents into dense float vectors."""
        return [vec.tolist() for vec in self._embedder.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a dense float vector."""
        return next(iter(self._embedder.embed([text]))).tolist()


def build_ragas_judge(
    provider: str | None = None,
) -> tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper, str, str]:
    """Build a fresh Ragas-wrapped LLM judge and FastEmbed embeddings from .env settings."""
    resolved = (provider or settings.llm_provider).strip().lower()
    if resolved == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when provider='gemini'.")
        model_name = settings.gemini_model
        chat_llm = ChatOpenAI(
            model=model_name,
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
            temperature=0.0,
        )
    elif resolved == "ollama":
        model_name = settings.ollama_model
        chat_llm = ChatOpenAI(
            model=model_name,
            api_key="ollama",
            base_url=settings.ollama_base_url,
            temperature=0.0,
            extra_body={"reasoning_effort": "none"},
        )
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={resolved!r}. Expected 'ollama' or 'gemini'."
        )

    judge_llm = LangchainLLMWrapper(chat_llm)
    judge_embeddings = LangchainEmbeddingsWrapper(
        _FastEmbedAdapter(model_name=settings.dense_model_name)
    )
    return judge_llm, judge_embeddings, resolved, model_name


def _collect_system_outputs(
    rag_system: NaiveVectorRAG | HybridGraphRAG,
    items: list[dict[str, Any]],
    system_label: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Run all benchmark questions through a RAG system and collect answers, contexts, and latencies."""
    outputs: list[dict[str, Any]] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        question = item["user_input"]
        logger.info("[%s] (%d/%d) Querying: %s", system_label, idx, total, question[:80])
        response = (
            rag_system.query(question, top_k=top_k)
            if top_k is not None
            else rag_system.query(question)
        )
        outputs.append(
            {
                "answer": response.answer,
                "retrieved_contexts": [ctx.text for ctx in response.contexts],
                "retrieval_latency_ms": round(float(response.retrieval_latency_ms), 2),
                "total_latency_ms": round(float(response.total_latency_ms), 2),
            }
        )
    return outputs


def _evaluate_with_ragas(
    items: list[dict[str, Any]],
    system_outputs: list[dict[str, Any]],
    judge_llm: LangchainLLMWrapper,
    judge_embeddings: LangchainEmbeddingsWrapper,
    max_workers: int,
    timeout: int = 360,
) -> list[dict[str, float | None]]:
    """Evaluate collected outputs using Ragas Faithfulness, LLMContextRecall, and AnswerRelevancy."""
    samples = [
        SingleTurnSample(
            user_input=item["user_input"],
            response=out["answer"],
            retrieved_contexts=out["retrieved_contexts"],
            reference=item["reference"],
            reference_contexts=item["reference_contexts"],
        )
        for item, out in zip(items, system_outputs, strict=True)
    ]
    eval_dataset = EvaluationDataset(samples=samples)
    metrics = [Faithfulness(), LLMContextRecall(), AnswerRelevancy()]

    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(max_workers=max_workers, timeout=timeout),
        raise_exceptions=False,
        show_progress=True,
    )

    normalized_scores: list[dict[str, float | None]] = []
    for row in result.scores:
        clean_row: dict[str, float | None] = {}
        for key, val in row.items():
            if val is None or (isinstance(val, float) and math.isnan(val)):
                clean_row[key] = None
            else:
                clean_row[key] = round(float(val), 4)
        normalized_scores.append(clean_row)
    return normalized_scores


def _mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    """Compute mean over non-None numeric values for a metric key."""
    vals = [
        float(r[key])
        for r in rows
        if r.get(key) is not None and not (isinstance(r[key], float) and math.isnan(r[key]))
    ]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _compute_delta_pct(baseline: float | None, candidate: float | None) -> float | None:
    """Compute relative percentage change from baseline to candidate."""
    if baseline is None or candidate is None or baseline == 0:
        return None
    return round(((candidate - baseline) / abs(baseline)) * 100.0, 2)


def _format_val(val: float | None, decimals: int = 4) -> str:
    """Format an optional float for Markdown display."""
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _format_delta(delta: float | None) -> str:
    """Format a percentage delta with explicit sign."""
    if delta is None:
        return "N/A"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.2f}%"


def format_markdown_table(summary: dict[str, Any]) -> str:
    """Render a README-ready Markdown comparison table from summary metrics."""
    naive = summary["naive_vector_rag"]
    hybrid = summary["hybrid_graph_rag"]
    deltas = summary["delta_pct"]

    rows = [
        ("Faithfulness", "faithfulness", 4),
        ("Context Recall", "context_recall", 4),
        ("Answer Relevancy", "answer_relevancy", 4),
        ("Avg Retrieval Latency (ms)", "avg_retrieval_latency_ms", 2),
        ("Avg Total Latency (ms)", "avg_total_latency_ms", 2),
    ]

    lines = [
        "| Metric | Naive Vector RAG | Hybrid GraphRAG | Delta (%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for label, key, decimals in rows:
        lines.append(
            f"| {label} | {_format_val(naive.get(key), decimals)} "
            f"| {_format_val(hybrid.get(key), decimals)} "
            f"| {_format_delta(deltas.get(key))} |"
        )
    return "\n".join(lines)


def run_benchmark(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    provider: str | None = None,
    top_k: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run head-to-head NaiveVectorRAG vs HybridGraphRAG evaluation and save results."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8") as f:
        items: list[dict[str, Any]] = json.load(f)

    if limit is not None and limit > 0:
        items = items[:limit]
    if not items:
        raise ValueError(f"Benchmark dataset is empty: {dataset_path}")

    naive_judge_llm, naive_judge_embeddings, resolved_provider, judge_model = build_ragas_judge(
        provider=provider
    )
    max_workers = 1 if resolved_provider == "ollama" else 4
    timeout = 360 if resolved_provider == "ollama" else 180

    shared_client = get_shared_qdrant_client()
    shared_embedder = get_shared_dense_embedder()
    naive_llm_client, naive_model_name = _build_fast_naive_client(resolved_provider)

    naive_rag = NaiveVectorRAG(
        qdrant_client=shared_client,
        embedder=shared_embedder,
        llm_client=naive_llm_client,
        model_name=naive_model_name,
        provider=resolved_provider,
    )
    hybrid_rag = HybridGraphRAG()

    try:
        naive_outputs = _collect_system_outputs(
            naive_rag, items, system_label="NaiveVectorRAG", top_k=top_k
        )
        hybrid_outputs = _collect_system_outputs(
            hybrid_rag, items, system_label="HybridGraphRAG", top_k=top_k
        )
    finally:
        hybrid_rag.close()

    logger.info("Evaluating NaiveVectorRAG outputs with Ragas...")
    naive_scores = _evaluate_with_ragas(
        items,
        naive_outputs,
        naive_judge_llm,
        naive_judge_embeddings,
        max_workers=max_workers,
        timeout=timeout,
    )
    # Build a fresh judge LLM for the second evaluate() call to avoid closed event-loop errors.
    hybrid_judge_llm, hybrid_judge_embeddings, _, _ = build_ragas_judge(provider=provider)
    logger.info("Evaluating HybridGraphRAG outputs with Ragas...")
    hybrid_scores = _evaluate_with_ragas(
        items,
        hybrid_outputs,
        hybrid_judge_llm,
        hybrid_judge_embeddings,
        max_workers=max_workers,
        timeout=timeout,
    )

    naive_summary = {
        "faithfulness": _mean_metric(naive_scores, "faithfulness"),
        "context_recall": _mean_metric(naive_scores, "context_recall"),
        "answer_relevancy": _mean_metric(naive_scores, "answer_relevancy"),
        "avg_retrieval_latency_ms": _mean_metric(naive_outputs, "retrieval_latency_ms"),
        "avg_total_latency_ms": _mean_metric(naive_outputs, "total_latency_ms"),
    }
    hybrid_summary = {
        "faithfulness": _mean_metric(hybrid_scores, "faithfulness"),
        "context_recall": _mean_metric(hybrid_scores, "context_recall"),
        "answer_relevancy": _mean_metric(hybrid_scores, "answer_relevancy"),
        "avg_retrieval_latency_ms": _mean_metric(hybrid_outputs, "retrieval_latency_ms"),
        "avg_total_latency_ms": _mean_metric(hybrid_outputs, "total_latency_ms"),
    }
    delta_pct = {
        key: _compute_delta_pct(naive_summary[key], hybrid_summary[key])
        for key in naive_summary
    }

    per_question: list[dict[str, Any]] = []
    for idx, (item, n_out, n_score, h_out, h_score) in enumerate(
        zip(items, naive_outputs, naive_scores, hybrid_outputs, hybrid_scores, strict=True),
        start=1,
    ):
        per_question.append(
            {
                "index": idx,
                "category": item["category"],
                "user_input": item["user_input"],
                "reference": item["reference"],
                "reference_contexts": item["reference_contexts"],
                "naive_vector_rag": {**n_out, "scores": n_score},
                "hybrid_graph_rag": {**h_out, "scores": h_score},
            }
        )

    results = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_path": str(dataset_path),
            "num_questions": len(items),
            "provider": resolved_provider,
            "judge_model": judge_model,
        },
        "summary": {
            "naive_vector_rag": naive_summary,
            "hybrid_graph_rag": hybrid_summary,
            "delta_pct": delta_pct,
        },
        "per_question": per_question,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark NaiveVectorRAG vs HybridGraphRAG with Ragas."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to benchmark QA JSON (default: data/eval/benchmark_qa.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for benchmark results JSON (default: data/eval/benchmark_results.json)",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini"],
        default=None,
        help="Override LLM_PROVIDER from .env (ollama or gemini).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-k override for both RAG systems.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of questions (useful for smoke tests).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running the head-to-head Ragas benchmark."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    results = run_benchmark(
        dataset_path=args.dataset,
        output_path=args.output,
        provider=args.provider,
        top_k=args.top_k,
        limit=args.limit,
    )
    print("\n" + format_markdown_table(results["summary"]) + "\n")
    print(f"Saved detailed benchmark results to {args.output}")


if __name__ == "__main__":
    main()
