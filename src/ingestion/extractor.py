import argparse
import asyncio
import logging
import re
from pathlib import Path

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings
from src.ingestion.deterministic_extractor import extract_deterministic_chunk
from src.ingestion.graph_schemas import (
    ChunkExtractionResult,
    DocumentGraph,
    GraphEntity,
    GraphTriple,
)
from src.ingestion.schemas import DocumentChunk, ParsedDocument

logger = logging.getLogger(__name__)

ENTITY_ALIAS_MAP: dict[str, str] = {
    "ESP32S3": "ESP32_S3",
    "ESP32S2": "ESP32_S2",
    "ESP32C3": "ESP32_C3",
    "ESP32C6": "ESP32_C6",
    "ESP32H2": "ESP32_H2",
    "IIC": "I2C",
    "SPI2": "SPI_2",
    "SPI3": "SPI_3",
}

_SYSTEM_PROMPT = (
    "You are a precision hardware and technical knowledge-graph extractor. "
    "Given a document chunk, extract canonical technical entities and grounded "
    "relation triples.\n"
    "- Entity types allowed: Component, Peripheral, Protocol, Pin, ElectricalSpec, "
    "Register, Standard, Feature.\n"
    "- entity_id must be UPPER_SNAKE_CASE (e.g., ESP32_S3, SPI_2, GPIO_48).\n"
    "- predicate must be an UPPER_SNAKE_CASE verb (e.g., SUPPORTS_PROTOCOL, "
    "HAS_MAX_VOLTAGE, USES_PIN).\n"
    "- evidence must be an exact short quote or specification value from the chunk.\n"
    "Return ONLY valid JSON matching the requested schema."
)


def normalize_entity_id(raw_name: str) -> str:
    """Normalize a raw entity name into a canonical UPPER_SNAKE_CASE identifier."""
    cleaned = raw_name.strip().upper()
    cleaned = re.sub(r"[-\s/]+", "_", cleaned)
    cleaned = re.sub(r"[^A-Z0-9_]", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError(f"Cannot normalize empty entity identifier from {raw_name!r}")
    return ENTITY_ALIAS_MAP.get(cleaned, cleaned)


def build_llm_client(provider: str | None = None) -> tuple[AsyncOpenAI, str]:
    """Construct an AsyncOpenAI client and model name from application settings."""
    resolved = (provider or settings.llm_provider).strip().lower()

    if resolved == "ollama":
        return (
            AsyncOpenAI(
                api_key="ollama",
                base_url=settings.ollama_base_url,
                max_retries=0,
            ),
            settings.ollama_model,
        )

    if resolved == "gemini":
        return (
            AsyncOpenAI(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
                max_retries=0,
            ),
            settings.gemini_model,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={resolved!r}. Expected 'ollama' or 'gemini'."
    )


def _get_concurrency_and_delay(provider: str) -> tuple[int, float]:
    """Resolve concurrency limit and inter-request delay for the active provider."""
    concurrency = (
        settings.extractor_concurrency
        if settings.extractor_concurrency is not None
        else 1
    )
    if settings.extractor_delay_sec is not None:
        delay_sec = float(settings.extractor_delay_sec)
    elif provider == "gemini":
        delay_sec = 4.5
    else:
        delay_sec = 0.0
    return max(1, concurrency), max(0.0, delay_sec)


@retry(
    retry=retry_if_exception_type(
        (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
    ),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def _call_llm(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
) -> ChunkExtractionResult:
    """Invoke the configured LLM with native Pydantic structured parsing."""
    response = await client.beta.chat.completions.parse(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        response_format=ChunkExtractionResult,
        temperature=0.0,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise ValueError("LLM returned empty or unparseable structured output.")
    return parsed


async def extract_chunk_graph(
    chunk: DocumentChunk,
    client: AsyncOpenAI,
    model: str,
    semaphore: asyncio.Semaphore,
    delay_sec: float = 0.0,
) -> ChunkExtractionResult:
    """Extract and validate entities and triples for a single DocumentChunk."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Chunk ID: {chunk.chunk_id}\n"
                f"Document ID: {chunk.doc_id}\n"
                f"Content:\n{chunk.contextualized_text}"
            ),
        },
    ]

    async with semaphore:
        last_error: Exception | None = None
        payload: ChunkExtractionResult | None = None
        for attempt in range(2):
            try:
                payload = await _call_llm(client, model, messages)
                break
            except (ValidationError, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    logger.warning(
                        "Validation error on chunk %s (retrying once): %s",
                        chunk.chunk_id,
                        exc,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your output failed schema validation: {exc}. "
                                "Return valid structured JSON matching the schema."
                            ),
                        }
                    )
                else:
                    raise ValueError(
                        f"Failed to validate extraction output for chunk {chunk.chunk_id}"
                    ) from last_error
            finally:
                if delay_sec > 0.0:
                    await asyncio.sleep(delay_sec)

    assert payload is not None

    entities: list[GraphEntity] = []
    for ent in payload.entities:
        norm_id = normalize_entity_id(ent.entity_id)
        entities.append(
            GraphEntity(
                entity_id=norm_id,
                name=ent.name.strip(),
                entity_type=ent.entity_type,
                description=ent.description.strip(),
            )
        )

    triples: list[GraphTriple] = []
    for tri in payload.triples:
        triples.append(
            GraphTriple(
                subject_id=normalize_entity_id(tri.subject_id),
                predicate=normalize_entity_id(tri.predicate),
                object_id=normalize_entity_id(tri.object_id),
                evidence=tri.evidence.strip(),
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
            )
        )

    return ChunkExtractionResult(entities=entities, triples=triples)


def _merge_document_graph(
    doc_id: str,
    chunk_results: list[ChunkExtractionResult],
) -> DocumentGraph:
    """Deduplicate entities by entity_id and triples by (subject, predicate, object, chunk_id)."""
    entities_by_id: dict[str, GraphEntity] = {}
    seen_triples: set[tuple[str, str, str, str]] = set()
    deduped_triples: list[GraphTriple] = []

    for result in chunk_results:
        for entity in result.entities:
            existing = entities_by_id.get(entity.entity_id)
            if existing is None:
                entities_by_id[entity.entity_id] = entity
            elif (
                entity.description
                and entity.description.lower() not in existing.description.lower()
            ):
                merged_desc = f"{existing.description.rstrip('.')} ; {entity.description}"
                entities_by_id[entity.entity_id] = existing.model_copy(
                    update={"description": merged_desc}
                )

        for triple in result.triples:
            key = (
                triple.subject_id,
                triple.predicate,
                triple.object_id,
                triple.chunk_id,
            )
            if key not in seen_triples:
                seen_triples.add(key)
                deduped_triples.append(triple)

    return DocumentGraph(
        doc_id=doc_id,
        entities=list(entities_by_id.values()),
        triples=deduped_triples,
    )


_SKIP_PROSE_RE = re.compile(
    r"\b(?:table of contents|revision history|document history|copyright|"
    r"all rights reserved|trademarks|legal notice|disclaimer)\b",
    re.IGNORECASE,
)
_TOC_DOT_LEADER_RE = re.compile(r"\.{4,}\s*\d+")


def _is_skippable_prose_chunk(chunk: DocumentChunk) -> bool:
    """Return True for short (<150 char) or boilerplate TOC/revision/copyright chunks."""
    text = chunk.text.strip()
    if len(text) < 150:
        return True
    header_and_head = f"{chunk.section_header}\n{text[:300]}"
    if _SKIP_PROSE_RE.search(header_and_head):
        return True
    if _TOC_DOT_LEADER_RE.search(text):
        return True
    return False


async def extract_document_graph(
    parsed_doc: ParsedDocument,
    client: AsyncOpenAI | None,
    model: str,
    semaphore: asyncio.Semaphore,
    limit_chunks: int | None = None,
    delay_sec: float = 0.0,
    mode: str = "hybrid",
) -> DocumentGraph:
    """Extract a deduplicated DocumentGraph from a ParsedDocument."""
    chunks = (
        parsed_doc.chunks[:limit_chunks]
        if limit_chunks is not None and limit_chunks > 0
        else parsed_doc.chunks
    )

    results: list[ChunkExtractionResult] = []
    if mode in {"deterministic", "hybrid"}:
        results.extend(
            extract_deterministic_chunk(chunk, normalize_entity_id) for chunk in chunks
        )

    if mode == "deterministic":
        return _merge_document_graph(parsed_doc.doc_id, results)

    if client is None:
        raise ValueError(f"LLM client is required for extraction mode={mode!r}.")

    if mode == "hybrid":
        llm_chunks = [
            chunk
            for chunk in chunks
            if not chunk.has_table and not _is_skippable_prose_chunk(chunk)
        ]
    elif mode == "llm":
        llm_chunks = chunks
    else:
        raise ValueError(
            f"Unsupported extraction mode={mode!r}. "
            "Expected 'deterministic', 'hybrid', or 'llm'."
        )

    if llm_chunks:
        tasks = [
            extract_chunk_graph(
                chunk,
                client=client,
                model=model,
                semaphore=semaphore,
                delay_sec=delay_sec,
            )
            for chunk in llm_chunks
        ]
        results.extend(await asyncio.gather(*tasks))

    return _merge_document_graph(parsed_doc.doc_id, results)


async def extract_directory(
    input_dir: Path,
    output_dir: Path,
    force: bool = False,
    limit_chunks: int | None = None,
    provider: str | None = None,
    mode: str = "hybrid",
) -> list[Path]:
    """Process ParsedDocument JSON files in input_dir and write {doc_id}_graph.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(p for p in input_dir.glob("*.json") if p.is_file())
    if not json_files:
        logger.info("No ParsedDocument JSON files found in %s", input_dir)
        return []

    resolved_provider = (provider or settings.llm_provider).strip().lower()
    client: AsyncOpenAI | None = None
    model = ""
    if mode != "deterministic":
        client, model = build_llm_client(provider=resolved_provider)
    concurrency, delay_sec = _get_concurrency_and_delay(resolved_provider)
    semaphore = asyncio.Semaphore(concurrency)
    written: list[Path] = []

    try:
        for json_path in json_files:
            try:
                parsed_doc = ParsedDocument.model_validate_json(
                    json_path.read_text(encoding="utf-8")
                )
            except Exception:
                logger.exception("Failed to load ParsedDocument %s; skipping.", json_path)
                continue

            out_path = output_dir / f"{parsed_doc.doc_id}_graph.json"
            if out_path.exists() and not force:
                logger.info("Skipping %s (already exists at %s)", parsed_doc.doc_id, out_path)
                continue

            try:
                logger.info(
                    "Extracting graph for %s (%d chunks, mode=%s)...",
                    parsed_doc.doc_id,
                    len(parsed_doc.chunks),
                    mode,
                )
                doc_graph = await extract_document_graph(
                    parsed_doc,
                    client=client,
                    model=model,
                    semaphore=semaphore,
                    limit_chunks=limit_chunks,
                    delay_sec=delay_sec,
                    mode=mode,
                )
                out_path.write_text(doc_graph.model_dump_json(indent=2), encoding="utf-8")
                written.append(out_path)
                logger.info(
                    "Wrote %s (%d entities, %d triples)",
                    out_path.name,
                    len(doc_graph.entities),
                    len(doc_graph.triples),
                )
            except Exception:
                logger.exception(
                    "Failed to extract graph for %s; skipping.", parsed_doc.doc_id
                )
    finally:
        if client is not None:
            await client.close()

    return written


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract knowledge graphs from ParsedDocument JSON artifacts."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.processed_dir,
        help="Directory containing ParsedDocument JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.graphs_dir,
        help="Directory to write {doc_id}_graph.json artifacts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract and overwrite existing graph JSON files.",
    )
    parser.add_argument(
        "--limit-chunks",
        type=int,
        default=None,
        help="Limit number of chunks processed per document for smoke testing.",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini"],
        default=None,
        help="Override LLM_PROVIDER from .env (ollama or gemini).",
    )
    parser.add_argument(
        "--mode",
        choices=["deterministic", "hybrid", "llm"],
        default="hybrid",
        help="Extraction mode: deterministic (no LLM), hybrid (default), or llm.",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    asyncio.run(
        extract_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            force=args.force,
            limit_chunks=args.limit_chunks,
            provider=args.provider,
            mode=args.mode,
        )
    )
