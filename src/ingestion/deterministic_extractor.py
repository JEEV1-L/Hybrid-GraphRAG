from __future__ import annotations

import re
from collections.abc import Callable

from src.ingestion.graph_schemas import (
    ChunkExtractionResult,
    DocumentGraph,
    EntityType,
    GraphEntity,
    GraphTriple,
)
from src.ingestion.schemas import DocumentChunk, ParsedDocument

_DOC_SUFFIX_RE = re.compile(
    r"(?:_datasheet|_manual|_reference|_spec|_trm)+$",
    re.IGNORECASE,
)
_SEPARATOR_ROW_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")

_PIN_RE = re.compile(r"(?:GPIO|VDD|GND|PIN)", re.IGNORECASE)
_REG_RE = re.compile(r"(?:REG|ADDR|0x)", re.IGNORECASE)
_PERIPHERAL_TYPE_RE = re.compile(r"(?:SPI|I2C|UART|USB|ADC|DMA)", re.IGNORECASE)

_HEADER_FUNCTION_RE = re.compile(r"(?:function|description)", re.IGNORECASE)
_HEADER_ELECTRICAL_RE = re.compile(
    r"(?:voltage|current|power|freq|clock|min|max|typ)",
    re.IGNORECASE,
)
_HEADER_PIN_RE = re.compile(r"(?:pin|gpio|pad)", re.IGNORECASE)

_TECH_ENTITY_RE = re.compile(
    r"\b(?:GPIO\d+|SPI\d*|I2C\d*|UART\d*|ADC\d*|DMA|PWM|CAN|USB|JTAG)\b",
    re.IGNORECASE,
)
_ELECTRICAL_SPEC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:V|mV|A|mA|uA|MHz|GHz|KB|MB)\b"
)

_EMPTY_CELL_VALUES = {"", "-", "--", "---", "n/a", "na", "none", "—"}


def _safe_normalize(raw: str, normalize_fn: Callable[[str], str]) -> str | None:
    """Normalize raw text into a canonical ID, returning None if empty/invalid."""
    cleaned = raw.strip()
    if cleaned.lower() in _EMPTY_CELL_VALUES or not re.search(r"[A-Za-z0-9]", cleaned):
        return None
    try:
        return normalize_fn(cleaned)
    except ValueError:
        return None


def _clip_evidence(text: str, max_len: int = 120) -> str:
    """Collapse whitespace and truncate evidence to at most max_len characters."""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _snippet_around(text: str, start: int, end: int, max_len: int = 120) -> str:
    """Extract a short <=120-char evidence snippet centered around a match."""
    half = (max_len - (end - start)) // 2
    left = max(0, start - max(half, 20))
    right = min(len(text), end + max(half, 20))
    return _clip_evidence(text[left:right], max_len=max_len)


def _infer_row_entity_type(raw_subject: str) -> EntityType:
    """Infer EntityType for column 0 of a Markdown table."""
    if _PIN_RE.search(raw_subject):
        return EntityType.PIN
    if _REG_RE.search(raw_subject):
        return EntityType.REGISTER
    if _PERIPHERAL_TYPE_RE.search(raw_subject):
        return EntityType.PERIPHERAL
    return EntityType.FEATURE


def _map_header_to_predicate(
    header: str,
    normalize_fn: Callable[[str], str],
) -> tuple[str, EntityType]:
    """Map a Markdown table column header to (predicate, object_entity_type)."""
    if _HEADER_FUNCTION_RE.search(header):
        return "HAS_FUNCTION", EntityType.FEATURE
    if _HEADER_ELECTRICAL_RE.search(header):
        return "HAS_ELECTRICAL_SPEC", EntityType.ELECTRICAL_SPEC
    if _HEADER_PIN_RE.search(header):
        return "USES_PIN", EntityType.PIN
    norm_header = _safe_normalize(header, normalize_fn) or "ATTRIBUTE"
    return f"HAS_{norm_header}", EntityType.FEATURE


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row into stripped cell strings."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _extract_tables(
    chunk: DocumentChunk,
    normalize_fn: Callable[[str], str],
    entities: dict[str, GraphEntity],
    triples: list[GraphTriple],
) -> None:
    """Parse contiguous Markdown table blocks in chunk.text."""
    lines = chunk.text.splitlines()
    table_blocks: list[list[str]] = []
    current_block: list[str] = []

    for line in lines:
        if line.lstrip().startswith("|"):
            current_block.append(line.strip())
        elif current_block:
            table_blocks.append(current_block)
            current_block = []
    if current_block:
        table_blocks.append(current_block)

    for block in table_blocks:
        non_sep_rows = [row for row in block if not _SEPARATOR_ROW_RE.match(row)]
        if len(non_sep_rows) < 2:
            continue

        headers = _split_table_row(non_sep_rows[0])
        if len(headers) < 2:
            continue

        for row_line in non_sep_rows[1:]:
            cells = _split_table_row(row_line)
            if not cells:
                continue

            raw_subject = cells[0]
            subject_id = _safe_normalize(raw_subject, normalize_fn)
            if subject_id is None:
                continue

            subject_type = _infer_row_entity_type(raw_subject)
            entities.setdefault(
                subject_id,
                GraphEntity(
                    entity_id=subject_id,
                    name=raw_subject,
                    entity_type=subject_type,
                    description=f"{subject_type.value} {raw_subject} from {chunk.doc_id} table.",
                ),
            )

            for col_idx in range(1, min(len(headers), len(cells))):
                raw_val = cells[col_idx]
                object_id = _safe_normalize(raw_val, normalize_fn)
                if object_id is None:
                    continue

                header_name = headers[col_idx]
                predicate, obj_type = _map_header_to_predicate(header_name, normalize_fn)

                entities.setdefault(
                    object_id,
                    GraphEntity(
                        entity_id=object_id,
                        name=raw_val,
                        entity_type=obj_type,
                        description=f"{header_name}: {raw_val}.",
                    ),
                )

                evidence = _clip_evidence(f"{raw_subject} | {header_name}: {raw_val}")
                triples.append(
                    GraphTriple(
                        subject_id=subject_id,
                        predicate=predicate,
                        object_id=object_id,
                        evidence=evidence,
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                    )
                )


def _extract_regex_facts(
    chunk: DocumentChunk,
    root_id: str,
    normalize_fn: Callable[[str], str],
    entities: dict[str, GraphEntity],
    triples: list[GraphTriple],
) -> None:
    """Extract peripheral/pin mentions and electrical specs via technical regexes."""
    text = chunk.text
    mentioned_positions: list[tuple[int, str]] = []

    for match in _TECH_ENTITY_RE.finditer(text):
        raw_name = match.group(0)
        entity_id = _safe_normalize(raw_name, normalize_fn)
        if entity_id is None:
            continue

        entity_type = (
            EntityType.PIN if raw_name.upper().startswith("GPIO") else EntityType.PERIPHERAL
        )
        entities.setdefault(
            entity_id,
            GraphEntity(
                entity_id=entity_id,
                name=raw_name,
                entity_type=entity_type,
                description=f"{entity_type.value} {raw_name} referenced in {chunk.doc_id}.",
            ),
        )
        mentioned_positions.append((match.start(), entity_id))

        if entity_id != root_id:
            triples.append(
                GraphTriple(
                    subject_id=root_id,
                    predicate="SUPPORTS_PERIPHERAL",
                    object_id=entity_id,
                    evidence=_snippet_around(text, match.start(), match.end()),
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                )
            )

    for match in _ELECTRICAL_SPEC_RE.finditer(text):
        raw_spec = match.group(0)
        spec_id = _safe_normalize(raw_spec, normalize_fn)
        if spec_id is None:
            continue

        entities.setdefault(
            spec_id,
            GraphEntity(
                entity_id=spec_id,
                name=raw_spec,
                entity_type=EntityType.ELECTRICAL_SPEC,
                description=f"Electrical specification {raw_spec}.",
            ),
        )

        subject_id = root_id
        if mentioned_positions:
            nearest_pos, nearest_id = min(
                mentioned_positions,
                key=lambda item: abs(item[0] - match.start()),
            )
            if abs(nearest_pos - match.start()) <= 160:
                subject_id = nearest_id

        triples.append(
            GraphTriple(
                subject_id=subject_id,
                predicate="HAS_ELECTRICAL_SPEC",
                object_id=spec_id,
                evidence=_snippet_around(text, match.start(), match.end()),
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
            )
        )


def extract_deterministic_chunk(
    chunk: DocumentChunk,
    normalize_fn: Callable[[str], str],
) -> ChunkExtractionResult:
    """Extract entities and triples from a DocumentChunk using Markdown tables and regexes."""
    root_raw = _DOC_SUFFIX_RE.sub("", chunk.doc_id).strip("_") or chunk.doc_id
    root_id = normalize_fn(root_raw)

    entities: dict[str, GraphEntity] = {
        root_id: GraphEntity(
            entity_id=root_id,
            name=root_raw,
            entity_type=EntityType.COMPONENT,
            description=f"Primary hardware component documented in {chunk.doc_id}.",
        )
    }
    triples: list[GraphTriple] = []

    _extract_tables(chunk, normalize_fn=normalize_fn, entities=entities, triples=triples)
    _extract_regex_facts(
        chunk,
        root_id=root_id,
        normalize_fn=normalize_fn,
        entities=entities,
        triples=triples,
    )

    seen_triples: set[tuple[str, str, str, str]] = set()
    deduped_triples: list[GraphTriple] = []
    for triple in triples:
        key = (triple.subject_id, triple.predicate, triple.object_id, triple.chunk_id)
        if key not in seen_triples:
            seen_triples.add(key)
            deduped_triples.append(triple)

    return ChunkExtractionResult(
        entities=list(entities.values()),
        triples=deduped_triples,
    )


def extract_deterministic_document(
    doc: ParsedDocument,
    normalize_fn: Callable[[str], str],
) -> DocumentGraph:
    """Aggregate and deduplicate deterministic entities and triples across all chunks."""
    entities_by_id: dict[str, GraphEntity] = {}
    seen_triples: set[tuple[str, str, str, str]] = set()
    deduped_triples: list[GraphTriple] = []

    for chunk in doc.chunks:
        result = extract_deterministic_chunk(chunk, normalize_fn=normalize_fn)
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
            key = (triple.subject_id, triple.predicate, triple.object_id, triple.chunk_id)
            if key not in seen_triples:
                seen_triples.add(key)
                deduped_triples.append(triple)

    return DocumentGraph(
        doc_id=doc.doc_id,
        entities=list(entities_by_id.values()),
        triples=deduped_triples,
    )
