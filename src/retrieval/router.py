import json
import logging
import re
from typing import Any, Literal, TypedDict

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import settings
from src.retrieval.schemas import RAGResponse, RetrievedContext

logger = logging.getLogger(__name__)

_ENTITY_ALIAS_MAP: dict[str, str] = {
    "ESP32S3": "ESP32_S3",
    "ESP32S2": "ESP32_S2",
    "ESP32C3": "ESP32_C3",
    "ESP32C6": "ESP32_C6",
    "ESP32H2": "ESP32_H2",
    "IIC": "I2C",
    "SPI2": "SPI_2",
    "SPI3": "SPI_3",
}

_RELATIONAL_CUE_RE = re.compile(
    r"\b("
    r"which|compatible|both|compare|comparison|connect|connected|connection|"
    r"support|supports|supported|with|between|interface|interfacing|"
    r"versus|vs\.?|difference|differences|together|communicate|communicating|"
    r"wiring|pinout"
    r")\b",
    re.IGNORECASE,
)

_UNIT_SUFFIX_RE = re.compile(
    r"^(\d+(?:_\d+)?)(V|MV|UV|A|MA|UA|MHZ|KHZ|GHZ|HZ|KBPS|MBPS|GBPS|MW|W)$"
)

_TECHNICAL_ENTITY_RE = re.compile(
    r"\b(?:"
    r"(?i:ESP32[-_\s]?[SCH]\d+|ESP32|STM32[A-Z0-9]*|RP2040|NRF52[0-9]*|ATMEGA[0-9A-Z]*)|"
    r"I2C\d*|IIC|I2S|SPI(?:[-_\s]?\d+)?|UART(?:[-_\s]?\d+)?|USART(?:[-_\s]?\d+)?|"
    r"USB(?:[-_\s]?(?:C|OTG|HS|FS))?|CAN(?:[-_\s]?FD)?|PWM|ADC\d*|DAC\d*|JTAG|SWD|"
    r"BLE|(?i:WI[-_\s]?FI|WIFI|LORA(?:WAN)?)|RS[-_\s]?(?:485|232)|MODBUS|ETHERNET|"
    r"SDIO|PCIE|MIPI|QSPI|OSPI|DMA|RTC|"
    r"(?i:GPIO[-_\s]?\d+)|IO\d+|VCC|VDD(?:_[A-Z0-9]+)?|GND|VSS|SDA|SCL|"
    r"MOSI|MISO|SCLK|SCK|CS|SS|TXD?\d*|RXD?\d*|VIN|VBUS|3V3|5V|"
    r"(?i:\d+(?:\.\d+)?\s*(?:V|mV|uV|A|mA|uA|MHz|kHz|GHz|Hz|kbps|Mbps|Gbps|mW|W))|"
    r"[A-Z]{2,}[0-9]{2,}[A-Z0-9_-]*|"
    r"[A-Z]{2,}[-_][A-Z0-9]{2,}"
    r")\b"
)

_ROUTER_SYSTEM_PROMPT = (
    "You are a query analyzer and router for a hardware/technical Hybrid GraphRAG system.\n"
    "Classify the user query into one of two routes:\n"
    '- "factual_vector": single-entity spec lookup, definition, or isolated fact.\n'
    '- "multi_hop_graph": relational, compatibility, comparison, pin-mapping, or multi-entity query.\n\n'
    "Extract:\n"
    "- seed_entities: hardware components, protocols, pins, or electrical specs in UPPER_SNAKE_CASE "
    '(e.g., ["ESP32_S3", "I2C", "3_3_V"]).\n'
    "- sub_queries: 1 to 3 concise decomposed search queries.\n"
    "- reasoning: 1-sentence routing rationale.\n"
    "Return ONLY valid JSON matching the schema."
)


def _normalize_entity(raw_name: str) -> str:
    """Normalize a raw entity mention into canonical UPPER_SNAKE_CASE."""
    cleaned = raw_name.strip().upper()
    cleaned = re.sub(r"[^A-Z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return ""
    unit_match = _UNIT_SUFFIX_RE.match(cleaned)
    if unit_match:
        cleaned = f"{unit_match.group(1)}_{unit_match.group(2)}"
    return _ENTITY_ALIAS_MAP.get(cleaned, cleaned)


class QueryRoute(BaseModel):
    """Structured routing decision produced by the query analyzer."""

    model_config = ConfigDict(extra="forbid")

    route: Literal["factual_vector", "multi_hop_graph"] = Field(
        ...,
        description="Selected retrieval route.",
    )
    seed_entities: list[str] = Field(
        default_factory=list,
        description="Extracted hardware components, protocols, pins, or specs in UPPER_SNAKE_CASE.",
    )
    sub_queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1 to 3 decomposed search queries.",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        description="One-sentence routing rationale.",
    )

    @field_validator("seed_entities", mode="after")
    @classmethod
    def normalize_seed_entities(cls, values: list[str]) -> list[str]:
        """Normalize and deduplicate seed entities while preserving order."""
        seen: set[str] = set()
        normalized: list[str] = []
        for item in values:
            norm = _normalize_entity(item)
            if norm and norm not in seen:
                seen.add(norm)
                normalized.append(norm)
        return normalized

    @field_validator("sub_queries", mode="after")
    @classmethod
    def clean_sub_queries(cls, values: list[str]) -> list[str]:
        """Trim, deduplicate, and bound sub-queries to 1-3 entries."""
        seen: set[str] = set()
        cleaned: list[str] = []
        for q in values:
            text = q.strip()
            if text and text not in seen:
                seen.add(text)
                cleaned.append(text)
        if not cleaned:
            raise ValueError("sub_queries must contain at least one non-empty query.")
        return cleaned[:3]


class GraphRAGState(TypedDict):
    """Shared LangGraph workflow state for Hybrid GraphRAG retrieval and generation."""

    query: str
    route_decision: QueryRoute | None
    linked_node_ids: list[str]
    vector_contexts: list[RetrievedContext]
    graph_contexts: list[RetrievedContext]
    subgraph_triples: list[dict[str, str]]
    reranked_contexts: list[RetrievedContext]
    final_response: RAGResponse | None


def _extract_regex_entities(query: str) -> list[str]:
    """Extract and normalize technical entities from query text via precompiled regex."""
    seen: set[str] = set()
    entities: list[str] = []
    for match in _TECHNICAL_ENTITY_RE.finditer(query):
        norm = _normalize_entity(match.group(0))
        if norm and norm not in seen:
            seen.add(norm)
            entities.append(norm)
    return entities


def _build_heuristic_sub_queries(query: str, seed_entities: list[str]) -> list[str]:
    """Build 1-3 deterministic sub-queries from the original query and seed entities."""
    sub_queries: list[str] = [query.strip()]
    if len(seed_entities) >= 2:
        for entity in seed_entities[:2]:
            readable = entity.replace("_", " ")
            candidate = f"{readable} specifications and interfaces"
            if candidate not in sub_queries:
                sub_queries.append(candidate)
    return sub_queries[:3]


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


def _strip_code_fences(raw_text: str) -> str:
    """Remove optional markdown JSON code fences from LLM output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _llm_route_query(query: str, regex_entities: list[str]) -> QueryRoute:
    """Fall back to structured LLM QueryRoute parsing via configured Ollama/Gemini client."""
    try:
        client, model_name = _build_sync_llm_client()
        completion = client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
        )
        raw_content = completion.choices[0].message.content or "{}"
        parsed = json.loads(_strip_code_fences(raw_content))
        if not parsed.get("sub_queries"):
            parsed["sub_queries"] = [query]
        return QueryRoute.model_validate(parsed)
    except Exception as exc:
        logger.warning("LLM query routing failed (%s); falling back to factual_vector.", exc)
        return QueryRoute(
            route="factual_vector",
            seed_entities=regex_entities,
            sub_queries=[query.strip()],
            reasoning="Fallback to factual_vector after LLM routing failure.",
        )


def analyze_and_route(state: GraphRAGState) -> dict[str, Any]:
    """Analyze the user query using <5ms fast-path heuristics, falling back to LLM routing."""
    query = state["query"].strip()
    seed_entities = _extract_regex_entities(query)
    cue_match = _RELATIONAL_CUE_RE.search(query)

    if cue_match is not None or len(seed_entities) >= 2:
        if cue_match is not None and len(seed_entities) >= 2:
            reasoning = (
                f"Detected relational cue '{cue_match.group(0).lower()}' and "
                f"{len(seed_entities)} technical entities via fast-path heuristics."
            )
        elif cue_match is not None:
            reasoning = (
                f"Detected relational/comparative cue '{cue_match.group(0).lower()}' "
                "via fast-path heuristics."
            )
        else:
            reasoning = (
                f"Detected {len(seed_entities)} technical entities "
                "requiring multi-hop graph traversal."
            )

        route_decision = QueryRoute(
            route="multi_hop_graph",
            seed_entities=seed_entities,
            sub_queries=_build_heuristic_sub_queries(query, seed_entities),
            reasoning=reasoning,
        )
        return {"route_decision": route_decision}

    route_decision = _llm_route_query(query, seed_entities)
    return {"route_decision": route_decision}
