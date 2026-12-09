import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_upper_snake(value: str) -> str:
    """Normalize a string into non-empty UPPER_SNAKE_CASE."""
    normalized = re.sub(r"[^A-Z0-9]+", "_", value.strip().upper()).strip("_")
    if not normalized:
        raise ValueError("Identifier must contain at least one alphanumeric character.")
    return normalized


class EntityType(str, Enum):
    """Allowed entity categories for hardware/technical knowledge graphs."""

    COMPONENT = "Component"
    PERIPHERAL = "Peripheral"
    PROTOCOL = "Protocol"
    PIN = "Pin"
    ELECTRICAL_SPEC = "ElectricalSpec"
    REGISTER = "Register"
    STANDARD = "Standard"
    FEATURE = "Feature"


class GraphEntity(BaseModel):
    """Canonical entity node extracted from technical documentation."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(
        ...,
        min_length=1,
        description="Normalized UPPER_SNAKE_CASE canonical ID (e.g., ESP32_S3, SPI_2, GPIO_48).",
    )
    name: str = Field(
        ...,
        min_length=1,
        description="Human-readable display name of the entity.",
    )
    entity_type: EntityType = Field(
        ...,
        description="Semantic category of the entity.",
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Concise 1-sentence technical summary of the entity.",
    )

    @field_validator("entity_id")
    @classmethod
    def validate_entity_id(cls, value: str) -> str:
        return _normalize_upper_snake(value)


class GraphTriple(BaseModel):
    """Directed knowledge graph edge grounded in a specific source chunk."""

    model_config = ConfigDict(extra="forbid")

    subject_id: str = Field(
        ...,
        min_length=1,
        description="Canonical entity_id of the triple subject.",
    )
    predicate: str = Field(
        ...,
        min_length=1,
        description="Normalized UPPER_SNAKE_CASE relation verb (e.g., SUPPORTS_PROTOCOL).",
    )
    object_id: str = Field(
        ...,
        min_length=1,
        description="Canonical entity_id of the triple object.",
    )
    evidence: str = Field(
        ...,
        min_length=1,
        description="Exact short quote or specification value from the source chunk.",
    )
    chunk_id: str = Field(
        ...,
        min_length=1,
        description="Deterministic chunk_id from which this triple was extracted.",
    )
    doc_id: str = Field(
        ...,
        min_length=1,
        description="Source document identifier.",
    )

    @field_validator("subject_id", "predicate", "object_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        return _normalize_upper_snake(value)


class ChunkExtractionResult(BaseModel):
    """Entities and triples extracted from a single document chunk."""

    model_config = ConfigDict(extra="forbid")

    entities: list[GraphEntity] = Field(
        default_factory=list,
        description="Entities extracted from the chunk.",
    )
    triples: list[GraphTriple] = Field(
        default_factory=list,
        description="Relation triples extracted from the chunk.",
    )


class DocumentGraph(BaseModel):
    """Aggregated knowledge graph for a complete parsed document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(
        ...,
        min_length=1,
        description="Source document identifier.",
    )
    entities: list[GraphEntity] = Field(
        default_factory=list,
        description="Deduplicated entities across the document.",
    )
    triples: list[GraphTriple] = Field(
        default_factory=list,
        description="All grounded relation triples extracted from the document.",
    )
