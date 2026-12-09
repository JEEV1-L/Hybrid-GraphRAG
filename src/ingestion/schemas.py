import hashlib

from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    """A single parsed and contextualized chunk extracted from a source document."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(
        ...,
        min_length=1,
        description="Deterministic SHA-256 hex prefix derived from doc_id, page_num, and chunk_index.",
    )
    doc_id: str = Field(
        ...,
        min_length=1,
        description="Sanitized stem of the source filename.",
    )
    source_file: str = Field(
        ...,
        min_length=1,
        description="Original source filename or relative path.",
    )
    page_numbers: list[int] = Field(
        ...,
        min_length=1,
        description="1-indexed page numbers spanned by this chunk.",
    )
    section_header: str = Field(
        default="",
        description="Nearest enclosing section heading for the chunk.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Clean Markdown text content of the chunk.",
    )
    contextualized_text: str = Field(
        ...,
        min_length=1,
        description="Chunk text prepended with '[Doc: {doc_id} | Section: {section_header}]'.",
    )
    has_table: bool = Field(
        default=False,
        description="Whether this chunk contains a parsed Markdown table.",
    )

    @staticmethod
    def build_chunk_id(
        doc_id: str,
        page_num: int,
        chunk_index: int,
        prefix_length: int = 16,
    ) -> str:
        """Return a deterministic SHA-256 hex prefix for a document chunk."""
        payload = f"{doc_id}:{page_num}:{chunk_index}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:prefix_length]

    @staticmethod
    def build_contextualized_text(
        doc_id: str,
        section_header: str,
        text: str,
    ) -> str:
        """Prepend document and section context metadata to chunk text."""
        header = section_header.strip() or "Root"
        return f"[Doc: {doc_id} | Section: {header}]\n{text}"


class ParsedDocument(BaseModel):
    """Complete parsed representation of a source document and its chunks."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(
        ...,
        min_length=1,
        description="Sanitized stem of the source filename.",
    )
    source_file: str = Field(
        ...,
        min_length=1,
        description="Original source filename or relative path.",
    )
    total_pages: int = Field(
        ...,
        ge=1,
        description="Total number of pages in the source document.",
    )
    chunks: list[DocumentChunk] = Field(
        default_factory=list,
        description="Ordered list of extracted document chunks.",
    )
