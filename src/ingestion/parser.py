import argparse
import logging
import re
from functools import lru_cache
from pathlib import Path

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

from src.config import settings
from src.ingestion.schemas import DocumentChunk, ParsedDocument

logger = logging.getLogger(__name__)


def sanitize_doc_id(stem: str) -> str:
    """Sanitize a filename stem into a deterministic, filesystem-safe doc_id."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    return sanitized or "document"


@lru_cache(maxsize=2)
def get_converter(enable_ocr: bool = False) -> DocumentConverter:
    """Instantiate and cache a Docling DocumentConverter for PDFs."""
    pipeline_options = PdfPipelineOptions(
        do_ocr=enable_ocr,
        do_table_structure=True,
    )
    pipeline_options.table_structure_options.mode = TableFormerMode.FAST
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def _extract_page_numbers(chunk: object) -> list[int]:
    """Extract sorted 1-indexed page numbers from a Docling chunk's provenance."""
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    pages: set[int] = set()
    for item in doc_items:
        prov_list = getattr(item, "prov", None) or []
        if prov_list:
            page_no = getattr(prov_list[0], "page_no", None)
            if isinstance(page_no, int) and page_no >= 1:
                pages.add(page_no)
            for prov in prov_list[1:]:
                extra_page = getattr(prov, "page_no", None)
                if isinstance(extra_page, int) and extra_page >= 1:
                    pages.add(extra_page)
    return sorted(pages) if pages else [1]


def _extract_section_header(chunk: object) -> str:
    """Extract and join hierarchical section headings from chunk metadata."""
    meta = getattr(chunk, "meta", None)
    headings = getattr(meta, "headings", None) or []
    cleaned = [h.strip() for h in headings if isinstance(h, str) and h.strip()]
    return " > ".join(cleaned)


def _chunk_has_table(chunk: object, text: str) -> bool:
    """Determine whether a chunk contains a parsed table."""
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    for item in doc_items:
        label = str(getattr(item, "label", "")).lower()
        if "table" in label:
            return True
    return "|" in text and "---" in text


def parse_pdf(
    pdf_path: Path,
    converter: DocumentConverter,
    chunker: HybridChunker,
) -> ParsedDocument:
    """Convert a single PDF file into a validated ParsedDocument."""
    result = converter.convert(pdf_path)
    doc = result.document

    doc_id = sanitize_doc_id(pdf_path.stem)
    source_file = pdf_path.name

    chunks: list[DocumentChunk] = []
    max_page_seen = 1

    for idx, raw_chunk in enumerate(chunker.chunk(dl_doc=doc)):
        text = (getattr(raw_chunk, "text", "") or "").strip()
        if not text:
            continue

        page_numbers = _extract_page_numbers(raw_chunk)
        max_page_seen = max(max_page_seen, max(page_numbers))
        section_header = _extract_section_header(raw_chunk)

        chunk_id = DocumentChunk.build_chunk_id(
            doc_id=doc_id,
            page_num=page_numbers[0],
            chunk_index=idx,
        )
        contextualized_text = DocumentChunk.build_contextualized_text(
            doc_id=doc_id,
            section_header=section_header,
            text=text,
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_file=source_file,
                page_numbers=page_numbers,
                section_header=section_header,
                text=text,
                contextualized_text=contextualized_text,
                has_table=_chunk_has_table(raw_chunk, text),
            )
        )

    num_pages_attr = getattr(doc, "num_pages", None)
    if callable(num_pages_attr):
        total_pages = max(1, int(num_pages_attr()))
    else:
        pages_attr = getattr(doc, "pages", None)
        total_pages = max(1, len(pages_attr)) if pages_attr else max_page_seen

    return ParsedDocument(
        doc_id=doc_id,
        source_file=source_file,
        total_pages=total_pages,
        chunks=chunks,
    )


def parse_directory(
    input_dir: Path,
    output_dir: Path,
    force: bool = False,
    enable_ocr: bool = False,
) -> list[Path]:
    """Parse all PDFs in input_dir and write ParsedDocument JSON artifacts to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        logger.info("No PDF files found in %s", input_dir)
        return []

    converter = get_converter(enable_ocr=enable_ocr)
    chunker = HybridChunker(max_tokens=512)
    written_paths: list[Path] = []

    for pdf_path in pdf_files:
        doc_id = sanitize_doc_id(pdf_path.stem)
        output_path = output_dir / f"{doc_id}.json"

        if output_path.exists() and not force:
            logger.info("Skipping %s (already exists at %s)", pdf_path.name, output_path)
            continue

        try:
            logger.info("Parsing %s...", pdf_path.name)
            parsed_doc = parse_pdf(pdf_path, converter=converter, chunker=chunker)
            output_path.write_text(
                parsed_doc.model_dump_json(indent=2),
                encoding="utf-8",
            )
            written_paths.append(output_path)
            logger.info(
                "Wrote %s (%d chunks, %d pages)",
                output_path.name,
                len(parsed_doc.chunks),
                parsed_doc.total_pages,
            )
        except Exception:
            logger.exception("Failed to parse PDF %s; skipping.", pdf_path)

    return written_paths


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse technical PDFs into ParsedDocument JSON artifacts."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.raw_pdf_dir,
        help="Directory containing input PDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.processed_dir,
        help="Directory to write parsed JSON artifacts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-parse and overwrite existing JSON artifacts.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR for scanned PDFs (disabled by default).",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    parse_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        force=args.force,
        enable_ocr=args.ocr,
    )
