from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.config import settings
from src.ingestion.schemas import ParsedDocument


@dataclass
class _MockProv:
    page_no: int


@dataclass
class _MockDocItem:
    label: str = "text"
    prov: list[_MockProv] = field(default_factory=list)


@dataclass
class _MockMeta:
    doc_items: list[_MockDocItem] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)


@dataclass
class _MockChunk:
    text: str
    meta: _MockMeta


class _MockDoclingDocument:
    """Minimal synthetic DoclingDocument stub for fast unit testing."""

    def __init__(self, total_pages: int = 3) -> None:
        self._total_pages = total_pages

    def num_pages(self) -> int:
        return self._total_pages


def _load_parser_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import src.ingestion.parser, stubbing docling if not installed."""
    try:
        import src.ingestion.parser as parser_mod

        return parser_mod
    except ModuleNotFoundError:
        docling_mod = types.ModuleType("docling")
        chunking_mod = types.ModuleType("docling.chunking")
        datamodel_mod = types.ModuleType("docling.datamodel")
        base_models_mod = types.ModuleType("docling.datamodel.base_models")
        pipeline_opts_mod = types.ModuleType("docling.datamodel.pipeline_options")
        converter_mod = types.ModuleType("docling.document_converter")

        class _InputFormat:
            PDF = "pdf"

        class _Stub:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        chunking_mod.HybridChunker = _Stub  # type: ignore[attr-defined]
        base_models_mod.InputFormat = _InputFormat  # type: ignore[attr-defined]
        pipeline_opts_mod.PdfPipelineOptions = _Stub  # type: ignore[attr-defined]
        converter_mod.DocumentConverter = _Stub  # type: ignore[attr-defined]
        converter_mod.PdfFormatOption = _Stub  # type: ignore[attr-defined]

        for name, mod in {
            "docling": docling_mod,
            "docling.chunking": chunking_mod,
            "docling.datamodel": datamodel_mod,
            "docling.datamodel.base_models": base_models_mod,
            "docling.datamodel.pipeline_options": pipeline_opts_mod,
            "docling.document_converter": converter_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        import src.ingestion.parser as parser_mod

        return parser_mod


@pytest.fixture()
def synthetic_chunks() -> list[_MockChunk]:
    """Provide representative synthetic chunks including prose and a markdown table."""
    return [
        _MockChunk(
            text="The device operates from 1.8V to 5.5V across industrial temperatures.",
            meta=_MockMeta(
                doc_items=[_MockDocItem(label="text", prov=[_MockProv(page_no=1)])],
                headings=["Electrical Characteristics", "Operating Conditions"],
            ),
        ),
        _MockChunk(
            text="| Parameter | Min | Max | Unit |\n|---|---|---|---|\n| VCC | 1.8 | 5.5 | V |",
            meta=_MockMeta(
                doc_items=[_MockDocItem(label="table", prov=[_MockProv(page_no=2)])],
                headings=["Electrical Characteristics", "Absolute Maximum Ratings"],
            ),
        ),
    ]


@pytest.fixture()
def mocked_parser(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_chunks: list[_MockChunk],
) -> Any:
    """Return parser module patched with a synthetic DoclingDocument converter and chunker."""
    parser_mod = _load_parser_module(monkeypatch)
    mock_doc = _MockDoclingDocument(total_pages=3)

    mock_result = MagicMock()
    mock_result.document = mock_doc

    mock_converter = MagicMock()
    mock_converter.convert.return_value = mock_result

    mock_chunker = MagicMock()
    mock_chunker.chunk.return_value = synthetic_chunks

    monkeypatch.setattr(parser_mod, "get_converter", lambda enable_ocr=False: mock_converter)
    monkeypatch.setattr(parser_mod, "HybridChunker", lambda max_tokens=512: mock_chunker)
    return parser_mod


def _assert_parsed_document_invariants(parsed: ParsedDocument) -> None:
    """Validate core schema and metadata invariants on a ParsedDocument."""
    assert parsed.total_pages >= 1
    assert len(parsed.chunks) > 0
    for chunk in parsed.chunks:
        assert chunk.chunk_id
        assert chunk.doc_id in chunk.contextualized_text
        if chunk.section_header:
            assert chunk.section_header in chunk.contextualized_text
        assert len(chunk.page_numbers) > 0
        assert all(isinstance(p, int) and p > 0 for p in chunk.page_numbers)


def test_parse_directory_deterministic_and_valid_schema(
    tmp_path: Path,
    mocked_parser: Any,
) -> None:
    """Verify deterministic chunk IDs, contextualized text, page numbers, and JSON round-trip."""
    input_dir = tmp_path / "raw_pdfs"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    (input_dir / "sensor_datasheet.pdf").write_bytes(b"%PDF-1.4 synthetic")

    written_first = mocked_parser.parse_directory(input_dir, output_dir)
    assert len(written_first) == 1
    parsed_first = ParsedDocument.model_validate_json(
        written_first[0].read_text(encoding="utf-8")
    )
    _assert_parsed_document_invariants(parsed_first)
    assert any(c.has_table for c in parsed_first.chunks)

    # Second run without force should skip existing artifact
    assert mocked_parser.parse_directory(input_dir, output_dir, force=False) == []

    # Second run with force=True must produce identical chunk_ids
    written_second = mocked_parser.parse_directory(input_dir, output_dir, force=True)
    assert len(written_second) == 1
    parsed_second = ParsedDocument.model_validate_json(
        written_second[0].read_text(encoding="utf-8")
    )
    assert [c.chunk_id for c in parsed_first.chunks] == [
        c.chunk_id for c in parsed_second.chunks
    ]


def test_parse_directory_skips_corrupt_pdf(
    tmp_path: Path,
    mocked_parser: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ensure corrupt PDFs are logged and skipped without crashing the batch."""
    input_dir = tmp_path / "raw_pdfs"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    (input_dir / "corrupt.pdf").write_bytes(b"not-a-valid-pdf")

    failing_converter = MagicMock()
    failing_converter.convert.side_effect = RuntimeError("Corrupt PDF stream")
    mocked_parser.get_converter = lambda enable_ocr=False: failing_converter

    written = mocked_parser.parse_directory(input_dir, output_dir)
    assert written == []
    assert "Failed to parse PDF" in caplog.text


def print_corpus_stats(processed_dir: Path) -> dict[str, float | int]:
    """Print and return a summary table of parsed corpus statistics."""
    json_files = sorted(processed_dir.glob("*.json"))
    total_docs = 0
    total_chunks = 0
    total_chars = 0
    total_tokens_est = 0
    table_chunks = 0

    for json_file in json_files:
        doc = ParsedDocument.model_validate_json(json_file.read_text(encoding="utf-8"))
        total_docs += 1
        total_chunks += len(doc.chunks)
        for chunk in doc.chunks:
            total_chars += len(chunk.text)
            total_tokens_est += len(chunk.text.split())
            if chunk.has_table:
                table_chunks += 1

    avg_chars = (total_chars / total_chunks) if total_chunks else 0.0
    avg_tokens = (total_tokens_est / total_chunks) if total_chunks else 0.0

    rows = [
        ("Total Documents", f"{total_docs}"),
        ("Total Chunks", f"{total_chunks}"),
        ("Avg Chunk Length (chars)", f"{avg_chars:.1f}"),
        ("Avg Chunk Length (words/tokens)", f"{avg_tokens:.1f}"),
        ("Chunks With Markdown Tables", f"{table_chunks}"),
    ]
    col_width = max(len(label) for label, _ in rows) + 2
    border = f"+-{'-' * col_width}-+------------+"
    print(border)
    print(f"| {'Metric':<{col_width}} | {'Value':>10} |")
    print(border)
    for label, value in rows:
        print(f"| {label:<{col_width}} | {value:>10} |")
    print(border)

    return {
        "total_docs": total_docs,
        "total_chunks": total_chunks,
        "avg_chars": avg_chars,
        "avg_tokens": avg_tokens,
        "table_chunks": table_chunks,
    }


def test_print_corpus_stats(
    tmp_path: Path,
    mocked_parser: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify print_corpus_stats outputs accurate summary metrics."""
    input_dir = tmp_path / "raw_pdfs"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    (input_dir / "sample.pdf").write_bytes(b"%PDF-1.4 synthetic")

    mocked_parser.parse_directory(input_dir, output_dir)
    stats = print_corpus_stats(output_dir)
    captured = capsys.readouterr().out

    assert stats["total_docs"] == 1
    assert stats["total_chunks"] == 2
    assert stats["table_chunks"] == 1
    assert "Total Documents" in captured
    assert "Chunks With Markdown Tables" in captured


@pytest.mark.skipif(
    not list(settings.raw_pdf_dir.glob("*.pdf")),
    reason="No PDF files present in data/raw_pdfs for integration test.",
)
def test_real_pdf_integration(tmp_path: Path) -> None:
    """Integration test against real PDFs in data/raw_pdfs when available."""
    pytest.importorskip("docling")
    from src.ingestion.parser import parse_directory

    output_dir = tmp_path / "processed_integration"
    written = parse_directory(settings.raw_pdf_dir, output_dir, force=True)
    assert len(written) > 0

    for json_path in written:
        parsed = ParsedDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
        _assert_parsed_document_invariants(parsed)

    print_corpus_stats(output_dir)
