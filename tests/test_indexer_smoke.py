from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest

from src.config import settings
from src.ingestion.graph_schemas import (
    DocumentGraph,
    EntityType,
    GraphEntity,
    GraphTriple,
)
from src.ingestion.schemas import DocumentChunk, ParsedDocument


@dataclass
class _FakeSparseEmbedding:
    indices: np.ndarray
    values: np.ndarray


class _FakeTextEmbedding:
    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [
            np.full(384, fill_value=0.05 * (idx + 1), dtype=np.float32)
            for idx, _ in enumerate(texts)
        ]


class _FakeSparseTextEmbedding:
    def __init__(self, model_name: str = "") -> None:
        self.model_name = model_name

    def embed(self, texts: list[str]) -> list[_FakeSparseEmbedding]:
        return [
            _FakeSparseEmbedding(
                indices=np.array([10 + idx, 42 + idx], dtype=np.int64),
                values=np.array([1.2, 0.8], dtype=np.float32),
            )
            for idx, _ in enumerate(texts)
        ]


def _load_indexer_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import src.ingestion.indexer, stubbing fastembed if not installed."""
    try:
        import src.ingestion.indexer as indexer_mod
    except ModuleNotFoundError:
        fastembed_mod = types.ModuleType("fastembed")
        fastembed_mod.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
        fastembed_mod.SparseTextEmbedding = _FakeSparseTextEmbedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", fastembed_mod)
        import src.ingestion.indexer as indexer_mod

    monkeypatch.setattr(indexer_mod, "TextEmbedding", _FakeTextEmbedding)
    monkeypatch.setattr(indexer_mod, "SparseTextEmbedding", _FakeSparseTextEmbedding)
    return indexer_mod


def test_dual_write_index_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate Qdrant dense+sparse upsert and NetworkX unified graph serialization."""
    from qdrant_client import QdrantClient

    indexer_mod = _load_indexer_module(monkeypatch)

    processed_dir = tmp_path / "processed"
    graphs_dir = tmp_path / "graphs"
    qdrant_dir = tmp_path / "qdrant_storage"
    processed_dir.mkdir()
    graphs_dir.mkdir()

    doc_id = "esp32_s3_datasheet"
    chunks = [
        DocumentChunk(
            chunk_id=DocumentChunk.build_chunk_id(doc_id, 1, 0),
            doc_id=doc_id,
            source_file="esp32_s3_datasheet.pdf",
            page_numbers=[1],
            section_header="Overview",
            text="ESP32-S3 supports SPI2 up to 80 MHz.",
            contextualized_text=DocumentChunk.build_contextualized_text(
                doc_id, "Overview", "ESP32-S3 supports SPI2 up to 80 MHz."
            ),
            has_table=False,
        ),
        DocumentChunk(
            chunk_id=DocumentChunk.build_chunk_id(doc_id, 2, 1),
            doc_id=doc_id,
            source_file="esp32_s3_datasheet.pdf",
            page_numbers=[2],
            section_header="Pinout",
            text="| Pin | Function |\n|---|---|\n| GPIO12 | SPI2_CLK |",
            contextualized_text=DocumentChunk.build_contextualized_text(
                doc_id, "Pinout", "| Pin | Function |\n|---|---|\n| GPIO12 | SPI2_CLK |"
            ),
            has_table=True,
        ),
        DocumentChunk(
            chunk_id=DocumentChunk.build_chunk_id(doc_id, 3, 2),
            doc_id=doc_id,
            source_file="esp32_s3_datasheet.pdf",
            page_numbers=[3],
            section_header="Electrical Characteristics",
            text="Recommended operating voltage VDD is 3.3 V.",
            contextualized_text=DocumentChunk.build_contextualized_text(
                doc_id, "Electrical Characteristics", "Recommended operating voltage VDD is 3.3 V."
            ),
            has_table=False,
        ),
    ]
    parsed_doc = ParsedDocument(
        doc_id=doc_id,
        source_file="esp32_s3_datasheet.pdf",
        total_pages=3,
        chunks=chunks,
    )
    (processed_dir / f"{doc_id}.json").write_text(
        parsed_doc.model_dump_json(indent=2), encoding="utf-8"
    )

    doc_graph = DocumentGraph(
        doc_id=doc_id,
        entities=[
            GraphEntity(
                entity_id="ESP32_S3",
                name="ESP32-S3",
                entity_type=EntityType.COMPONENT,
                description="Dual-core MCU.",
            ),
            GraphEntity(
                entity_id="SPI_2",
                name="SPI2",
                entity_type=EntityType.PERIPHERAL,
                description="General purpose SPI controller.",
            ),
            GraphEntity(
                entity_id="GPIO_12",
                name="GPIO12",
                entity_type=EntityType.PIN,
                description="SPI2 clock pin.",
            ),
        ],
        triples=[
            GraphTriple(
                subject_id="ESP32_S3",
                predicate="SUPPORTS_PERIPHERAL",
                object_id="SPI_2",
                evidence="ESP32-S3 supports SPI2 up to 80 MHz.",
                chunk_id=chunks[0].chunk_id,
                doc_id=doc_id,
            ),
            GraphTriple(
                subject_id="GPIO_12",
                predicate="HAS_FUNCTION",
                object_id="SPI_2",
                evidence="GPIO12 | Function: SPI2_CLK",
                chunk_id=chunks[1].chunk_id,
                doc_id=doc_id,
            ),
        ],
    )
    (graphs_dir / f"{doc_id}_graph.json").write_text(
        doc_graph.model_dump_json(indent=2), encoding="utf-8"
    )

    test_client = QdrantClient(path=str(qdrant_dir))
    monkeypatch.setattr(settings, "qdrant_collection", "test_tech_datasheets")
    monkeypatch.setattr(settings, "graph_store_path", graphs_dir / "unified_graph.json")
    monkeypatch.setattr(type(settings), "get_qdrant_client", lambda self: test_client)

    total_points, num_nodes, num_edges = indexer_mod.run_indexing(
        processed_dir=processed_dir,
        graphs_dir=graphs_dir,
        recreate=True,
    )

    assert total_points == 3
    assert num_nodes == 3
    assert num_edges == 2

    # Verify Qdrant local collection points, dense+sparse vectors, and entity_ids payload
    verify_client = QdrantClient(path=str(qdrant_dir))
    try:
        count_res = verify_client.count(collection_name="test_tech_datasheets", exact=True)
        assert count_res.count == 3

        records, _ = verify_client.scroll(
            collection_name="test_tech_datasheets",
            limit=10,
            with_payload=True,
            with_vectors=True,
        )
        assert len(records) == 3
        payloads_by_chunk = {r.payload["chunk_id"]: r for r in records if r.payload}

        first_rec = payloads_by_chunk[chunks[0].chunk_id]
        assert isinstance(first_rec.vector, dict)
        assert "dense" in first_rec.vector
        assert "sparse" in first_rec.vector
        assert len(first_rec.vector["dense"]) == 384
        assert set(first_rec.payload["entity_ids"]) == {"ESP32_S3", "SPI_2"}

        second_rec = payloads_by_chunk[chunks[1].chunk_id]
        assert set(second_rec.payload["entity_ids"]) == {"GPIO_12", "SPI_2"}
        assert second_rec.payload["has_table"] is True

        third_rec = payloads_by_chunk[chunks[2].chunk_id]
        assert third_rec.payload["entity_ids"] == []
    finally:
        verify_client.close()

    # Verify unified NetworkX JSON graph round-trip
    unified_path = graphs_dir / "unified_graph.json"
    assert unified_path.exists()
    loaded_graph = nx.node_link_graph(
        json.loads(unified_path.read_text(encoding="utf-8")),
        directed=True,
        multigraph=True,
    )
    assert loaded_graph.number_of_nodes() == 3
    assert loaded_graph.number_of_edges() == 2

    spi_node = loaded_graph.nodes["SPI_2"]
    assert isinstance(spi_node["chunk_ids"], list)
    assert set(spi_node["chunk_ids"]) == {chunks[0].chunk_id, chunks[1].chunk_id}

    edge_data = list(loaded_graph.edges(data=True))
    assert all("chunk_id" in attrs and attrs["chunk_id"] for _, _, attrs in edge_data)


def verify_live_index() -> None:
    """Open local Qdrant and unified_graph.json, print stats, and run a sample dense query."""
    from fastembed import TextEmbedding
    from qdrant_client import QdrantClient

    graph_path = (
        settings.graph_store_path
        if settings.graph_store_path.suffix.lower() == ".json"
        else settings.graphs_dir / "unified_graph.json"
    )

    if graph_path.exists():
        graph = nx.node_link_graph(
            json.loads(graph_path.read_text(encoding="utf-8")),
            directed=True,
            multigraph=True,
        )
        print(
            f"Unified Graph ({graph_path}): "
            f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )
    else:
        print(f"Unified Graph not found at {graph_path}")

    client = QdrantClient(path=str(settings.qdrant_local_path))
    try:
        if not client.collection_exists(settings.qdrant_collection):
            print(f"Qdrant collection {settings.qdrant_collection!r} does not exist.")
            return

        count_res = client.count(collection_name=settings.qdrant_collection, exact=True)
        print(
            f"Qdrant Collection {settings.qdrant_collection!r}: "
            f"{count_res.count} points"
        )

        query_text = "SPI clock frequency and voltage"
        embedder = TextEmbedding(model_name=settings.dense_model_name)
        query_vec = next(iter(embedder.embed([query_text]))).tolist()

        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vec,
            using="dense",
            limit=2,
            with_payload=True,
        )
        print(f"Top-2 dense hits for {query_text!r}:")
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            print(
                f"  {rank}. doc_id={payload.get('doc_id')} | "
                f"section_header={payload.get('section_header')!r} | "
                f"score={point.score:.4f}"
            )
    finally:
        client.close()


if __name__ == "__main__":
    verify_live_index()
