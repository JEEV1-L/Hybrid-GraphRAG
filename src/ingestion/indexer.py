import argparse
import json
import logging
import uuid
from collections import defaultdict
from pathlib import Path

import networkx as nx
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.config import settings
from src.ingestion.graph_schemas import DocumentGraph
from src.ingestion.schemas import DocumentChunk, ParsedDocument

logger = logging.getLogger(__name__)

DENSE_VECTOR_SIZE = 384
BATCH_SIZE = 32


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    recreate: bool = False,
) -> None:
    """Create or recreate the hybrid dense+sparse Qdrant collection."""
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        logger.info("Dropping existing Qdrant collection %r (--recreate).", collection_name)
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        logger.info("Creating hybrid Qdrant collection %r...", collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )


def load_document_graphs(graphs_dir: Path) -> list[DocumentGraph]:
    """Load all *_graph.json artifacts from graphs_dir."""
    if not graphs_dir.exists():
        logger.warning("Graphs directory %s does not exist.", graphs_dir)
        return []

    graph_files = sorted(p for p in graphs_dir.glob("*_graph.json") if p.is_file())
    if not graph_files:
        logger.info("No *_graph.json files found in %s.", graphs_dir)
        return []

    doc_graphs: list[DocumentGraph] = []
    for graph_file in graph_files:
        try:
            doc_graphs.append(
                DocumentGraph.model_validate_json(graph_file.read_text(encoding="utf-8"))
            )
        except Exception:
            logger.exception("Failed to load DocumentGraph %s; skipping.", graph_file)
    return doc_graphs


def build_chunk_entity_map(doc_graphs: list[DocumentGraph]) -> dict[str, list[str]]:
    """Map each chunk_id to a sorted list of entity_ids linked via triples."""
    chunk_entities: dict[str, set[str]] = defaultdict(set)
    for doc_graph in doc_graphs:
        for triple in doc_graph.triples:
            chunk_entities[triple.chunk_id].add(triple.subject_id)
            chunk_entities[triple.chunk_id].add(triple.object_id)
    return {chunk_id: sorted(ids) for chunk_id, ids in chunk_entities.items()}


def build_unified_graph(doc_graphs: list[DocumentGraph]) -> nx.MultiDiGraph:
    """Merge all DocumentGraph objects into a unified NetworkX MultiDiGraph."""
    graph = nx.MultiDiGraph()
    node_doc_ids: dict[str, set[str]] = defaultdict(set)
    node_chunk_ids: dict[str, set[str]] = defaultdict(set)

    for doc_graph in doc_graphs:
        for entity in doc_graph.entities:
            node_doc_ids[entity.entity_id].add(doc_graph.doc_id)
            if not graph.has_node(entity.entity_id):
                graph.add_node(
                    entity.entity_id,
                    name=entity.name,
                    entity_type=entity.entity_type.value,
                    description=entity.description,
                    doc_ids=[],
                    chunk_ids=[],
                )
            else:
                existing_desc = str(graph.nodes[entity.entity_id].get("description", ""))
                if (
                    entity.description
                    and entity.description.lower() not in existing_desc.lower()
                ):
                    merged = (
                        f"{existing_desc.rstrip('.')} ; {entity.description}"
                        if existing_desc
                        else entity.description
                    )
                    graph.nodes[entity.entity_id]["description"] = merged

        for triple in doc_graph.triples:
            for endpoint in (triple.subject_id, triple.object_id):
                node_doc_ids[endpoint].add(triple.doc_id)
                node_chunk_ids[endpoint].add(triple.chunk_id)
                if not graph.has_node(endpoint):
                    graph.add_node(
                        endpoint,
                        name=endpoint,
                        entity_type="Feature",
                        description="",
                        doc_ids=[],
                        chunk_ids=[],
                    )

            edge_key = f"{triple.predicate}:{triple.chunk_id}"
            graph.add_edge(
                triple.subject_id,
                triple.object_id,
                key=edge_key,
                predicate=triple.predicate,
                evidence=triple.evidence,
                chunk_id=triple.chunk_id,
                doc_id=triple.doc_id,
            )

    for node_id in graph.nodes:
        graph.nodes[node_id]["doc_ids"] = sorted(node_doc_ids.get(node_id, set()))
        graph.nodes[node_id]["chunk_ids"] = sorted(node_chunk_ids.get(node_id, set()))

    return graph


def save_unified_graph(graph: nx.MultiDiGraph, output_path: Path) -> Path:
    """Serialize the unified NetworkX MultiDiGraph to JSON via node_link_data."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(graph)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output_path


def load_parsed_chunks(processed_dir: Path) -> list[DocumentChunk]:
    """Load all DocumentChunk objects from ParsedDocument JSON files."""
    if not processed_dir.exists():
        logger.warning("Processed directory %s does not exist.", processed_dir)
        return []

    json_files = sorted(p for p in processed_dir.glob("*.json") if p.is_file())
    if not json_files:
        logger.info("No ParsedDocument JSON files found in %s.", processed_dir)
        return []

    chunks: list[DocumentChunk] = []
    for json_file in json_files:
        try:
            doc = ParsedDocument.model_validate_json(json_file.read_text(encoding="utf-8"))
            chunks.extend(doc.chunks)
        except Exception:
            logger.exception("Failed to load ParsedDocument %s; skipping.", json_file)
    return chunks


def index_chunks_to_qdrant(
    chunks: list[DocumentChunk],
    chunk_entity_map: dict[str, list[str]],
    client: QdrantClient,
    collection_name: str,
    recreate: bool = False,
) -> int:
    """Embed chunks with FastEmbed (dense + sparse BM25) and upsert into Qdrant."""
    ensure_qdrant_collection(client, collection_name=collection_name, recreate=recreate)

    if not chunks:
        logger.info("No chunks to index into Qdrant.")
        return 0

    dense_model = TextEmbedding(model_name=settings.dense_model_name)
    sparse_model = SparseTextEmbedding(model_name=settings.sparse_model_name)

    total_indexed = 0
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk.contextualized_text for chunk in batch]

        dense_embeddings = list(dense_model.embed(texts))
        sparse_embeddings = list(sparse_model.embed(texts))

        points: list[PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(
            batch, dense_embeddings, sparse_embeddings, strict=True
        ):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec.tolist(),
                        "sparse": SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "source_file": chunk.source_file,
                        "page_numbers": chunk.page_numbers,
                        "section_header": chunk.section_header,
                        "text": chunk.text,
                        "contextualized_text": chunk.contextualized_text,
                        "has_table": chunk.has_table,
                        "entity_ids": chunk_entity_map.get(chunk.chunk_id, []),
                    },
                )
            )

        client.upsert(collection_name=collection_name, points=points)
        total_indexed += len(points)

    return total_indexed


def run_indexing(
    processed_dir: Path | None = None,
    graphs_dir: Path | None = None,
    recreate: bool = False,
) -> tuple[int, int, int]:
    """Dual-write processed chunks to Qdrant and document graphs to unified JSON."""
    resolved_processed = processed_dir or settings.processed_dir
    resolved_graphs = graphs_dir or settings.graphs_dir

    doc_graphs = load_document_graphs(resolved_graphs)
    chunk_entity_map = build_chunk_entity_map(doc_graphs)
    unified_graph = build_unified_graph(doc_graphs)

    graph_output_path = (
        settings.graph_store_path
        if settings.graph_store_path.suffix.lower() == ".json"
        else resolved_graphs / "unified_graph.json"
    )
    save_unified_graph(unified_graph, graph_output_path)

    chunks = load_parsed_chunks(resolved_processed)
    client = settings.get_qdrant_client()
    try:
        total_points = index_chunks_to_qdrant(
            chunks=chunks,
            chunk_entity_map=chunk_entity_map,
            client=client,
            collection_name=settings.qdrant_collection,
            recreate=recreate,
        )
    finally:
        client.close()

    num_nodes = unified_graph.number_of_nodes()
    num_edges = unified_graph.number_of_edges()
    logger.info(
        "Indexing complete: %d Qdrant points indexed, %d unique graph nodes, %d graph edges (saved to %s).",
        total_points,
        num_nodes,
        num_edges,
        graph_output_path,
    )
    return total_points, num_nodes, num_edges


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index processed chunks into Qdrant and merge document graphs."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=settings.processed_dir,
        help="Directory containing ParsedDocument JSON files.",
    )
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=settings.graphs_dir,
        help="Directory containing *_graph.json files.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before indexing.",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _build_arg_parser().parse_args()
    run_indexing(
        processed_dir=args.processed_dir,
        graphs_dir=args.graphs_dir,
        recreate=args.recreate,
    )
