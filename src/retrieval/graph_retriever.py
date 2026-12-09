from collections import defaultdict, deque
from typing import Any

import networkx as nx
from qdrant_client import QdrantClient, models

from src.config import settings
from src.retrieval.entity_linker import load_unified_graph
from src.retrieval.router import GraphRAGState
from src.retrieval.schemas import RetrievedContext
from src.retrieval.vector_retriever import get_shared_qdrant_client


def traverse_subgraph(
    seed_nodes: list[str],
    graph: nx.MultiDiGraph,
    max_hops: int = 2,
    max_triples: int = 25,
) -> tuple[list[dict[str, str]], list[str]]:
    """Run bounded BFS over incoming and outgoing edges and return ranked triples and chunk IDs."""
    if not seed_nodes or graph.number_of_nodes() == 0 or max_hops <= 0 or max_triples <= 0:
        return [], []

    valid_seeds: list[str] = []
    seed_set: set[str] = set()
    for node in seed_nodes:
        if node in graph.nodes and node not in seed_set:
            seed_set.add(node)
            valid_seeds.append(node)

    if not valid_seeds:
        return [], []

    visited_depth: dict[str, int] = {node: 0 for node in valid_seeds}
    queue: deque[tuple[str, int]] = deque((node, 0) for node in valid_seeds)

    seen_edges: set[tuple[str, str, str, str]] = set()
    collected: list[tuple[int, str, str, str, str, str, str]] = []
    node_doc_ids: dict[str, set[str]] = defaultdict(set)

    for node_id in graph.nodes:
        raw_docs = graph.nodes[node_id].get("doc_ids") or []
        for doc in raw_docs:
            if doc:
                node_doc_ids[str(node_id)].add(str(doc))

    while queue:
        curr, depth = queue.popleft()
        if depth >= max_hops:
            continue

        # Prevent hub explosion on ultra-high-degree generic nodes during hop-2 expansion.
        if depth >= 1 and curr not in seed_set and graph.degree(curr) > 80:
            continue

        incident_edges = [
            (str(u), str(v), data, str(v))
            for u, v, data in graph.out_edges(curr, data=True)
        ] + [
            (str(u), str(v), data, str(u))
            for u, v, data in graph.in_edges(curr, data=True)
        ]

        for u, v, data, neighbor in incident_edges:
            predicate = str(data.get("predicate") or "")
            evidence = str(data.get("evidence") or "")
            doc_id = str(data.get("doc_id") or "")
            chunk_id = str(data.get("chunk_id") or "")

            edge_key = (u, predicate, v, chunk_id)
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                collected.append((depth + 1, u, predicate, v, evidence, doc_id, chunk_id))
                if doc_id:
                    node_doc_ids[u].add(doc_id)
                    node_doc_ids[v].add(doc_id)

            if neighbor not in visited_depth:
                visited_depth[neighbor] = depth + 1
                if depth + 1 < max_hops:
                    queue.append((neighbor, depth + 1))

    if not collected:
        return [], []

    bridge_nodes = {node for node, docs in node_doc_ids.items() if len(docs) >= 2}

    def _score_edge(item: tuple[int, str, str, str, str, str, str]) -> tuple[float, int, str, str, str, str]:
        hop, u, predicate, v, evidence, _doc_id, chunk_id = item
        score = 0.0
        if u in seed_set and v in seed_set:
            score += 4.0
        elif u in seed_set or v in seed_set:
            score += 2.0
        if u in bridge_nodes or v in bridge_nodes:
            score += 1.5
        if hop == 1:
            score += 1.0
        if evidence:
            score += 0.5
        return (-score, hop, u, predicate, v, chunk_id)

    ranked_edges = sorted(collected, key=_score_edge)[:max_triples]

    triples: list[dict[str, str]] = []
    chunk_ids: list[str] = []
    seen_chunks: set[str] = set()

    for _hop, u, predicate, v, evidence, doc_id, chunk_id in ranked_edges:
        triples.append(
            {
                "subject": u,
                "predicate": predicate,
                "object": v,
                "evidence": evidence,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
            }
        )
        if chunk_id and chunk_id not in seen_chunks:
            seen_chunks.add(chunk_id)
            chunk_ids.append(chunk_id)

    return triples, chunk_ids


def hydrate_chunks_by_ids(
    chunk_ids: list[str],
    client: QdrantClient,
    limit: int = 8,
) -> list[RetrievedContext]:
    """Fetch exact chunk payloads from Qdrant for grounded graph chunk IDs."""
    if not chunk_ids or limit <= 0:
        return []

    target_ids: list[str] = []
    seen: set[str] = set()
    for cid in chunk_ids:
        if cid and cid not in seen:
            seen.add(cid)
            target_ids.append(cid)
            if len(target_ids) >= limit:
                break

    if not target_ids:
        return []

    points, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="chunk_id",
                    match=models.MatchAny(any=target_ids),
                )
            ]
        ),
        limit=len(target_ids),
        with_payload=True,
        with_vectors=False,
    )

    by_chunk_id: dict[str, RetrievedContext] = {}
    for point in points:
        payload = point.payload or {}
        text = str(payload.get("text") or payload.get("contextualized_text") or "").strip()
        if not text:
            continue

        cid = str(payload.get("chunk_id") or point.id)
        doc_id = str(payload.get("doc_id") or "unknown")
        section_header = str(payload.get("section_header") or "")
        raw_pages = payload.get("page_numbers") or []
        page_numbers = [int(p) for p in raw_pages if isinstance(p, int)]

        by_chunk_id[cid] = RetrievedContext(
            chunk_id=cid,
            doc_id=doc_id,
            section_header=section_header,
            page_numbers=page_numbers,
            text=text,
            score=1.0,
            source_branch="graph",
        )

    ordered: list[RetrievedContext] = []
    for cid in target_ids:
        ctx = by_chunk_id.pop(cid, None)
        if ctx is not None:
            ordered.append(ctx)
    ordered.extend(by_chunk_id.values())
    return ordered


def graph_search_node(state: GraphRAGState) -> dict[str, Any]:
    """LangGraph node that executes 2-hop graph traversal and Qdrant chunk hydration."""
    route_decision = state.get("route_decision")
    linked_node_ids = state.get("linked_node_ids") or []

    if (
        route_decision is not None and route_decision.route == "factual_vector"
    ) or not linked_node_ids:
        return {"graph_contexts": [], "subgraph_triples": []}

    graph = load_unified_graph()
    triples, chunk_ids = traverse_subgraph(linked_node_ids, graph)
    if not chunk_ids:
        return {"graph_contexts": [], "subgraph_triples": triples}

    client = get_shared_qdrant_client()
    contexts = hydrate_chunks_by_ids(chunk_ids, client)
    return {"graph_contexts": contexts, "subgraph_triples": triples}
