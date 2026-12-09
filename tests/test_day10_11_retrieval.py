import networkx as nx

from src.retrieval.entity_linker import link_entities, link_entities_node
from src.retrieval.graph_retriever import graph_search_node, traverse_subgraph
from src.retrieval.router import GraphRAGState, analyze_and_route
from src.retrieval.vector_retriever import get_shared_qdrant_client, vector_search_node


def _build_synthetic_two_doc_graph() -> nx.MultiDiGraph:
    """Build a synthetic 2-document graph connected via a shared I2C bridge node."""
    graph = nx.MultiDiGraph()
    graph.add_node("CHIP_A", name="chip_a", doc_ids=["doc_chip_a"])
    graph.add_node("I2C", name="I2C", doc_ids=["doc_chip_a", "doc_sensor_b"])
    graph.add_node("SENSOR_B", name="sensor_b", doc_ids=["doc_sensor_b"])

    graph.add_edge(
        "CHIP_A",
        "I2C",
        predicate="SUPPORTS",
        evidence="CHIP_A supports I2C master/slave mode.",
        doc_id="doc_chip_a",
        chunk_id="chunk_a1",
    )
    graph.add_edge(
        "SENSOR_B",
        "I2C",
        predicate="SUPPORTS",
        evidence="SENSOR_B communicates over I2C bus.",
        doc_id="doc_sensor_b",
        chunk_id="chunk_b1",
    )
    return graph


def test_traverse_subgraph_bidirectional_two_hop_discovers_sibling() -> None:
    """2-hop bidirectional BFS from CHIP_A traverses I2C to discover SENSOR_B and both chunks."""
    graph = _build_synthetic_two_doc_graph()

    triples, chunk_ids = traverse_subgraph(["CHIP_A"], graph, max_hops=2, max_triples=10)

    discovered_nodes = {t["subject"] for t in triples} | {t["object"] for t in triples}
    assert "SENSOR_B" in discovered_nodes
    assert "I2C" in discovered_nodes
    assert set(chunk_ids) == {"chunk_a1", "chunk_b1"}


def test_traverse_subgraph_skips_high_degree_hub_on_hop_two() -> None:
    """Hop-2 expansion skips non-seed nodes with degree > 80 to prevent hub explosion."""
    graph = nx.MultiDiGraph()
    graph.add_node("SEED_CHIP", name="seed_chip", doc_ids=["doc_1"])
    graph.add_node("GENERIC_HUB", name="generic_hub", doc_ids=["doc_1", "doc_2"])
    graph.add_edge(
        "SEED_CHIP",
        "GENERIC_HUB",
        predicate="USES",
        evidence="Seed uses hub.",
        doc_id="doc_1",
        chunk_id="chunk_seed",
    )

    for idx in range(85):
        leaf = f"LEAF_{idx}"
        graph.add_node(leaf, name=leaf.lower(), doc_ids=["doc_2"])
        graph.add_edge(
            leaf,
            "GENERIC_HUB",
            predicate="USES",
            evidence=f"{leaf} uses hub.",
            doc_id="doc_2",
            chunk_id=f"chunk_leaf_{idx}",
        )

    triples, chunk_ids = traverse_subgraph(["SEED_CHIP"], graph, max_hops=2, max_triples=25)

    assert len(triples) == 1
    assert triples[0]["subject"] == "SEED_CHIP"
    assert triples[0]["object"] == "GENERIC_HUB"
    assert chunk_ids == ["chunk_seed"]


def test_link_entities_matches_exact_and_substring() -> None:
    """Entity linker prioritizes exact matches and resolves substring mentions."""
    graph = _build_synthetic_two_doc_graph()
    matched = link_entities(["CHIP_A", "SENSOR"], graph, max_matches_per_seed=2)
    assert matched == ["CHIP_A", "SENSOR_B"]


def verify_live_branches() -> None:
    """Run vector_search_node and graph_search_node live and print doc_id diversity & triples."""
    query = "Which sensors connect to ESP32-S3 via I2C or SPI at 3.3V?"
    state: GraphRAGState = {
        "query": query,
        "route_decision": None,
        "linked_node_ids": [],
        "vector_contexts": [],
        "graph_contexts": [],
        "subgraph_triples": [],
        "reranked_contexts": [],
        "final_response": None,
    }

    try:
        state.update(analyze_and_route(state))
        state.update(link_entities_node(state))
        state.update(vector_search_node(state))
        state.update(graph_search_node(state))

        vector_docs = sorted({ctx.doc_id for ctx in state["vector_contexts"]})
        graph_docs = sorted({ctx.doc_id for ctx in state["graph_contexts"]})
        combined_docs = sorted(set(vector_docs) | set(graph_docs))

        print(f"Query: {query}")
        print(f"Route: {state['route_decision'].route if state['route_decision'] else None}")
        print(f"Linked nodes: {state['linked_node_ids']}")
        print(
            f"Vector branch: {len(state['vector_contexts'])} chunks, "
            f"{len(vector_docs)} doc_ids -> {vector_docs}"
        )
        print(
            f"Graph branch:  {len(state['graph_contexts'])} chunks, "
            f"{len(graph_docs)} doc_ids -> {graph_docs}"
        )
        print(f"Combined doc_id diversity ({len(combined_docs)}): {combined_docs}")
        print("Sample 2-hop triples:")
        for triple in state["subgraph_triples"][:8]:
            print(
                f"  ({triple['subject']}) -[{triple['predicate']}]-> "
                f"({triple['object']}) [doc={triple['doc_id']}, chunk={triple['chunk_id']}]"
            )
    finally:
        get_shared_qdrant_client().close()


if __name__ == "__main__":
    verify_live_branches()
