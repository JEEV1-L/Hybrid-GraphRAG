import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

import networkx as nx

from src.config import settings
from src.retrieval.router import GraphRAGState

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def _norm_key(value: str) -> str:
    """Normalize an identifier or name to compact alphanumeric/underscore form."""
    return _NON_ALNUM_RE.sub("_", value.strip().upper()).strip("_")


def _compact_key(value: str) -> str:
    """Normalize an identifier or name by stripping all non-alphanumeric characters."""
    return _NON_ALNUM_RE.sub("", value.strip().upper())


def _tokenize(value: str) -> set[str]:
    """Split a string into uppercase alphanumeric tokens."""
    return {tok for tok in _NON_ALNUM_RE.split(value.strip().upper()) if tok}


@lru_cache(maxsize=4)
def _load_graph_cached(resolved_path: str) -> nx.MultiDiGraph:
    """Load and cache a NetworkX MultiDiGraph from a node-link JSON file."""
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"Unified knowledge graph not found at {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return nx.node_link_graph(data, directed=True, multigraph=True)


def load_unified_graph(graph_path: Path | str | None = None) -> nx.MultiDiGraph:
    """Return the cached unified knowledge graph loaded from disk."""
    target = Path(graph_path) if graph_path is not None else settings.graphs_dir / "unified_graph.json"
    return _load_graph_cached(str(target.resolve()))


def link_entities(
    seed_entities: list[str],
    graph: nx.MultiDiGraph,
    max_matches_per_seed: int = 3,
) -> list[str]:
    """Map extracted seed entities onto canonical node IDs in the knowledge graph."""
    if not seed_entities or graph.number_of_nodes() == 0 or max_matches_per_seed <= 0:
        return []

    node_ids: list[str] = [str(node) for node in graph.nodes()]
    upper_id_map: dict[str, str] = {}
    compact_map: dict[str, list[str]] = {}
    search_entries: list[tuple[str, str, str, set[str]]] = []
    fuzzy_corpus_to_node: dict[str, str] = {}

    for node_id in node_ids:
        attrs = graph.nodes[node_id]
        raw_name = str(attrs.get("name") or node_id)
        norm_id = _norm_key(node_id)
        norm_name = _norm_key(raw_name)
        compact_id = _compact_key(node_id)
        compact_name = _compact_key(raw_name)
        tokens = _tokenize(node_id) | _tokenize(raw_name)

        upper_id_map[node_id.upper()] = node_id
        for key in (compact_id, compact_name):
            if key:
                compact_map.setdefault(key, [])
                if node_id not in compact_map[key]:
                    compact_map[key].append(node_id)

        search_entries.append((node_id, norm_id, norm_name, tokens))
        fuzzy_corpus_to_node.setdefault(norm_id, node_id)
        if norm_name:
            fuzzy_corpus_to_node.setdefault(norm_name, node_id)

    fuzzy_keys = list(fuzzy_corpus_to_node.keys())
    matched_ids: list[str] = []
    global_seen: set[str] = set()

    for raw_seed in seed_entities:
        seed = raw_seed.strip()
        if not seed:
            continue

        seed_upper = seed.upper()
        seed_norm = _norm_key(seed)
        seed_compact = _compact_key(seed)
        seed_tokens = _tokenize(seed)

        seed_matches: list[str] = []
        seed_seen: set[str] = set()

        def _add_match(candidate: str) -> bool:
            if candidate not in seed_seen:
                seed_seen.add(candidate)
                seed_matches.append(candidate)
            return len(seed_matches) >= max_matches_per_seed

        # 1. Exact node ID match (highest priority)
        if seed in graph.nodes:
            if _add_match(seed):
                pass
        elif seed_upper in upper_id_map:
            _add_match(upper_id_map[seed_upper])

        if len(seed_matches) < max_matches_per_seed and seed_compact in compact_map:
            for cand in compact_map[seed_compact]:
                if _add_match(cand):
                    break

        # 2. Substring / prefix / token-overlap match against node IDs and name attributes
        if len(seed_matches) < max_matches_per_seed and seed_norm:
            scored_candidates: list[tuple[int, float, int, str]] = []
            for node_id, norm_id, norm_name, tokens in search_entries:
                if node_id in seed_seen:
                    continue

                is_prefix = norm_id.startswith(seed_norm) or norm_name.startswith(seed_norm)
                is_substr = (
                    len(seed_norm) >= 2
                    and (
                        seed_norm in norm_id
                        or seed_norm in norm_name
                        or (len(norm_id) >= 3 and norm_id in seed_norm)
                    )
                )
                overlap_count = len(seed_tokens & tokens) if seed_tokens else 0

                if not (is_prefix or is_substr or overlap_count > 0):
                    continue

                if is_prefix:
                    tier = 0
                elif seed_tokens and seed_tokens.issubset(tokens):
                    tier = 1
                elif is_substr:
                    tier = 2
                else:
                    tier = 3

                union_size = len(seed_tokens | tokens) or 1
                jaccard = overlap_count / union_size
                scored_candidates.append((tier, -jaccard, len(node_id), node_id))

            scored_candidates.sort()
            for _, _, _, cand in scored_candidates:
                if _add_match(cand):
                    break

        # 3. Fuzzy difflib fallback against node IDs and name attributes
        if len(seed_matches) < max_matches_per_seed and seed_norm:
            close_keys = difflib.get_close_matches(
                seed_norm,
                fuzzy_keys,
                n=max_matches_per_seed * 2,
                cutoff=0.72,
            )
            for key in close_keys:
                cand = fuzzy_corpus_to_node[key]
                if _add_match(cand):
                    break

        for cand in seed_matches:
            if cand not in global_seen:
                global_seen.add(cand)
                matched_ids.append(cand)

    return matched_ids


def link_entities_node(state: GraphRAGState) -> dict[str, list[str]]:
    """LangGraph node that links routed seed entities to unified graph node IDs."""
    route_decision = state.get("route_decision")
    seed_entities = route_decision.seed_entities if route_decision is not None else []
    if not seed_entities:
        return {"linked_node_ids": []}

    graph = load_unified_graph()
    matched_ids = link_entities(seed_entities, graph)
    return {"linked_node_ids": matched_ids}
