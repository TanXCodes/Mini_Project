"""Owner: Muhurt. Dijkstra on the road graph.

Edge cost = free-flow travel time + ML delay (delay_fn, added in the ML step).
Signal waiting time is NOT added here, the simulator adds it.
"""
import math
from pathlib import Path

import networkx as nx
import yaml

from src.graph import build_graph


class NoPath(Exception):
    pass


_GRAPHS = {}


def get_graph(config_path="config.yaml"):
    """Build and cache the graph per resolved config path."""
    resolved = str(Path(config_path).resolve())
    if resolved not in _GRAPHS:
        with open(resolved) as f:
            p = yaml.safe_load(f)["paths"]
        _GRAPHS[resolved] = build_graph(p["nodes"], p["edges"], p["traffic"])
    return _GRAPHS[resolved]



def compute_route(source, hospital, scenario=None, delay_fn=None, G=None):
    """Fastest route from source to hospital."""

    if G is None:
        G = get_graph()

    if source == hospital:
        raise ValueError("source and hospital must be different")

    if source not in G or hospital not in G:
        raise ValueError("unknown junction id")

    def seg_time(a, b):
        d = G[a][b]

        free_flow = float(d["free_flow_s"])

        if not math.isfinite(free_flow) or free_flow < 0:
            raise ValueError(
                "free-flow time must be finite and non-negative"
            )

        extra = float(
            delay_fn(d["segment_id"], scenario)
            if delay_fn else 0.0
        )

        if not math.isfinite(extra) or extra < 0:
            raise ValueError(
                "ML delay must be finite and non-negative"
            )

        return free_flow + extra

    def weight(a, b, d):
        return seg_time(a, b)

    try:
        path = nx.dijkstra_path(G, source, hospital, weight=weight)
    except nx.NetworkXNoPath:
        raise NoPath(f"no route from {source} to {hospital}")

    pairs = list(zip(path, path[1:]))
    times = [seg_time(a, b) for a, b in pairs]

    return {
        "path": path,
        "segments": [G[a][b]["segment_id"] for a, b in pairs],
        "segment_times_s": times,
        "total_cost_s": sum(times)
    }

def _build_route_dict(G, path, seg_time):
    """Package a node path into the standard route dictionary."""
    pairs = list(zip(path, path[1:]))
    times = [seg_time(a, b) for a, b in pairs]
    return {
        "path": path,
        "segments": [G[a][b]["segment_id"] for a, b in pairs],
        "segment_times_s": times,
        "total_cost_s": sum(times),
    }


def _make_seg_time(G, delay_fn):
    """Build a validated segment travel-time lookup for graph G."""
    def seg_time(a, b, scenario=None):
        d = G[a][b]
        free_flow = float(d["free_flow_s"])
        if not math.isfinite(free_flow) or free_flow < 0:
            raise ValueError("free-flow time must be finite and non-negative")

        extra = float(delay_fn(d["segment_id"], scenario) if delay_fn else 0.0)
        if not math.isfinite(extra) or extra < 0:
            raise ValueError("ML delay must be finite and non-negative")

        return free_flow + extra

    return seg_time


def compute_alternative_routes(
    source,
    hospital,
    scenario=None,
    delay_fn=None,
    G=None,
    max_routes=3,
    min_diversity=0.0,
    penalty_factor=1.5,
):
    """Return up to max_routes candidate paths ranked by road travel cost.

    When min_diversity > 0, iteratively penalizes previously used edges so
    returned alternatives represent distinct corridors rather than 1-block detours.
    """
    if G is None:
        G = get_graph()

    if source == hospital:
        raise ValueError("source and hospital must be different")

    if source not in G or hospital not in G:
        raise ValueError("unknown junction id")

    if (
        isinstance(max_routes, bool)
        or not isinstance(max_routes, int)
        or max_routes < 1
    ):
        raise ValueError("max_routes must be a positive integer")

    if not math.isfinite(min_diversity) or not (0.0 <= min_diversity < 1.0):
        raise ValueError("min_diversity must be in [0.0, 1.0)")

    if not math.isfinite(penalty_factor) or penalty_factor < 1.0:
        raise ValueError("penalty_factor must be >= 1.0")

    base_seg_time = _make_seg_time(G, delay_fn)

    def seg_time(a, b):
        return base_seg_time(a, b, scenario)

    def weight(a, b, _data):
        return seg_time(a, b)

    try:
        if min_diversity <= 0.0:
            paths = nx.shortest_simple_paths(G, source, hospital, weight=weight)
            routes = []
            for path in paths:
                routes.append(_build_route_dict(G, path, seg_time))
                if len(routes) >= max_routes:
                    break
            return routes

        # Diversified corridor search via iterative edge penalization.
        edge_costs = {(a, b): seg_time(a, b) for a, b in G.edges()}
        edge_usage = {}
        selected = []
        selected_edges = []
        seen_paths = set()
        max_overlap = 1.0 - min_diversity

        def penalized_weight(a, b, _data):
            return edge_costs[(a, b)] * (penalty_factor ** edge_usage.get((a, b), 0))

        for _ in range(max_routes * 6):
            path = nx.dijkstra_path(G, source, hospital, weight=penalized_weight)
            path_key = tuple(path)
            edges = set(zip(path, path[1:]))

            for edge in edges:
                edge_usage[edge] = edge_usage.get(edge, 0) + 1

            if path_key not in seen_paths:
                is_diverse = all(
                    len(edges & kept) / len(edges | kept) <= max_overlap
                    for kept in selected_edges
                )
                if is_diverse or not selected:
                    selected.append(_build_route_dict(G, path, seg_time))
                    selected_edges.append(edges)
                    seen_paths.add(path_key)

            if len(selected) >= max_routes:
                break

        # Top up with shortest simple paths if the graph has fewer distinct corridors.
        if len(selected) < max_routes:
            for path in nx.shortest_simple_paths(G, source, hospital, weight=weight):
                path_key = tuple(path)
                if path_key not in seen_paths:
                    selected.append(_build_route_dict(G, path, seg_time))
                    seen_paths.add(path_key)
                if len(selected) >= max_routes:
                    break

        selected.sort(key=lambda route: route["total_cost_s"])
        return selected

    except nx.NetworkXNoPath:
        raise NoPath(f"no route from {source} to {hospital}")
