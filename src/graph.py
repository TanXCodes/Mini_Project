"""Owner: Muhurt (Routing). Build the NetworkX road graph.

Step 1 of the synopsis plan: graph + basic Dijkstra.
Edge weight here is free-flow travel time (seconds). ML delay is added later.
"""
import math

import networkx as nx
import pandas as pd

# Fallback speeds (km/h) if a segment has no speed in the traffic data
DEFAULT_SPEED = {
    "primary": 40,
    "secondary": 35,
    "tertiary": 30,
    "residential": 25,
    "living_street": 15,
    "primary_link": 30,
    "busway": 30,
}


def build_graph(nodes_csv, edges_csv, traffic_csv=None):
    """Return nx.DiGraph.

    - oneway road: one direction only, otherwise both directions
    - node attributes: lat, lon, has_signal
    - edge attributes: segment_id, length_km, road_class, free_flow_s
    - if two roads connect the same pair of junctions, keep the faster one
    """
    nodes = pd.read_csv(nodes_csv)
    edges = pd.read_csv(edges_csv)

    speed = {}
    if traffic_csv:
        t = pd.read_csv(traffic_csv, usecols=["segment_id", "free_flow_speed_kmph"])
        t["segment_id"] = t["segment_id"].astype(str)
        speed = t.groupby("segment_id")["free_flow_speed_kmph"].mean().to_dict()

    G = nx.DiGraph()
    has_signal_col = nodes["has_signal"].fillna(False).astype(bool)
    for idx, r in enumerate(nodes.itertuples()):
        G.add_node(
            r.junction_id,
            lat=float(r.lat),
            lon=float(r.lon),
            has_signal=bool(has_signal_col.iloc[idx]),
        )

    for r in edges.itertuples():
        seg_id = str(r.segment_id)
        raw_kmph = speed.get(seg_id)
        if raw_kmph is not None and math.isfinite(float(raw_kmph)) and float(raw_kmph) > 0:
            kmph = float(raw_kmph)
        else:
            kmph = float(DEFAULT_SPEED.get(r.road_class, 25))

        length_km = max(0.0, float(r.length_km))
        free_flow_s = length_km / kmph * 3600.0
        data = dict(
            segment_id=r.segment_id,
            length_km=length_km,
            road_class=r.road_class,
            free_flow_s=free_flow_s,
        )
        pairs = [(r.from_node, r.to_node)]
        if not bool(r.oneway):
            pairs.append((r.to_node, r.from_node))
        for a, b in pairs:
            if G.has_edge(a, b) and G[a][b]["free_flow_s"] <= free_flow_s:
                continue  # keep the faster duplicate
            G.add_edge(a, b, **data)
    return G


def largest_component(G):
    """Junctions from which every other junction is reachable (safe to use
    as source / hospital)."""
    if G.number_of_nodes() == 0:
        return set()
    return max(nx.strongly_connected_components(G), key=len)
