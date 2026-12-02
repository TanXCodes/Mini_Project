import networkx as nx
import pytest

from src.routing import compute_route, compute_alternative_routes, NoPath


def tiny_graph():
    """A -> B -> D (slow) and A -> C -> D (fast)."""
    G = nx.DiGraph()
    G.add_edge("A", "B", segment_id="AB", free_flow_s=10)
    G.add_edge("B", "D", segment_id="BD", free_flow_s=50)
    G.add_edge("A", "C", segment_id="AC", free_flow_s=20)
    G.add_edge("C", "D", segment_id="CD", free_flow_s=20)
    G.add_node("Z")
    return G


def test_picks_fastest_route():
    r = compute_route("A", "D", G=tiny_graph())
    assert r["path"] == ["A", "C", "D"]
    assert r["total_cost_s"] == 40


def test_delay_can_change_route():
    delay = lambda seg, sc: 100 if seg == "CD" else 0   # CD becomes jammed
    r = compute_route("A", "D", delay_fn=delay, G=tiny_graph())
    assert r["path"] == ["A", "B", "D"]


def test_same_source_and_hospital():
    with pytest.raises(ValueError):
        compute_route("A", "A", G=tiny_graph())


def test_unreachable():
    with pytest.raises(NoPath):
        compute_route("A", "Z", G=tiny_graph())

def test_unknown_source():
    with pytest.raises(ValueError, match="unknown junction id"):
        compute_route("X", "D", G=tiny_graph())


def test_unknown_hospital():
    with pytest.raises(ValueError, match="unknown junction id"):
        compute_route("A", "X", G=tiny_graph())

@pytest.mark.parametrize(
    "bad_delay",
    [-1, float("nan"), float("inf"), float("-inf")]
)
def test_invalid_ml_delay(bad_delay):
    delay = lambda seg, sc: bad_delay

    with pytest.raises(
        ValueError,
        match="finite and non-negative"
    ):
        compute_route(
            "A",
            "D",
            delay_fn=delay,
            G=tiny_graph()
        )


def test_empty_graph_is_respected():
    G = nx.DiGraph()

    with pytest.raises(ValueError, match="unknown junction id"):
        compute_route("A", "D", G=G)


def test_alternative_routes_diverse_corridors():
    G = nx.DiGraph()
    # Path 1: A -> B -> D (cost 20)
    G.add_edge("A", "B", segment_id="AB", free_flow_s=10)
    G.add_edge("B", "D", segment_id="BD", free_flow_s=10)
    # Path 2: A -> C -> D (cost 30, disjoint)
    G.add_edge("A", "C", segment_id="AC", free_flow_s=15)
    G.add_edge("C", "D", segment_id="CD", free_flow_s=15)
    # Path 3: A -> E -> D (cost 40, disjoint)
    G.add_edge("A", "E", segment_id="AE", free_flow_s=20)
    G.add_edge("E", "D", segment_id="ED", free_flow_s=20)

    routes = compute_alternative_routes("A", "D", G=G, max_routes=3, min_diversity=0.25)
    assert len(routes) == 3
    assert [r["total_cost_s"] for r in routes] == [20.0, 30.0, 40.0]
    assert routes[0]["path"] == ["A", "B", "D"]

    with pytest.raises(ValueError, match="min_diversity"):
        compute_alternative_routes("A", "D", G=G, min_diversity=1.0)


def alternative_routes_graph():
    """Graph with four possible routes from A to D."""
    G = nx.DiGraph()

    G.add_edge("A", "B", segment_id="AB", free_flow_s=10)
    G.add_edge("B", "D", segment_id="BD", free_flow_s=10)

    G.add_edge("A", "C", segment_id="AC", free_flow_s=11)
    G.add_edge("C", "D", segment_id="CD", free_flow_s=11)

    G.add_edge("A", "E", segment_id="AE", free_flow_s=12)
    G.add_edge("E", "D", segment_id="ED", free_flow_s=12)

    G.add_edge("A", "F", segment_id="AF", free_flow_s=13)
    G.add_edge("F", "D", segment_id="FD", free_flow_s=13)

    G.add_node("Z")
    return G


def test_alternative_routes_maximum_three():
    routes = compute_alternative_routes("A", "D", G=alternative_routes_graph())
    assert len(routes) == 3


def test_alternative_routes_costs_non_decreasing():
    routes = compute_alternative_routes("A", "D", G=alternative_routes_graph())
    costs = [route["total_cost_s"] for route in routes]
    assert costs == sorted(costs)


def test_first_alternative_matches_compute_route():
    G = alternative_routes_graph()
    best_route = compute_route("A", "D", G=G)
    alternatives = compute_alternative_routes("A", "D", G=G)
    assert alternatives[0]["path"] == best_route["path"]
    assert alternatives[0]["total_cost_s"] == best_route["total_cost_s"]


@pytest.mark.parametrize("bad_limit", [0, -1, 1.5, True])
def test_invalid_max_routes(bad_limit):
    with pytest.raises(ValueError, match="positive integer"):
        compute_alternative_routes(
            "A",
            "D",
            G=alternative_routes_graph(),
            max_routes=bad_limit,
        )


def test_alternative_routes_unreachable():
    with pytest.raises(NoPath):
        compute_alternative_routes("A", "Z", G=alternative_routes_graph())






