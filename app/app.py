"""LifeLane — AI-Based Emergency Corridor System
Run: python -m streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.graph import largest_component
from src.predict import delay_fn, get_scenario_delays
from src.routing import NoPath, compute_alternative_routes, compute_route, get_graph
from src.simulator import load_config, load_signal_nodes, run_simulation


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="LifeLane — Emergency Corridor Dispatch",
    page_icon="🚑",
    layout="wide",
)

PRIMARY_GREEN = "#1B5E3F"
PRIMARY_GREEN_DARK = "#144830"
AMBER_WARN = "#B45309"
CRIMSON_ALERT = "#B91C1C"
COBALT_ALT = "#1D4ED8"
SLATE_MUTED = "#475569"

SCENARIO_LABELS = {
    "midday_normal": "Midday Normal",
    "morning_peak": "Morning Peak",
    "evening_peak": "Evening Peak",
    "evening_peak_accident": "Evening Peak + Accident",
}

ALT_ROUTE_STYLES = [
    (COBALT_ALT, 4, "Alternative 2", "10, 7"),
    (SLATE_MUTED, 4, "Alternative 3", "4, 7"),
]


# ---------------- EDITORIAL LIGHT STYLING ----------------

st.markdown("""
<style>
    :root {
        --bg-canvas: #FAF9F6;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F3F2EE;
        --ink-primary: #0F172A;
        --ink-secondary: #334155;
        --ink-muted: #64748B;
        --border-hairline: #E2E8F0;
        --border-strong: #CBD5E1;
        --accent: #1B5E3F;
        --accent-hover: #144830;
        --accent-soft: #ECFDF5;
    }

    html, body, .stApp {
        background-color: var(--bg-canvas);
        color: var(--ink-primary);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        line-height: 1.55;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    [data-testid="stSidebar"] {
        background-color: var(--bg-subtle);
        border-right: 1px solid var(--border-hairline);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        color: var(--ink-primary);
        letter-spacing: -0.025em;
        font-weight: 700;
    }

    h1 { font-size: 1.95rem; line-height: 1.2; }
    h2 { font-size: 1.35rem; line-height: 1.3; letter-spacing: -0.018em; }
    h3 { font-size: 1.05rem; line-height: 1.35; letter-spacing: -0.012em; }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: var(--ink-secondary);
        line-height: 1.58;
    }

    /* Ensure tags & alert banners keep crisp readable contrast */
    span[data-baseweb="tag"],
    span[data-baseweb="tag"] * {
        color: #FFFFFF !important;
    }

    /* Editorial Masthead */
    .masthead {
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-left: 4px solid var(--accent);
        border-radius: 10px;
        padding: 22px 26px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        margin-bottom: 18px;
    }

    .masthead-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 6px;
    }

    .masthead-title {
        font-size: 1.85rem;
        font-weight: 750;
        letter-spacing: -0.03em;
        color: var(--ink-primary);
        margin: 0 0 8px 0;
        line-height: 1.18;
    }

    .masthead-sub {
        font-size: 0.96rem;
        color: var(--ink-secondary);
        margin: 0;
        line-height: 1.55;
        max-width: 68ch;
    }

    /* Brand Header */
    .brand-lockup {
        padding: 4px 0 8px 0;
    }

    .brand-eyebrow {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 2px;
    }

    .brand-title {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--ink-primary);
        margin: 0;
    }

    .brand-sub {
        font-size: 0.82rem;
        color: var(--ink-muted);
        margin-top: 2px;
    }

    /* Flat Editorial Metrics with Tabular Figures (uniform height & width) */
    div[data-testid="stMetric"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 10px;
        padding: 14px 16px;
        width: 100%;
        min-height: 108px;
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        transition: border-color 160ms ease-out, box-shadow 160ms ease-out;
        min-width: 0;
    }

    div[data-testid="stMetric"]:hover {
        border-color: var(--border-strong);
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }

    div[data-testid="stMetricLabel"] {
        color: var(--ink-muted);
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    div[data-testid="stMetricValue"] {
        color: var(--ink-primary);
        font-variant-numeric: tabular-nums;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    div[data-testid="stMetricDelta"] {
        font-variant-numeric: tabular-nums;
        font-weight: 600;
    }

    /* Primary & Secondary Buttons (force crisp contrast on inner <p>/<span>) */
    button[data-testid="stBaseButton-primary"],
    div.stButton > button[kind="primary"] {
        background-color: var(--accent) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--accent) !important;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        transition: background-color 150ms ease-out, border-color 150ms ease-out, transform 150ms ease-out;
    }

    button[data-testid="stBaseButton-primary"] *,
    div.stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
    }

    button[data-testid="stBaseButton-primary"]:hover,
    div.stButton > button[kind="primary"]:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        color: #FFFFFF !important;
    }

    button[data-testid="stBaseButton-primary"]:active,
    div.stButton > button[kind="primary"]:active {
        transform: translateY(1px);
    }

    button[data-testid="stBaseButton-secondary"],
    div.stDownloadButton > button {
        background-color: var(--bg-surface) !important;
        color: var(--ink-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 8px;
        font-weight: 600;
        transition: border-color 150ms ease-out, background-color 150ms ease-out;
    }

    button[data-testid="stBaseButton-secondary"] *,
    div.stDownloadButton > button * {
        color: var(--ink-primary) !important;
    }

    button[data-testid="stBaseButton-secondary"]:hover,
    div.stDownloadButton > button:hover {
        background-color: var(--bg-subtle) !important;
        border-color: var(--ink-primary) !important;
    }

    /* Dataframes & Tabs */
    div[data-testid="stDataFrame"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 10px;
        overflow-x: auto;
        font-variant-numeric: tabular-nums;
    }

    button[data-baseweb="tab"] {
        font-weight: 600;
        color: var(--ink-muted);
        transition: color 150ms ease-out;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent);
    }

    /* Structured Pipeline Index Rows */
    .pipeline-row {
        display: flex;
        align-items: flex-start;
        gap: 12px;
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 9px;
        padding: 12px 14px;
        margin-bottom: 8px;
        transition: border-color 160ms ease-out;
    }

    .pipeline-row:hover {
        border-color: var(--accent);
    }

    .pipeline-idx {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--accent);
        background: var(--accent-soft);
        border: 1px solid #B7DFCA;
        border-radius: 6px;
        padding: 2px 7px;
        flex-shrink: 0;
        margin-top: 2px;
    }

    .pipeline-title {
        font-size: 0.92rem;
        font-weight: 650;
        color: var(--ink-primary);
        margin-bottom: 2px;
    }

    .pipeline-desc {
        font-size: 0.83rem;
        color: var(--ink-muted);
        line-height: 1.48;
    }

    /* Inline Map Legend Strip */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 14px 20px;
        padding: 11px 15px;
        margin-top: 8px;
        margin-bottom: 14px;
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 8px;
        color: var(--ink-secondary);
        font-size: 0.82rem;
        overflow-x: auto;
    }

    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
        font-weight: 500;
    }

    .section-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--ink-muted);
        margin-bottom: 4px;
    }

    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid transparent;
        margin-bottom: 6px;
    }

    .status-pill-active {
        background: #ECFDF5;
        color: #144830;
        border-color: #B7DFCA;
    }

    .status-pill-muted {
        background: #F1F5F9;
        color: #334155;
        border-color: #CBD5E1;
    }

    /* Responsive Mobile & Narrow Viewport Safeguards */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.1rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .masthead {
            padding: 16px 18px;
        }
        .masthead-title {
            font-size: 1.45rem;
        }
        div[data-testid="column"] {
            min-width: 0;
            margin-bottom: 0.45rem;
        }
        iframe {
            max-width: 100%;
        }
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD PROJECT DATA ----------------

@st.cache_resource
def load_everything():
    cfg = load_config()
    graph = get_graph()
    paths = cfg["paths"]

    nodes_df = pd.read_csv(paths["nodes"])
    edges_df = pd.read_csv(paths["edges"])

    has_signal_col = nodes_df["has_signal"].fillna(False).astype(bool)
    real_signals = set(nodes_df.loc[has_signal_col, "junction_id"])
    signal_nodes = load_signal_nodes(
        paths["nodes"],
        paths["edges"],
        cfg["signals"]["extra_simulated_signals"],
    )
    reachable_nodes = sorted(largest_component(graph))

    return cfg, graph, signal_nodes, real_signals, nodes_df, edges_df, reachable_nodes


cfg, G, signal_nodes, real_signal_nodes, nodes_df, edges_df, reachable_nodes = load_everything()

N_RUNS = int(cfg.get("simulation", {}).get("n_runs", 30))
SCENARIOS = {item["name"]: item for item in cfg["scenarios"]}
SCENARIO_ORDER = [item["name"] for item in cfg["scenarios"]]
TRIPS = {
    item.get("name", f"Trip {idx}"): (item["source"], item["hospital"])
    for idx, item in enumerate(cfg["trips"], start=1)
}


# ---------------- CORE HELPERS ----------------

def format_scenario_label(name):
    return SCENARIO_LABELS.get(name, name.replace("_", " ").title())


def build_eval_scenario(scenario_name, custom_affected=None):
    """Return a scenario dict enabling localized ML accident modeling when active."""
    base = dict(SCENARIOS[scenario_name])
    if custom_affected is not None:
        affected = [str(seg) for seg in custom_affected]
        base["affected_segments"] = affected
        base["accident"] = len(affected) > 0
    base["localized_incident_model"] = bool(base.get("accident"))
    return base


def get_route_distance_km(route):
    return sum(
        float(G[a][b]["length_km"])
        for a, b in zip(route["path"], route["path"][1:])
    )


def get_route_signals(route):
    return [node for node in route["path"][1:-1] if node in signal_nodes]


def evaluate_route_under_delays(route, scenario_delays):
    """Compute actual traversal times along a path under scenario delays."""
    pairs = list(zip(route["path"], route["path"][1:]))
    times = [
        float(G[a][b]["free_flow_s"]) + float(scenario_delays.get(str(G[a][b]["segment_id"]), 0.0))
        for a, b in pairs
    ]
    return {
        "path": route["path"],
        "segments": route["segments"],
        "segment_times_s": times,
        "total_cost_s": sum(times),
    }


def simulate_route(route):
    """Run N_RUNS Monte Carlo signal simulations in normal and priority modes."""
    results = {"normal": [], "priority": []}
    for seed in range(N_RUNS):
        for mode in results:
            results[mode].append(run_simulation(route, mode, seed, signal_nodes, cfg))
    return results


def average_metric(runs, mode, key, decimals=1):
    return round(sum(item.get(key, 0.0) for item in runs[mode]) / len(runs[mode]), decimals)


def make_summary(runs):
    return pd.DataFrame({
        "Mode": ["Normal", "Priority"],
        "Journey Time (s)": [
            average_metric(runs, "normal", "journey_time_s"),
            average_metric(runs, "priority", "journey_time_s"),
        ],
        "Wait Time (s)": [
            average_metric(runs, "normal", "wait_time_s"),
            average_metric(runs, "priority", "wait_time_s"),
        ],
        "Priority Transition (s)": [
            0.0,
            average_metric(runs, "priority", "priority_time_s"),
        ],
        "Cross-Traffic Hold (s)": [
            0.0,
            average_metric(runs, "priority", "cross_traffic_delay_s"),
        ],
        "Red Stops": [
            average_metric(runs, "normal", "red_stops"),
            average_metric(runs, "priority", "red_stops"),
        ],
    })


def pick_representative_seed(runs):
    """Pick a run seed that hits red signals and reflects typical savings."""
    savings = [
        runs["normal"][seed]["journey_time_s"] - runs["priority"][seed]["journey_time_s"]
        for seed in range(N_RUNS)
    ]
    avg_saved = sum(savings) / len(savings)
    red_seeds = [seed for seed in range(N_RUNS) if runs["normal"][seed]["red_stops"] > 0]
    pool = red_seeds if red_seeds else list(range(N_RUNS))
    return min(pool, key=lambda seed: abs(savings[seed] - avg_saved))


def build_junction_summary(runs, route):
    """Aggregate normal wait vs priority transition per signal junction across all seeds."""
    route_sigs = get_route_signals(route)
    if not route_sigs:
        return pd.DataFrame()

    normal_waits = {node: [] for node in route_sigs}
    priority_waits = {node: [] for node in route_sigs}

    for run in runs["normal"]:
        seen = {}
        for ev in run["events"]:
            seen[ev["junction"]] = seen.get(ev["junction"], 0.0) + float(ev["wait_s"])
        for node in route_sigs:
            normal_waits[node].append(seen.get(node, 0.0))

    for run in runs["priority"]:
        seen = {}
        for ev in run["events"]:
            if ev["state"] == "PRIORITY_TRANSITION":
                seen[ev["junction"]] = seen.get(ev["junction"], 0.0) + float(ev["duration_s"])
        for node in route_sigs:
            priority_waits[node].append(seen.get(node, 0.0))

    rows = []
    for node in route_sigs:
        n_list = normal_waits[node]
        p_list = priority_waits[node]
        red_rate = 100.0 * sum(1 for w in n_list if w > 0) / len(n_list)
        avg_n = sum(n_list) / len(n_list)
        avg_p = sum(p_list) / len(p_list)
        rows.append({
            "Junction ID": node,
            "Signal Type": "Real OSM Signal" if node in real_signal_nodes else "Simulated Signal",
            "Red Hit Rate (%)": round(red_rate, 1),
            "Avg Normal Wait (s)": round(avg_n, 2),
            "Avg Priority Delay (s)": round(avg_p, 2),
            "Avg Time Saved (s)": round(avg_n - avg_p, 2),
        })

    return pd.DataFrame(rows)


def compare_alternative_routes(source, hospital, eval_scenario, use_ml):
    """Find diverse alternative corridors, simulate under real scenario traffic, and rank."""
    candidates = compute_alternative_routes(
        source,
        hospital,
        scenario=eval_scenario,
        delay_fn=(delay_fn if use_ml else None),
        G=G,
        max_routes=3,
        min_diversity=0.25,
    )

    if not candidates:
        raise ValueError("No valid corridors found between selected source and hospital.")

    scenario_delays = get_scenario_delays(eval_scenario)
    evaluated = []

    for route in candidates:
        sim_route = route if use_ml else evaluate_route_under_delays(route, scenario_delays)
        priority_runs = [
            run_simulation(sim_route, "priority", seed, signal_nodes, cfg)
            for seed in range(N_RUNS)
        ]
        normal_runs = [
            run_simulation(sim_route, "normal", seed, signal_nodes, cfg)
            for seed in range(N_RUNS)
        ]

        avg_p = sum(r["journey_time_s"] for r in priority_runs) / N_RUNS
        avg_n = sum(r["journey_time_s"] for r in normal_runs) / N_RUNS
        evaluated.append({
            "router_route": route,
            "sim_route": sim_route,
            "distance_km": round(get_route_distance_km(route), 2),
            "segments": len(route["segments"]),
            "signals": len(get_route_signals(route)),
            "router_cost_s": round(route["total_cost_s"], 2),
            "actual_road_s": round(sim_route["total_cost_s"], 2),
            "avg_normal_s": round(avg_n, 2),
            "avg_priority_s": round(avg_p, 2),
            "priority_saved_s": round(avg_n - avg_p, 2),
        })

    evaluated.sort(key=lambda item: item["avg_priority_s"])

    rank_names = ["Recommended", "Alternative 2", "Alternative 3"]
    table_rows = []
    for idx, item in enumerate(evaluated):
        label = rank_names[idx] if idx < len(rank_names) else f"Alternative {idx + 1}"
        item["label"] = label
        table_rows.append({
            "Corridor": label,
            "Distance (km)": item["distance_km"],
            "Segments": item["segments"],
            "Signals": item["signals"],
            "Router Est. (s)": item["router_cost_s"],
            "Actual Road (s)": item["actual_road_s"],
            "Avg Normal (s)": item["avg_normal_s"],
            "Avg Priority (s)": item["avg_priority_s"],
            "Signal Saved (s)": item["priority_saved_s"],
        })

    baseline_freeflow = compute_route(source, hospital, G=G)
    baseline_actual = evaluate_route_under_delays(baseline_freeflow, scenario_delays)

    return evaluated, pd.DataFrame(table_rows), baseline_actual, scenario_delays


# ---------------- INTERACTIVE MAPS ----------------

def _segment_color(delay_s):
    if delay_s >= 5.0:
        return CRIMSON_ALERT
    if delay_s >= 1.5:
        return AMBER_WARN
    return PRIMARY_GREEN


def _create_base_map(center, zoom_start=14):
    """Create a reliable OpenStreetMap Folium basemap with scale control."""
    return folium.Map(location=center, zoom_start=zoom_start, tiles="OpenStreetMap", control_scale=True)


def create_overview_map(selected_corridor="All Corridors"):
    """Clean overview map showing all 3 corridors (numbered badges) or a single focused corridor."""
    all_coords = []
    corridor_colors = [PRIMARY_GREEN, COBALT_ALT, AMBER_WARN]
    items = list(TRIPS.items())
    focused = selected_corridor != "All Corridors" and selected_corridor in TRIPS

    routes_to_draw = []
    for idx, (trip_name, (src, dst)) in enumerate(items, start=1):
        if focused and trip_name != selected_corridor:
            continue
        route = compute_route(src, dst, G=G)
        coords = [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in route["path"]]
        routes_to_draw.append((idx, trip_name, route, coords, corridor_colors[(idx - 1) % len(corridor_colors)]))
        all_coords.extend(coords)

    center = (
        sum(p[0] for p in all_coords) / len(all_coords),
        sum(p[1] for p in all_coords) / len(all_coords),
    )

    map_obj = _create_base_map(center, zoom_start=14)

    corridor_group = folium.FeatureGroup(name="Emergency Corridors", show=True)
    for idx, trip_name, route, coords, color in routes_to_draw:
        folium.PolyLine(coords, color="#FFFFFF", weight=8, opacity=0.92).add_to(corridor_group)
        folium.PolyLine(
            coords,
            color=color,
            weight=5,
            opacity=0.95,
            tooltip=f"{trip_name} ({get_route_distance_km(route):.2f} km)",
        ).add_to(corridor_group)

        src_html = (
            f'<div style="background:{PRIMARY_GREEN};color:#fff;width:32px;height:32px;border:2px solid #fff;'
            'border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:16px;'
            'box-shadow:0 2px 6px rgba(15,23,42,0.35);">🚑</div>'
            if focused else
            f'<div style="background:{color};color:#fff;padding:2px 7px;height:22px;border:2px solid #fff;'
            'border-radius:999px;display:inline-flex;align-items:center;justify-content:center;gap:3px;'
            f'font-size:11px;font-weight:700;white-space:nowrap;box-shadow:0 1px 4px rgba(15,23,42,0.35);">🚑 {idx}</div>'
        )
        dst_html = (
            f'<div style="background:{CRIMSON_ALERT};color:#fff;width:32px;height:32px;border:2px solid #fff;'
            'border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:16px;'
            'box-shadow:0 2px 6px rgba(15,23,42,0.35);">🏥</div>'
            if focused else
            f'<div style="background:{CRIMSON_ALERT};color:#fff;padding:2px 7px;height:22px;border:2px solid #fff;'
            'border-radius:999px;display:inline-flex;align-items:center;justify-content:center;gap:3px;'
            f'font-size:10px;font-weight:700;white-space:nowrap;box-shadow:0 1px 4px rgba(15,23,42,0.35);">🏥 H{idx}</div>'
        )
        src_size = (32, 32) if focused else (46, 22)
        src_anchor = (16, 16) if focused else (23, 11)
        dst_size = (32, 32) if focused else (50, 22)
        dst_anchor = (16, 16) if focused else (25, 11)

        folium.Marker(
            coords[0],
            tooltip=f"Ambulance Start ({trip_name})",
            icon=folium.DivIcon(html=src_html, icon_size=src_size, icon_anchor=src_anchor),
        ).add_to(corridor_group)

        folium.Marker(
            coords[-1],
            tooltip=f"Hospital Destination ({trip_name})",
            icon=folium.DivIcon(html=dst_html, icon_size=dst_size, icon_anchor=dst_anchor),
        ).add_to(corridor_group)
    corridor_group.add_to(map_obj)

    visible_signals = (
        get_route_signals(routes_to_draw[0][2])
        if focused and routes_to_draw
        else signal_nodes
    )
    sig_group = folium.FeatureGroup(name=f"Traffic Signals ({len(visible_signals)})", show=True)
    for node_id in visible_signals:
        if node_id not in G:
            continue
        lat, lon = G.nodes[node_id]["lat"], G.nodes[node_id]["lon"]
        is_real = node_id in real_signal_nodes
        fill = AMBER_WARN if is_real else COBALT_ALT
        label = "Real OSM Signal" if is_real else "Simulated Busy Junction"
        folium.CircleMarker(
            location=(lat, lon),
            radius=5 if focused or is_real else 4,
            color="#FFFFFF",
            weight=1.5,
            fill=True,
            fill_color=fill,
            fill_opacity=0.95,
            tooltip=f"{label} | Node {node_id}",
        ).add_to(sig_group)
    sig_group.add_to(map_obj)

    acc_segments = set()
    for sc in cfg["scenarios"]:
        acc_segments.update(str(s) for s in sc.get("affected_segments", []))

    if acc_segments:
        acc_group = folium.FeatureGroup(name="Accident-Prone Segments", show=True)
        for u, v, data in G.edges(data=True):
            if str(data.get("segment_id")) not in acc_segments:
                continue
            pts = [(G.nodes[u]["lat"], G.nodes[u]["lon"]), (G.nodes[v]["lat"], G.nodes[v]["lon"])]
            folium.PolyLine(
                pts,
                color=CRIMSON_ALERT,
                weight=7,
                opacity=0.9,
                dash_array="7, 6",
                tooltip=f"Accident-configured segment: {data.get('segment_id')}",
            ).add_to(acc_group)
        acc_group.add_to(map_obj)

    folium.LayerControl(position="topright", collapsed=True).add_to(map_obj)
    map_obj.fit_bounds(all_coords, padding=(30, 30))
    return map_obj


def create_corridor_map(
    evaluated_routes,
    eval_scenario,
    scenario_delays,
    use_ml,
    baseline_route=None,
    junction_summary_df=None,
):
    """Render alternatives underneath, optional free-flow path, congestion-colored route, signals, and accidents."""
    recommended = evaluated_routes[0]["sim_route"]
    all_coords = [
        (G.nodes[n]["lat"], G.nodes[n]["lon"])
        for item in evaluated_routes
        for n in item["sim_route"]["path"]
    ]

    center = (
        sum(p[0] for p in all_coords) / len(all_coords),
        sum(p[1] for p in all_coords) / len(all_coords),
    )

    map_obj = _create_base_map(center, zoom_start=14)

    # 1. Draw Alternative 2 & 3 FIRST (visible by default) underneath Recommended.
    for idx, item in enumerate(evaluated_routes[1:]):
        color, weight, label, dash = ALT_ROUTE_STYLES[min(idx, len(ALT_ROUTE_STYLES) - 1)]
        coords = [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in item["sim_route"]["path"]]
        alt_group = folium.FeatureGroup(name=label, show=True)
        folium.PolyLine(
            coords,
            color=color,
            weight=weight,
            opacity=0.82,
            dash_array=dash,
            tooltip=f"{label} | {item['distance_km']} km | Priority: {item['avg_priority_s']} s",
        ).add_to(alt_group)
        alt_group.add_to(map_obj)

    # 2. Show Free-Flow Baseline Path when ML reroutes around congestion/accidents.
    if use_ml and baseline_route and baseline_route["path"] != recommended["path"]:
        base_coords = [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in baseline_route["path"]]
        base_group = folium.FeatureGroup(name="Free-Flow Path (ML OFF)", show=True)
        folium.PolyLine(
            base_coords,
            color="#334155",
            weight=5,
            opacity=0.85,
            dash_array="8, 8",
            tooltip=f"Naive Free-Flow Path (hits congestion/accident): {baseline_route['total_cost_s']:.1f} s",
        ).add_to(base_group)
        base_group.add_to(map_obj)

    # 3. Draw Recommended Route segment-by-segment colored by traffic delay.
    rec_group = folium.FeatureGroup(name="Recommended Route (Delay Colored)", show=True)
    rec_coords = [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in recommended["path"]]
    folium.PolyLine(rec_coords, color="#FFFFFF", weight=11, opacity=0.92).add_to(rec_group)

    for a, b in zip(recommended["path"], recommended["path"][1:]):
        edge = G[a][b]
        seg_id = str(edge["segment_id"])
        delay_s = float(scenario_delays.get(seg_id, 0.0))
        free_s = float(edge["free_flow_s"])
        seg_color = _segment_color(delay_s)
        seg_coords = [(G.nodes[a]["lat"], G.nodes[a]["lon"]), (G.nodes[b]["lat"], G.nodes[b]["lon"])]
        folium.PolyLine(
            seg_coords,
            color=seg_color,
            weight=7,
            opacity=0.98,
            tooltip=(
                f"Road: {edge.get('road_class', 'road')} | {edge['length_km']:.2f} km | "
                f"Free-flow: {free_s:.1f}s | Delay: +{delay_s:.1f}s"
            ),
        ).add_to(rec_group)
    rec_group.add_to(map_obj)

    # 4. Signal Junction Markers along Recommended Route.
    stats_lookup = {}
    if junction_summary_df is not None and not junction_summary_df.empty:
        stats_lookup = junction_summary_df.set_index("Junction ID").to_dict(orient="index")

    route_sigs = get_route_signals(recommended)
    if route_sigs:
        sig_group = folium.FeatureGroup(name=f"Signals on Route ({len(route_sigs)})", show=True)
        for node in route_sigs:
            lat, lon = G.nodes[node]["lat"], G.nodes[node]["lon"]
            is_real = node in real_signal_nodes
            ring = AMBER_WARN if is_real else COBALT_ALT
            info = stats_lookup.get(node, {})
            popup_html = (
                f"<b>Junction {node}</b><br>"
                f"Type: {'Real OSM' if is_real else 'Simulated'}<br>"
                f"Normal Avg Wait: {info.get('Avg Normal Wait (s)', 0)} s<br>"
                f"Priority Delay: {info.get('Avg Priority Delay (s)', 0)} s<br>"
                f"Avg Saved: <b>{info.get('Avg Time Saved (s)', 0)} s</b>"
            )
            folium.Marker(
                location=(lat, lon),
                tooltip=f"Signal {node} (Saves {info.get('Avg Time Saved (s)', 0)}s avg)",
                popup=folium.Popup(popup_html, max_width=240),
                icon=folium.DivIcon(
                    html=(
                        f'<div style="background:#FFFFFF;border:2.5px solid {ring};border-radius:50%;'
                        'width:26px;height:26px;display:flex;align-items:center;justify-content:center;'
                        'font-size:13px;box-shadow:0 1px 4px rgba(15,23,42,0.35);">🚦</div>'
                    ),
                    icon_size=(26, 26),
                    icon_anchor=(13, 13),
                ),
            ).add_to(sig_group)
        sig_group.add_to(map_obj)

    # 5. Accident Segments + Warning Markers.
    affected = {str(s) for s in eval_scenario.get("affected_segments", [])}
    if eval_scenario.get("accident") and affected:
        acc_group = folium.FeatureGroup(name="Accident Hotspots", show=True)
        marked_segments = set()
        for u, v, edge in G.edges(data=True):
            seg_id = str(edge.get("segment_id"))
            if seg_id not in affected:
                continue
            pts = [(G.nodes[u]["lat"], G.nodes[u]["lon"]), (G.nodes[v]["lat"], G.nodes[v]["lon"])]
            delay_s = float(scenario_delays.get(seg_id, 0.0))
            all_coords.extend(pts)

            folium.PolyLine(
                pts,
                color=CRIMSON_ALERT,
                weight=8,
                opacity=0.92,
                dash_array="8, 6",
                tooltip=f"Accident Road {seg_id} | Delay +{delay_s:.1f}s",
            ).add_to(acc_group)

            if seg_id not in marked_segments:
                marked_segments.add(seg_id)
                mid = ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
                folium.Marker(
                    location=mid,
                    tooltip=f"Accident Hotspot (+{delay_s:.1f}s delay)",
                    popup=f"<b>Accident Segment</b><br>{seg_id}<br>Delay Penalty: <b>+{delay_s:.1f} s</b>",
                    icon=folium.DivIcon(
                        html=(
                            f'<div style="background:{CRIMSON_ALERT};color:#fff;width:26px;height:26px;'
                            'border:2px solid #FFFFFF;border-radius:50%;display:flex;'
                            'align-items:center;justify-content:center;font-size:13px;'
                            'box-shadow:0 1px 4px rgba(15,23,42,0.35);">⚠️</div>'
                        ),
                        icon_size=(26, 26),
                        icon_anchor=(13, 13),
                    ),
                ).add_to(acc_group)
        acc_group.add_to(map_obj)

    # 6. Ambulance Source & Hospital Destination Markers.
    folium.Marker(
        rec_coords[0],
        tooltip="Ambulance Source",
        popup=f"Ambulance Starting Point | Node ID: {recommended['path'][0]}",
        icon=folium.DivIcon(
            html=(
                f'<div style="background:{PRIMARY_GREEN};width:34px;height:34px;border:2.5px solid #fff;'
                'border-radius:50%;display:flex;align-items:center;justify-content:center;'
                'font-size:18px;box-shadow:0 2px 6px rgba(15,23,42,0.35);">🚑</div>'
            ),
            icon_size=(34, 34),
            icon_anchor=(17, 17),
        ),
    ).add_to(map_obj)

    folium.Marker(
        rec_coords[-1],
        tooltip="Hospital Destination",
        popup=f"Hospital Destination | Node ID: {recommended['path'][-1]}",
        icon=folium.DivIcon(
            html=(
                f'<div style="background:{CRIMSON_ALERT};width:34px;height:34px;border:2.5px solid #fff;'
                'border-radius:50%;display:flex;align-items:center;justify-content:center;'
                'font-size:18px;box-shadow:0 2px 6px rgba(15,23,42,0.35);">🏥</div>'
            ),
            icon_size=(34, 34),
            icon_anchor=(17, 17),
        ),
    ).add_to(map_obj)

    folium.LayerControl(position="topright", collapsed=True).add_to(map_obj)
    map_obj.fit_bounds(all_coords, padding=(35, 35))
    return map_obj


def build_race_timeline(
    route,
    runs,
    seed,
    eval_scenario=None,
    scenario_delays=None,
    baseline_route=None,
    use_ml=True,
    scenario_label="",
):
    """Build synchronized node-arrival/departure timelines + scenario overlays for playback."""
    path = route["path"]
    seg_times = route["segment_times_s"]
    coords = [[float(G.nodes[n]["lat"]), float(G.nodes[n]["lon"])] for n in path]
    delays_map = scenario_delays or {}

    segments_payload = []
    for a, b in zip(path, path[1:]):
        seg_id = str(G[a][b]["segment_id"])
        delay_s = float(delays_map.get(seg_id, 0.0))
        segments_payload.append({
            "coords": [
                [float(G.nodes[a]["lat"]), float(G.nodes[a]["lon"])],
                [float(G.nodes[b]["lat"]), float(G.nodes[b]["lon"])],
            ],
            "color": _segment_color(delay_s) if delays_map else PRIMARY_GREEN,
            "delay_s": round(delay_s, 1),
        })

    baseline_coords = []
    if use_ml and baseline_route and baseline_route["path"] != path:
        baseline_coords = [
            [float(G.nodes[n]["lat"]), float(G.nodes[n]["lon"])]
            for n in baseline_route["path"]
        ]

    accidents_payload = []
    affected_ids = {str(s) for s in (eval_scenario or {}).get("affected_segments", [])}
    if (eval_scenario or {}).get("accident") and affected_ids:
        seen_acc = set()
        for u, v, edge in G.edges(data=True):
            seg_id = str(edge.get("segment_id"))
            if seg_id not in affected_ids or seg_id in seen_acc:
                continue
            seen_acc.add(seg_id)
            p1 = [float(G.nodes[u]["lat"]), float(G.nodes[u]["lon"])]
            p2 = [float(G.nodes[v]["lat"]), float(G.nodes[v]["lon"])]
            accidents_payload.append({
                "id": seg_id,
                "coords": [p1, p2],
                "mid": [round((p1[0] + p2[0]) / 2.0, 6), round((p1[1] + p2[1]) / 2.0, 6)],
                "delay_s": round(float(delays_map.get(seg_id, 0.0)), 1),
            })

    normal_waits = {}
    for ev in runs["normal"][seed]["events"]:
        normal_waits[ev["junction"]] = float(ev["wait_s"])

    priority_windows = {}
    for ev in runs["priority"][seed]["events"]:
        j = ev["junction"]
        entry = priority_windows.setdefault(j, {"start": float(ev["t"]), "trans": 0.0, "cross": 0.0})
        if ev["state"] == "PRIORITY_TRANSITION":
            entry["trans"] = float(ev["duration_s"])
        elif ev["state"] == "PRIORITY_GREEN":
            entry["cross"] = float(ev["duration_s"])

    cum_dist = [0.0]
    for a, b in zip(path, path[1:]):
        cum_dist.append(cum_dist[-1] + float(G[a][b].get("length_km", 0.0)))
    total_km = cum_dist[-1] if cum_dist[-1] > 0 else max(1, len(path) - 1)

    def trace_steps(is_priority):
        steps = []
        t = 0.0
        for idx, node in enumerate(path):
            if idx > 0:
                t += float(seg_times[idx - 1])
            t_arr = round(t, 2)
            wait = 0.0
            if 0 < idx < len(path) - 1 and node in signal_nodes:
                if is_priority:
                    wait = priority_windows.get(node, {}).get("trans", 0.0)
                else:
                    wait = normal_waits.get(node, 0.0)
            t += wait
            pct = (cum_dist[idx] / cum_dist[-1] * 100.0) if cum_dist[-1] > 0 else (idx / total_km * 100.0)
            steps.append({
                "lat": coords[idx][0],
                "lon": coords[idx][1],
                "t_arr": t_arr,
                "t_dep": round(t, 2),
                "wait": round(wait, 1),
                "pct": round(pct, 2),
            })
        return steps, round(t, 1)

    norm_steps, norm_total = trace_steps(False)
    prio_steps, prio_total = trace_steps(True)

    signals_payload = []
    for idx, node in enumerate(path):
        if 0 < idx < len(path) - 1 and node in signal_nodes:
            pw = priority_windows.get(node, {"start": 0.0, "trans": 0.0, "cross": 4.0})
            signals_payload.append({
                "id": str(node),
                "lat": coords[idx][0],
                "lon": coords[idx][1],
                "pct": norm_steps[idx]["pct"],
                "norm_arr": norm_steps[idx]["t_arr"],
                "norm_dep": norm_steps[idx]["t_dep"],
                "norm_wait": norm_steps[idx]["wait"],
                "prio_arr": prio_steps[idx]["t_arr"],
                "prio_green": round(prio_steps[idx]["t_arr"] + pw["trans"], 2),
                "prio_end": round(prio_steps[idx]["t_arr"] + pw["trans"] + pw["cross"], 2),
            })

    return {
        "seed": seed,
        "scenario_label": scenario_label,
        "coords": coords,
        "segments": segments_payload,
        "baseline_coords": baseline_coords,
        "accidents": accidents_payload,
        "normal_steps": norm_steps,
        "priority_steps": prio_steps,
        "normal_total": norm_total,
        "priority_total": prio_total,
        "signals": signals_payload,
    }


def build_race_playback_html(timeline):
    """Self-contained HTML+CSS+JS Leaflet animation comparing Normal vs Priority ambulances."""
    data_json = json.dumps(timeline)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; background: #FAF9F6; color: #0F172A; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 14px; background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 8px; margin-bottom: 10px;
  }}
  .controls {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  button {{
    border: 1px solid #CBD5E1; background: #FFFFFF; color: #0F172A; font-weight: 600;
    font-size: 12px; padding: 6px 11px; border-radius: 6px; cursor: pointer;
    transition: background-color 150ms ease-out, border-color 150ms ease-out;
  }}
  button:hover {{ background: #F3F2EE; border-color: #94A3B8; }}
  button.primary {{ background: #1B5E3F; color: #FFFFFF; border-color: #1B5E3F; }}
  button.primary:hover {{ background: #144830; border-color: #144830; }}
  button.active-speed {{ background: #ECFDF5; color: #1B5E3F; border-color: #1B5E3F; }}
  .telemetry {{
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    font-size: 12px; font-variant-numeric: tabular-nums;
  }}
  .clock {{ font-weight: 700; font-size: 13px; color: #0F172A; }}
  .pill {{ padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }}
  .pill-prio {{ background: #ECFDF5; color: #144830; border: 1px solid #B7DFCA; }}
  .pill-norm {{ background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }}
  .pill-scen {{ background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }}
  .compare-strip {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px;
  }}
  .mode-card {{
    padding: 6px 10px; border-radius: 7px; border: 1px solid #E2E8F0; background: #FFFFFF;
    font-size: 11px; font-weight: 600; color: #334155;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
  }}
  .mode-card-norm-red {{
    background: #FEF2F2; border-color: #DC2626; color: #991B1B;
  }}
  .mode-card-prio-active {{
    background: #ECFDF5; border-color: #1B5E3F; color: #144830;
  }}
  .red-stop-callout {{
    background: #DC2626 !important; color: #FFFFFF !important; border: 1.5px solid #FFFFFF !important;
    border-radius: 6px !important; font-size: 11px !important; font-weight: 700 !important;
    padding: 2px 7px !important; box-shadow: 0 2px 6px rgba(185, 28, 28, 0.35) !important;
  }}
  .red-stop-callout::before {{ border-right-color: #DC2626 !important; }}
  #race-map {{ width: 100%; height: 345px; border: 1px solid #E2E8F0; border-radius: 8px; }}
  #race-map .leaflet-tile-pane {{ filter: saturate(0.62) brightness(1.04) contrast(0.92); }}
  .lane-tracker {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px;
    padding: 8px 12px; margin-bottom: 8px; display: flex; flex-direction: column; gap: 6px;
  }}
  .lane-row {{
    display: grid; grid-template-columns: 112px 1fr 48px; align-items: center; gap: 8px;
    font-size: 11px; font-weight: 700;
  }}
  .lane-bar {{
    position: relative; height: 10px; background: #F1F5F9; border-radius: 999px;
    border: 1px solid #E2E8F0;
  }}
  .lane-fill-prio {{ position: absolute; left: 0; top: 0; bottom: 0; background: #1B5E3F; border-radius: 999px; width: 0%; }}
  .lane-fill-norm {{ position: absolute; left: 0; top: 0; bottom: 0; background: #64748B; border-radius: 999px; width: 0%; }}
  .lane-fill-norm.stopped {{ background: #DC2626; }}
  .lane-sig-tick {{
    position: absolute; top: -3px; width: 4px; height: 14px; border-radius: 2px;
    background: #CBD5E1; transform: translateX(-50%);
  }}
  .lane-sig-tick.has-red {{ background: #FCA5A5; }}
  .lane-dot {{
    position: absolute; top: 50%; width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid #FFFFFF; transform: translate(-50%, -50%);
    box-shadow: 0 1px 4px rgba(15,23,42,0.35); left: 0%;
  }}
  .scrubber {{ width: 100%; margin-top: 8px; accent-color: #1B5E3F; cursor: pointer; }}
  .race-legend {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    margin-top: 6px; font-size: 11.5px; color: #475569;
  }}
  .offline-msg {{ padding: 20px; text-align: center; color: #64748B; font-size: 13px; }}
  @keyframes prio-pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(27, 94, 63, 0.45); }}
    70% {{ box-shadow: 0 0 0 10px rgba(27, 94, 63, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(27, 94, 63, 0); }}
  }}
  @keyframes red-stop-pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.6); }}
    70% {{ box-shadow: 0 0 0 13px rgba(220, 38, 38, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }}
  }}
  .prio-badge {{ animation: prio-pulse 1.6s infinite; }}
  .stop-badge {{ animation: red-stop-pulse 0.9s infinite; }}
</style>
</head>
<body>
  <div class="toolbar">
    <div class="controls">
      <button id="btn-play" class="primary">Play</button>
      <button id="btn-reset">Restart</button>
      <button id="btn-fit" title="Zoom to show full corridor">Fit Route</button>
      <button class="speed-btn" data-speed="2">2x</button>
      <button class="speed-btn active-speed" data-speed="5">5x</button>
      <button class="speed-btn" data-speed="10">10x</button>
      <span class="pill pill-scen" id="scen-badge"></span>
    </div>
    <div class="telemetry">
      <span class="clock" id="clock-readout">t = 0.0 s</span>
      <span class="pill pill-prio" id="prio-status">🚑 Priority: Ready</span>
      <span class="pill pill-norm" id="norm-status">🚑 Normal: Ready</span>
    </div>
  </div>
  <div class="compare-strip">
    <div class="mode-card" id="mode-card-norm">NORMAL → Fixed Signals</div>
    <div class="mode-card" id="mode-card-prio">PRIORITY → Signal Preemption</div>
  </div>
  <div class="lane-tracker">
    <div class="lane-row">
      <span style="color:#144830;">🚑 Priority</span>
      <div class="lane-bar" id="bar-prio">
        <div class="lane-fill-prio" id="fill-prio"></div>
        <div class="lane-dot" id="dot-prio" style="background:#1B5E3F;"></div>
      </div>
      <span id="pct-prio" style="text-align:right;color:#144830;">0%</span>
    </div>
    <div class="lane-row">
      <span style="color:#334155;">🚑 Normal</span>
      <div class="lane-bar" id="bar-norm">
        <div class="lane-fill-norm" id="fill-norm"></div>
        <div class="lane-dot" id="dot-norm" style="background:#475569;"></div>
      </div>
      <span id="pct-norm" style="text-align:right;color:#334155;">0%</span>
    </div>
  </div>
  <div id="race-map"></div>
  <input type="range" id="scrubber" class="scrubber" min="0" max="100" step="0.2" value="0" />
  <div class="race-legend">
    <span><b style="color:#1B5E3F;">━━</b> Clear</span>
    <span><b style="color:#B45309;">━━</b> Moderate</span>
    <span><b style="color:#B91C1C;">━━</b> Heavy / Accident</span>
    <span>📍 Start</span>
    <span>🏥 Hospital</span>
    <span><b style="color:#DC2626;">◉</b> Red Signal Stop</span>
    <span><b style="color:#B45309;">●</b> Priority Preempt</span>
    <span><b style="color:#1B5E3F;">●</b> Green Wave</span>
  </div>

<script>
const DATA = {data_json};
const maxT = Math.max(DATA.normal_total, DATA.priority_total, 1);
document.getElementById("scrubber").max = maxT.toFixed(1);
const scenEl = document.getElementById("scen-badge");
if (DATA.scenario_label) {{ scenEl.textContent = DATA.scenario_label; }} else {{ scenEl.style.display = "none"; }}

if (typeof L === "undefined") {{
  document.getElementById("race-map").innerHTML =
    '<div class="offline-msg">Map tiles/Leaflet require an internet connection to animate. Seed #' + DATA.seed + ' totals: Priority ' + DATA.priority_total + 's vs Normal ' + DATA.normal_total + 's.</div>';
}} else {{
  const map = L.map("race-map", {{ zoomControl: true, zoomSnap: 0.25, zoomDelta: 0.5 }});
  L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19
  }}).addTo(map);

  const boundsPts = [...DATA.coords];
  const barPrio = document.getElementById("bar-prio");
  const barNorm = document.getElementById("bar-norm");
  (DATA.signals || []).forEach(s => {{
    [barPrio, barNorm].forEach((bar, idx) => {{
      const tick = document.createElement("div");
      tick.className = "lane-sig-tick" + (idx === 1 && Number(s.norm_wait || 0) > 0 ? " has-red" : "");
      tick.style.left = (s.pct || 0) + "%";
      bar.insertBefore(tick, bar.firstChild);
    }});
  }});

  if (DATA.baseline_coords && DATA.baseline_coords.length > 1) {{
    L.polyline(DATA.baseline_coords, {{
      color: "#334155", weight: 4, opacity: 0.78, dashArray: "7, 7"
    }}).bindTooltip("Free-Flow Path (ML OFF)").addTo(map);
    boundsPts.push(...DATA.baseline_coords);
  }}

  L.polyline(DATA.coords, {{ color: "#FFFFFF", weight: 9, opacity: 0.9 }}).addTo(map);
  if (DATA.segments && DATA.segments.length > 0) {{
    DATA.segments.forEach(seg => {{
      L.polyline(seg.coords, {{ color: seg.color, weight: 5, opacity: 0.95 }})
        .bindTooltip("Segment Delay: +" + seg.delay_s + "s")
        .addTo(map);
    }});
  }} else {{
    L.polyline(DATA.coords, {{ color: "#1B5E3F", weight: 5, opacity: 0.9 }}).addTo(map);
  }}

  if (DATA.accidents && DATA.accidents.length > 0) {{
    DATA.accidents.forEach(acc => {{
      L.polyline(acc.coords, {{
        color: "#B91C1C", weight: 7, opacity: 0.9, dashArray: "7, 5"
      }}).addTo(map);
      L.marker(acc.mid, {{
        icon: L.divIcon({{
          html: '<div style="background:#B91C1C;color:#fff;width:24px;height:24px;border-radius:50%;border:2px solid #fff;display:flex;align-items:center;justify-content:center;font-size:12px;box-shadow:0 1px 4px rgba(15,23,42,0.35);">⚠️</div>',
          className: "",
          iconSize: [24, 24],
          iconAnchor: [12, 12]
        }}),
        zIndexOffset: 300
      }}).bindTooltip("Accident Road " + acc.id + " (+" + acc.delay_s + "s)").addTo(map);
    }});
  }}

  const routeBounds = L.latLngBounds(DATA.coords);
  let lastMapWidth = 0;
  function fitRouteView() {{
    const mapEl = document.getElementById("race-map");
    if (!mapEl || mapEl.clientWidth < 50 || mapEl.clientHeight < 50) return;
    map.invalidateSize(false);
    map.fitBounds(routeBounds, {{ padding: [24, 24], maxZoom: 16.5 }});
  }}
  fitRouteView();

  const mapEl = document.getElementById("race-map");
  if (typeof ResizeObserver !== "undefined" && mapEl) {{
    new ResizeObserver(() => {{
      const w = mapEl.clientWidth;
      if (w >= 50 && lastMapWidth < 50) {{
        fitRouteView();
      }} else if (w >= 50) {{
        map.invalidateSize(false);
      }}
      lastMapWidth = w;
    }}).observe(mapEl);
  }}
  if (typeof IntersectionObserver !== "undefined" && mapEl) {{
    new IntersectionObserver((entries) => {{
      if (entries.some(e => e.isIntersecting)) {{
        setTimeout(fitRouteView, 60);
      }}
    }}, {{ threshold: 0.05 }}).observe(mapEl);
  }}
  window.addEventListener("resize", () => setTimeout(fitRouteView, 80));
  document.getElementById("btn-fit").addEventListener("click", fitRouteView);

  const makePin = (bg, label, extraClass, anchorX, anchorY) => L.divIcon({{
    html: '<div class="pin-pill ' + (extraClass || "") + '" style="background:' + bg + ';color:#fff;padding:3px 9px;border-radius:999px;border:2px solid #fff;font-size:11px;font-weight:700;white-space:nowrap;display:inline-flex;align-items:center;gap:4px;box-shadow:0 2px 6px rgba(15,23,42,0.35);">' + label + '</div>',
    className: "",
    iconSize: [124, 26],
    iconAnchor: [anchorX, anchorY]
  }});

  L.marker(DATA.coords[0], {{
    icon: L.divIcon({{
      html: '<div style="background:#0F172A;color:#fff;width:28px;height:28px;border-radius:50%;border:2px solid #fff;display:flex;align-items:center;justify-content:center;font-size:14px;box-shadow:0 2px 6px rgba(15,23,42,0.35);">📍</div>',
      className: "",
      iconSize: [28, 28],
      iconAnchor: [14, 14]
    }}),
    zIndexOffset: 200
  }}).bindTooltip("Ambulance Start").addTo(map);

  L.marker(DATA.coords[DATA.coords.length - 1], {{
    icon: L.divIcon({{
      html: '<div style="background:#B91C1C;color:#fff;width:32px;height:32px;border-radius:50%;border:2.5px solid #fff;display:flex;align-items:center;justify-content:center;font-size:16px;box-shadow:0 2px 6px rgba(15,23,42,0.35);">🏥</div>',
      className: "",
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    }}),
    zIndexOffset: 200
  }}).bindTooltip("Hospital Destination").addTo(map);

  const sigMarkers = DATA.signals.map(s => {{
    const halo = L.circleMarker([s.lat, s.lon], {{
      radius: 0, color: "#EF4444", weight: 2.5, fillColor: "#FCA5A5", fillOpacity: 0.45, opacity: 0
    }}).addTo(map);
    const hasRedStop = Number(s.norm_wait || 0) > 0;
    const m = L.circleMarker([s.lat, s.lon], {{
      radius: hasRedStop ? 8 : 7,
      color: hasRedStop ? "#FCA5A5" : "#FFFFFF",
      weight: 2,
      fillColor: "#64748B",
      fillOpacity: 0.95
    }}).addTo(map);
    m.bindTooltip("Signal " + s.id + (hasRedStop ? " (Normal Red Wait: " + s.norm_wait + "s)" : " (Green on arrival)"));
    const stopCallout = L.tooltip({{
      permanent: true,
      direction: "bottom",
      offset: [0, 14],
      className: "red-stop-callout"
    }});
    return {{ info: s, marker: m, halo: halo, stopCallout: stopCallout, calloutShown: false }};
  }});

  const prioDot = L.circleMarker(DATA.coords[0], {{
    radius: 9, color: "#FFFFFF", weight: 2.5, fillColor: "#1B5E3F", fillOpacity: 1
  }}).addTo(map);
  const normDot = L.circleMarker(DATA.coords[0], {{
    radius: 8, color: "#FFFFFF", weight: 2.5, fillColor: "#475569", fillOpacity: 1
  }}).addTo(map);

  const normMarker = L.marker(DATA.coords[0], {{ icon: makePin("#475569", "🚑 Normal", "", 106, 28), zIndexOffset: 650 }}).addTo(map);
  const prioMarker = L.marker(DATA.coords[0], {{ icon: makePin("#1B5E3F", "🚑 Priority", "prio-badge", -14, 28), zIndexOffset: 700 }}).addTo(map);

  function samplePosition(steps, t, isPriority) {{
    if (t <= 0) return {{ lat: steps[0].lat, lon: steps[0].lon, pct: 0, state: "Starting", waiting: false, crossing: false, rem: 0 }};
    const last = steps[steps.length - 1];
    if (t >= last.t_dep) return {{ lat: last.lat, lon: last.lon, pct: 100, state: "Arrived (" + last.t_dep + "s)", waiting: false, crossing: false, rem: 0 }};
    for (let i = 0; i < steps.length; i++) {{
      const cur = steps[i];
      if (t >= cur.t_arr && t <= cur.t_dep) {{
        const rem = Math.max(0, cur.t_dep - t);
        const isWaiting = !isPriority && cur.wait > 0;
        const label = isPriority
          ? (cur.wait > 0 ? "Preempting (" + Math.ceil(rem) + "s)" : "Priority Green")
          : (cur.wait > 0 ? "RED STOP (" + Math.ceil(rem) + "s left)" : "Crossing Signal");
        return {{
          lat: cur.lat,
          lon: cur.lon,
          pct: cur.pct || 0,
          state: label,
          waiting: isWaiting,
          crossing: !isWaiting,
          rem: rem
        }};
      }}
      if (i + 1 < steps.length) {{
        const nxt = steps[i + 1];
        if (t > cur.t_dep && t < nxt.t_arr) {{
          const frac = (t - cur.t_dep) / Math.max(0.001, nxt.t_arr - cur.t_dep);
          const p0 = cur.pct || 0;
          const p1 = nxt.pct || 0;
          return {{
            lat: cur.lat + (nxt.lat - cur.lat) * frac,
            lon: cur.lon + (nxt.lon - cur.lon) * frac,
            pct: p0 + (p1 - p0) * frac,
            state: "En Route",
            waiting: false,
            crossing: false,
            rem: 0
          }};
        }}
      }}
    }}
    return {{ lat: last.lat, lon: last.lon, pct: 100, state: "Arrived", waiting: false, crossing: false, rem: 0 }};
  }}

  let simT = 0;
  let speed = 5;
  let playing = false;
  let lastFrame = null;

  function renderFrame(t) {{
    simT = Math.max(0, Math.min(maxT, t));
    const p = samplePosition(DATA.priority_steps, simT, true);
    const n = samplePosition(DATA.normal_steps, simT, false);
    prioDot.setLatLng([p.lat, p.lon]);
    normDot.setLatLng([n.lat, n.lon]);
    prioMarker.setLatLng([p.lat, p.lon]);
    normMarker.setLatLng([n.lat, n.lon]);

    normDot.setStyle({{ fillColor: n.waiting ? "#DC2626" : "#475569" }});

    document.getElementById("fill-prio").style.width = p.pct.toFixed(1) + "%";
    document.getElementById("dot-prio").style.left = p.pct.toFixed(1) + "%";
    document.getElementById("pct-prio").textContent = Math.round(p.pct) + "%";

    const fillNorm = document.getElementById("fill-norm");
    const dotNorm = document.getElementById("dot-norm");
    fillNorm.style.width = n.pct.toFixed(1) + "%";
    dotNorm.style.left = n.pct.toFixed(1) + "%";
    fillNorm.className = "lane-fill-norm" + (n.waiting ? " stopped" : "");
    dotNorm.style.background = n.waiting ? "#DC2626" : "#475569";
    document.getElementById("pct-norm").textContent = Math.round(n.pct) + "%";

    const normEl = normMarker.getElement();
    const normBadge = normEl ? normEl.querySelector(".pin-pill") : null;
    if (normBadge) {{
      if (n.waiting) {{
        normBadge.style.background = "#DC2626";
        normBadge.classList.add("stop-badge");
        normBadge.textContent = "🛑 Wait " + Math.ceil(n.rem) + "s";
      }} else {{
        normBadge.style.background = "#475569";
        normBadge.classList.remove("stop-badge");
        normBadge.textContent = "🚑 Normal";
      }}
    }}

    const prioEl = prioMarker.getElement();
    const prioBadge = prioEl ? prioEl.querySelector(".pin-pill") : null;
    let prioPreempting = false;
    sigMarkers.forEach(({{ info }}) => {{
      if (simT >= info.prio_arr && simT <= info.prio_end) prioPreempting = true;
    }});
    if (prioBadge) {{
      prioBadge.textContent = prioPreempting ? "⚡ Priority Green" : "🚑 Priority";
    }}

    const pulseRadius = 18 + 5 * Math.abs(Math.sin(simT * 2.5));
    sigMarkers.forEach((item) => {{
      const {{ info, marker, halo, stopCallout }} = item;
      const isNormRed = info.norm_wait > 0 && simT >= info.norm_arr && simT < info.norm_dep;
      const isPrioTrans = simT >= info.prio_arr && simT < info.prio_green;
      const isPrioGreen = simT >= info.prio_green && simT <= info.prio_end;
      const hasRedStop = Number(info.norm_wait || 0) > 0;

      if (isNormRed) {{
        halo.setStyle({{ radius: pulseRadius, opacity: 0.92, fillOpacity: 0.38 }});
        const remRed = Math.max(0, info.norm_dep - simT);
        stopCallout.setLatLng([info.lat, info.lon]).setContent("🛑 RED STOP · " + Math.ceil(remRed) + "s");
        if (!item.calloutShown) {{
          stopCallout.addTo(map);
          item.calloutShown = true;
        }}
      }} else {{
        halo.setStyle({{ radius: 0, opacity: 0, fillOpacity: 0 }});
        if (item.calloutShown) {{
          map.removeLayer(stopCallout);
          item.calloutShown = false;
        }}
      }}

      if (isNormRed) {{
        marker.setStyle({{ fillColor: "#DC2626", color: "#FFFFFF", radius: 13 }});
      }} else if (isPrioTrans) {{
        marker.setStyle({{ fillColor: "#B45309", color: "#FFFFFF", radius: 10 }});
      }} else if (isPrioGreen) {{
        marker.setStyle({{ fillColor: "#1B5E3F", color: "#FFFFFF", radius: 11 }});
      }} else {{
        marker.setStyle({{
          fillColor: "#64748B",
          color: hasRedStop ? "#FCA5A5" : "#FFFFFF",
          radius: hasRedStop ? 8 : 7
        }});
      }}
    }});

    const normCard = document.getElementById("mode-card-norm");
    const prioCard = document.getElementById("mode-card-prio");
    if (n.waiting) {{
      normCard.className = "mode-card mode-card-norm-red";
      normCard.textContent = "NORMAL → 🛑 RED SIGNAL · STOPPED (" + Math.ceil(n.rem) + "s)";
    }} else {{
      normCard.className = "mode-card";
      normCard.textContent = "NORMAL → " + n.state;
    }}
    if (prioPreempting) {{
      prioCard.className = "mode-card mode-card-prio-active";
      prioCard.textContent = "PRIORITY → ⚡ SIGNAL PRIORITY · CROSSING";
    }} else {{
      prioCard.className = "mode-card";
      prioCard.textContent = "PRIORITY → " + p.state;
    }}

    document.getElementById("clock-readout").textContent = "t = " + simT.toFixed(1) + " s (Seed #" + DATA.seed + ")";
    document.getElementById("prio-status").textContent = (prioPreempting ? "⚡ Priority: " : "🚑 Priority: ") + p.state;
    document.getElementById("norm-status").textContent = (n.waiting ? "🛑 Normal: " : "🚑 Normal: ") + n.state;
    document.getElementById("scrubber").value = simT.toFixed(1);
  }}

  function tick(ts) {{
    if (!playing) {{ lastFrame = null; return; }}
    if (lastFrame !== null) {{
      const dt = (ts - lastFrame) / 1000.0;
      simT += dt * speed;
      if (simT >= maxT) {{
        renderFrame(maxT);
        playing = false;
        document.getElementById("btn-play").textContent = "Play";
        return;
      }}
      renderFrame(simT);
    }}
    lastFrame = ts;
    requestAnimationFrame(tick);
  }}

  document.getElementById("btn-play").addEventListener("click", () => {{
    if (simT >= maxT) simT = 0;
    playing = !playing;
    document.getElementById("btn-play").textContent = playing ? "Pause" : "Play";
    if (playing) requestAnimationFrame(tick);
  }});

  document.getElementById("btn-reset").addEventListener("click", () => {{
    playing = false;
    document.getElementById("btn-play").textContent = "Play";
    fitRouteView();
    renderFrame(0);
  }});

  document.querySelectorAll(".speed-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      speed = Number(btn.dataset.speed);
      document.querySelectorAll(".speed-btn").forEach(b => b.classList.remove("active-speed"));
      btn.classList.add("active-speed");
    }});
  }});

  document.getElementById("scrubber").addEventListener("input", (e) => {{
    playing = false;
    document.getElementById("btn-play").textContent = "Play";
    renderFrame(Number(e.target.value));
  }});

  renderFrame(0);
}}
</script>
</body>
</html>"""


# ---------------- CHARTS (EDITORIAL LIGHT THEME) ----------------

def _configure_editorial_chart(chart):
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor="#475569",
            titleColor="#0F172A",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0F172A",
            labelFontSize=11,
        )
    )


def build_mode_breakdown_chart(runs, road_time_s):
    """Stacked Altair bar chart showing Road Travel Time vs Signal Delay."""
    n_wait = average_metric(runs, "normal", "wait_time_s")
    p_trans = average_metric(runs, "priority", "priority_time_s")
    road_r = round(road_time_s, 1)

    df = pd.DataFrame([
        {"Mode": "Normal Signals", "Component": "Road Travel Time", "Seconds": road_r},
        {"Mode": "Normal Signals", "Component": "Signal Wait / Transition", "Seconds": n_wait},
        {"Mode": "Priority Corridor", "Component": "Road Travel Time", "Seconds": road_r},
        {"Mode": "Priority Corridor", "Component": "Signal Wait / Transition", "Seconds": p_trans},
    ])

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=56)
        .encode(
            x=alt.X("Mode:N", sort=["Normal Signals", "Priority Corridor"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Seconds:Q", title="Time (seconds)"),
            color=alt.Color(
                "Component:N",
                scale=alt.Scale(
                    domain=["Road Travel Time", "Signal Wait / Transition"],
                    range=[PRIMARY_GREEN, AMBER_WARN],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Mode", "Component", "Seconds"],
        )
        .properties(height=275)
    )
    return _configure_editorial_chart(chart)


def build_scenario_comparison_chart(data, value_col, y_title):
    """Grouped Altair chart preserving chronological scenario order."""
    ordered_combos = [
        f"{trip_label.split(' · ')[0]} · {format_scenario_label(sc_name)}"
        for trip_label in dict.fromkeys(data["Trip"])
        for sc_name in SCENARIO_ORDER
    ]

    chart_df = data.copy()
    chart_df["Combination"] = chart_df.apply(
        lambda row: f"{row['Trip'].split(' · ')[0]} · {format_scenario_label(row['Scenario'])}",
        axis=1,
    )
    chart_df["Routing"] = chart_df["ML Routing"].map({"Disabled": "ML OFF", "Enabled": "ML ON"})

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Combination:N", sort=ordered_combos, title=None, axis=alt.Axis(labelAngle=-28)),
            xOffset="Routing:N",
            y=alt.Y(f"{value_col}:Q", title=y_title),
            color=alt.Color(
                "Routing:N",
                scale=alt.Scale(domain=["ML OFF", "ML ON"], range=["#94A3B8", PRIMARY_GREEN]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Trip", "Scenario", "Routing", value_col, "Route Changed"],
        )
        .properties(height=320)
    )
    return _configure_editorial_chart(chart)


# ---------------- PAGE RENDERERS ----------------

def render_overview_page():
    mast_left, mast_right = st.columns([1.45, 1])

    with mast_left:
        st.markdown(
            '<div class="masthead">'
            '<div class="masthead-eyebrow">Koramangala Dispatch Network · Bengaluru</div>'
            '<h1 class="masthead-title">Emergency Corridor &amp; Signal Preemption</h1>'
            '<p class="masthead-sub">'
            'Predicts segment-level congestion with Random Forest, avoids accident blockages via Dijkstra routing, '
            'and models green-wave traffic signal preemption across real OpenStreetMap geometry.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )

    with mast_right:
        r1c1, r1c2 = st.columns(2)
        r1c1.metric("Road Junctions", f"{G.number_of_nodes():,}")
        r1c2.metric("Directed Edges", f"{G.number_of_edges():,}")
        r2c1, r2c2 = st.columns(2)
        r2c1.metric("Traffic Signals", f"{len(signal_nodes)}")
        r2c2.metric("Scenarios", len(SCENARIOS))

    # Asymmetric Bento Grid: Map (1.55fr) | Pipeline & Reference Tables (1fr)
    bento_left, bento_right = st.columns([1.55, 1])

    with bento_left:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Network Topology</div>', unsafe_allow_html=True)
            st.subheader("Koramangala Emergency Corridors")
            selected_corridor = st.radio(
                "Map Focus",
                ["All Corridors", *list(TRIPS.keys())],
                horizontal=True,
                format_func=lambda name: "All (3)" if name == "All Corridors" else name.split(" · ")[0],
                label_visibility="collapsed",
                key="overview_corridor_filter",
            )
            st_folium(
                create_overview_map(selected_corridor),
                height=445,
                use_container_width=True,
                returned_objects=[],
                key=f"overview_map_{selected_corridor}",
            )
            ov_legend = (
                f'<div class="legend-bar">'
                f'<span class="legend-item"><b style="color:{PRIMARY_GREEN};">━━</b> 🚑1 → 🏥H1</span>'
                f'<span class="legend-item"><b style="color:{COBALT_ALT};">━━</b> 🚑2 → 🏥H2</span>'
                f'<span class="legend-item"><b style="color:{AMBER_WARN};">━━</b> 🚑3 → 🏥H3</span>'
                f'<span class="legend-item"><b style="color:{AMBER_WARN};">●</b> OSM Signal</span>'
                f'<span class="legend-item"><b style="color:{COBALT_ALT};">●</b> Sim Signal</span>'
                f'<span class="legend-item"><b style="color:{CRIMSON_ALERT};">╌╌</b> Accident Road</span>'
                f'</div>'
            )
            st.markdown(ov_legend, unsafe_allow_html=True)

    with bento_right:
        st.markdown('<div class="section-kicker">Architecture</div>', unsafe_allow_html=True)
        st.subheader("Dispatch Pipeline")
        workflow = [
            ("01", "Traffic Matrix", "94,530 synthetic observations across peak, off-peak, night, and incident regimes."),
            ("02", "ML Delay Estimator", "Random Forest predicts segment delay from VC ratio, road class, and incidents."),
            ("03", "Diversified Routing", "Finds distinct emergency corridors and detours around active road blockages."),
            ("04", "Signal Preemption", "Switches red phases to priority green within 5 s, logging crossing and recovery."),
            ("05", "Monte Carlo Benchmark", f"Evaluates {N_RUNS} signal-offset seeds per mode to quantify travel time saved."),
        ]
        for number, title, description in workflow:
            st.markdown(
                f'<div class="pipeline-row">'
                f'<span class="pipeline-idx">{number}</span>'
                f'<div><div class="pipeline-title">{title}</div>'
                f'<div class="pipeline-desc">{description}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        tab_corridors, tab_scenarios = st.tabs(["Corridors", "Scenarios"])
        with tab_corridors:
            trip_rows = []
            for name, (src, dst) in TRIPS.items():
                base_r = compute_route(src, dst, G=G)
                trip_rows.append({
                    "Corridor": name,
                    "Dist (km)": round(get_route_distance_km(base_r), 2),
                    "Signals": len(get_route_signals(base_r)),
                })
            st.dataframe(pd.DataFrame(trip_rows), width="stretch", hide_index=True)

        with tab_scenarios:
            scenario_table = pd.DataFrame([
                {
                    "Scenario": format_scenario_label(name),
                    "Slot": item["time_slot"],
                    "Accident": "Yes" if item.get("accident") else "No",
                    "Blocked": len(item.get("affected_segments", [])),
                }
                for name, item in SCENARIOS.items()
            ])
            st.dataframe(scenario_table, width="stretch", hide_index=True)

    st.caption(
        "Scope note: LifeLane is a simulation-based dispatch prototype on Koramangala OSM geometry (12.93°N, 77.62°E); "
        "it does not actuate live roadside hardware."
    )


def render_simulation_results(payload):
    """Render asymmetric simulation results from persisted session state."""
    evaluated = payload["evaluated"]
    comparison_df = payload["comparison_df"]
    baseline_actual = payload["baseline_actual"]
    scenario_delays = payload["scenario_delays"]
    eval_scenario = payload["eval_scenario"]
    runs = payload["runs"]
    use_ml = payload["use_ml"]
    recommended = evaluated[0]["sim_route"]

    rerouted = use_ml and baseline_actual["path"] != recommended["path"]
    if rerouted:
        ml_saved_road = baseline_actual["total_cost_s"] - recommended["total_cost_s"]
        st.success(
            f"AI Rerouting Activated: Bypassed congested/accident segments on the free-flow path, "
            f"saving {ml_saved_road:.1f} s in road travel time before signal preemption."
        )
    elif eval_scenario.get("accident") and not use_ml:
        st.warning(
            "ML Traffic Prediction is OFF: Router picked the naive free-flow shortest path, "
            "driving directly through active accident delays."
        )

    n_time = average_metric(runs, "normal", "journey_time_s")
    p_time = average_metric(runs, "priority", "journey_time_s")
    n_wait = average_metric(runs, "normal", "wait_time_s")
    p_trans = average_metric(runs, "priority", "priority_time_s")
    n_red = average_metric(runs, "normal", "red_stops")
    p_red = average_metric(runs, "priority", "red_stops")
    saved_s = round(n_time - p_time, 1)
    saved_pct = (100.0 * saved_s / n_time) if n_time else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Normal Journey", f"{n_time:.1f} s", f"{len(recommended['segments'])} segments", delta_color="off")
    c2.metric("Priority Journey", f"{p_time:.1f} s", f"-{saved_s:.1f} s (-{saved_pct:.1f}%)", delta_color="inverse")
    c3.metric("Signal Delay Cut", f"{max(0.0, n_wait - p_trans):.1f} s", f"{n_wait:.1f}s → {p_trans:.1f}s", delta_color="off")
    c4.metric("Red Stops Avoided", f"{n_red - p_red:.1f}", f"{n_red:.1f} → {p_red:.1f} stops", delta_color="off")

    # Asymmetric Bento: Map (1.45fr) | Breakdown Chart + Mode Summary (1fr)
    junction_summary = build_junction_summary(runs, recommended)
    bento_map, bento_stats = st.columns([1.45, 1])

    with bento_map:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Spatial Corridor View</div>', unsafe_allow_html=True)
            st.subheader("Ambulance Route & Signal Preemption Map")
            tab_static, tab_race = st.tabs(["Spatial Corridor Map", "Animated Race Playback"])

            with tab_static:
                route_map = create_corridor_map(
                    evaluated_routes=evaluated,
                    eval_scenario=eval_scenario,
                    scenario_delays=scenario_delays,
                    use_ml=use_ml,
                    baseline_route=baseline_actual,
                    junction_summary_df=junction_summary,
                )
                st_folium(
                    route_map,
                    height=485,
                    use_container_width=True,
                    returned_objects=[],
                    key="corridor_map",
                )

                legend_items = [
                    f'<span class="legend-item"><b style="color:{PRIMARY_GREEN};">━━</b> Clear (&lt;1.5s)</span>',
                    f'<span class="legend-item"><b style="color:{AMBER_WARN};">━━</b> Moderate (1.5–5s)</span>',
                    f'<span class="legend-item"><b style="color:{CRIMSON_ALERT};">━━</b> Heavy / Accident</span>',
                    f'<span class="legend-item"><b style="color:{COBALT_ALT};">╌╌</b> Alt 2</span>',
                    f'<span class="legend-item"><b style="color:{SLATE_MUTED};">···</b> Alt 3</span>',
                ]
                if rerouted:
                    legend_items.append('<span class="legend-item"><b style="color:#334155;">╌╌</b> Free-Flow Baseline</span>')
                legend_items.extend([
                    '<span class="legend-item">🚦 Signal</span>',
                    '<span class="legend-item">⚠️ Accident</span>',
                ])
                st.markdown(f'<div class="legend-bar">{"".join(legend_items)}</div>', unsafe_allow_html=True)

            with tab_race:
                rep_seed = pick_representative_seed(runs)
                scen_badge = f"{format_scenario_label(eval_scenario['name'])} · ML {'ON' if use_ml else 'OFF'}"
                st.caption(
                    f"Side-by-side replay on Seed #{rep_seed}: 🚑 Priority (green) vs 🚑 Normal (slate), "
                    "segment congestion colors, 🏥 Hospital destination, and live Red/Amber/Green signal states."
                )
                timeline = build_race_timeline(
                    recommended,
                    runs,
                    rep_seed,
                    eval_scenario=eval_scenario,
                    scenario_delays=scenario_delays,
                    baseline_route=baseline_actual,
                    use_ml=use_ml,
                    scenario_label=scen_badge,
                )
                st.iframe(build_race_playback_html(timeline), height=640)

    with bento_stats:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Travel Decomposition</div>', unsafe_allow_html=True)
            st.subheader("Journey Time Breakdown")
            st.altair_chart(build_mode_breakdown_chart(runs, recommended["total_cost_s"]), width="stretch")

        with st.container(border=True):
            st.markdown('<div class="section-kicker">Summary Table</div>', unsafe_allow_html=True)
            st.subheader("Mode Comparison")
            summary = make_summary(runs)
            cross_hold = average_metric(runs, "priority", "cross_traffic_delay_s")
            st.dataframe(summary, width="stretch", hide_index=True)
            st.caption(
                f"Preemption Tradeoff: Saved {saved_s:.1f} s for the ambulance while holding cross-street "
                f"traffic an average of {cross_hold:.1f} s across interrupted signals."
            )
            st.download_button(
                "Download Simulation CSV",
                summary.to_csv(index=False),
                file_name="lifelane_simulation_results.csv",
                mime="text/csv",
            )

    tab_alts, tab_signals, tab_timeline = st.tabs([
        "Alternative Corridors",
        "Per-Junction Signal Impact",
        "Seed Event Timeline",
    ])

    with tab_alts:
        st.caption(f"Distinct corridors ranked by average priority journey time across {N_RUNS} simulation seeds.")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

    with tab_signals:
        if not junction_summary.empty:
            st.dataframe(junction_summary, width="stretch", hide_index=True)
        else:
            st.info("No signalized junctions lie on this corridor.")

    with tab_timeline:
        default_seed = pick_representative_seed(runs)
        selected_seed = st.selectbox(
            "Simulation Seed (defaults to a representative run with red-signal encounters)",
            options=list(range(N_RUNS)),
            index=default_seed,
            key=f"seed_select_{payload.get('run_id', 0)}",
            format_func=lambda s: (
                f"Seed {s} — Normal: {runs['normal'][s]['journey_time_s']}s "
                f"({runs['normal'][s]['red_stops']} red stops) | "
                f"Priority: {runs['priority'][s]['journey_time_s']}s"
            ),
        )
        ev1, ev2 = st.columns(2)
        with ev1:
            st.caption("Normal Signal Events")
            n_ev = runs["normal"][selected_seed]["events"]
            st.dataframe(
                pd.DataFrame(n_ev) if n_ev else pd.DataFrame({"Info": ["No signal encounters in this run"]}),
                width="stretch",
                hide_index=True,
            )
        with ev2:
            st.caption("Priority Preemption Events")
            p_ev = runs["priority"][selected_seed]["events"]
            st.dataframe(
                pd.DataFrame(p_ev) if p_ev else pd.DataFrame({"Info": ["No signal encounters in this run"]}),
                width="stretch",
                hide_index=True,
            )


def render_simulation_page(use_ml):
    st.markdown('<div class="section-kicker">Interactive Dispatch Simulator</div>', unsafe_allow_html=True)
    st.title("Emergency Simulation")
    st.caption("Configure a corridor and traffic scenario to evaluate ML congestion avoidance and signal preemption.")

    if not reachable_nodes:
        st.error("No reachable junctions found in road graph.")
        return

    with st.container(border=True):
        mode_col, sc_col = st.columns([1, 1])
        with mode_col:
            corridor_mode = st.radio(
                "Corridor Selection",
                ["Preset Corridors", "Custom Junctions"],
                horizontal=True,
            )
        with sc_col:
            scenario_name = st.selectbox(
                "Traffic Scenario",
                SCENARIO_ORDER,
                format_func=format_scenario_label,
            )

        if corridor_mode == "Preset Corridors":
            trip_name = st.selectbox("Ambulance Corridor", list(TRIPS))
            source, hospital = TRIPS[trip_name]
        else:
            c_src, c_dst = st.columns(2)
            with c_src:
                source = st.selectbox("Source Junction (Koramangala)", reachable_nodes, index=0)
            with c_dst:
                default_dst_idx = min(len(reachable_nodes) - 1, 250)
                hospital = st.selectbox("Hospital Junction", reachable_nodes, index=default_dst_idx)

        default_affected = [str(s) for s in SCENARIOS[scenario_name].get("affected_segments", [])]
        candidate_segments = list(dict.fromkeys(default_affected))
        if source != hospital and source in G and hospital in G:
            try:
                preview_route = compute_route(source, hospital, G=G)
                for seg in preview_route["segments"]:
                    if str(seg) not in candidate_segments:
                        candidate_segments.append(str(seg))
            except (NoPath, ValueError):
                pass

        with st.expander("Simulate Custom Road Blockage / Accident Segments (Optional)", expanded=bool(default_affected)):
            selected_affected = st.multiselect(
                "Blocked / Accident-Affected Segments",
                options=candidate_segments,
                default=default_affected,
                key=f"blocked_segs_{scenario_name}_{source}_{hospital}",
                help="Pre-populated for the accident scenario, or pick any segment along the corridor to test live AI rerouting.",
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Source Junction", source)
        m2.metric("Hospital Junction", hospital)
        m3.metric("ML Routing", "Enabled" if use_ml else "Disabled")

        run_clicked = st.button("Calculate Route & Run Simulation", type="primary")

    current_key = (source, hospital, scenario_name, use_ml, tuple(sorted(selected_affected)))

    if run_clicked:
        if source == hospital:
            st.error("Source and hospital junctions must be different.")
        else:
            try:
                with st.spinner("Computing diverse corridors and running 30-seed signal simulations..."):
                    eval_scenario = build_eval_scenario(scenario_name, custom_affected=selected_affected)
                    evaluated, comparison_df, baseline_actual, scenario_delays = compare_alternative_routes(
                        source,
                        hospital,
                        eval_scenario,
                        use_ml,
                    )
                    runs = simulate_route(evaluated[0]["sim_route"])

                next_run_id = st.session_state.get("lifelane_sim_run_id", 0) + 1
                st.session_state["lifelane_sim_run_id"] = next_run_id
                st.session_state["lifelane_sim_result"] = {
                    "run_id": next_run_id,
                    "key": current_key,
                    "evaluated": evaluated,
                    "comparison_df": comparison_df,
                    "baseline_actual": baseline_actual,
                    "scenario_delays": scenario_delays,
                    "eval_scenario": eval_scenario,
                    "runs": runs,
                    "use_ml": use_ml,
                }
            except (NoPath, ValueError) as error:
                st.error(f"Simulation could not run for this selection: {error}")

    if "lifelane_sim_result" in st.session_state:
        payload = st.session_state["lifelane_sim_result"]
        if payload["key"] != current_key:
            st.info("Inputs changed since the last run — click **Calculate Route & Run Simulation** to refresh.")
        render_simulation_results(payload)


def render_analytics_page():
    st.markdown('<div class="section-kicker">Full Benchmark Suite</div>', unsafe_allow_html=True)
    st.title("ML vs Baseline Analytics")
    st.caption(
        "Apples-to-apples evaluation: both Free-Flow Routing (ML OFF) and Delay-Aware Routing (ML ON) "
        "are simulated under identical ground-truth scenario traffic and localized accident delays."
    )

    total_evals = len(TRIPS) * len(SCENARIO_ORDER) * 2
    with st.container(border=True):
        info_col, btn_col = st.columns([2, 1])
        with info_col:
            st.markdown(
                f"**Scope:** {total_evals} route evaluations across {len(TRIPS)} corridors × "
                f"{len(SCENARIO_ORDER)} scenarios × {N_RUNS} signal seeds ({total_evals * N_RUNS * 2:,} total runs)."
            )
        with btn_col:
            run_bench = st.button("Run Complete ML & Priority Benchmark", type="primary")

    if run_bench:
        all_results = []
        progress = st.progress(0)
        status = st.empty()
        completed = 0

        try:
            for scenario_name in SCENARIO_ORDER:
                eval_scenario = build_eval_scenario(scenario_name)
                scenario_delays = get_scenario_delays(eval_scenario)

                for trip_name, (source, hospital) in TRIPS.items():
                    freeflow_route = compute_route(source, hospital, G=G)
                    ml_route = compute_route(
                        source,
                        hospital,
                        scenario=eval_scenario,
                        delay_fn=delay_fn,
                        G=G,
                    )
                    route_changed = freeflow_route["path"] != ml_route["path"]

                    for ml_enabled, chosen_route in [(False, freeflow_route), (True, ml_route)]:
                        ml_label = "Enabled" if ml_enabled else "Disabled"
                        status.write(f"Evaluating: ML {ml_label} | {trip_name} | {format_scenario_label(scenario_name)}")

                        sim_route = chosen_route if ml_enabled else evaluate_route_under_delays(chosen_route, scenario_delays)
                        runs = simulate_route(sim_route)

                        n_time = average_metric(runs, "normal", "journey_time_s")
                        p_time = average_metric(runs, "priority", "journey_time_s")
                        n_wait = average_metric(runs, "normal", "wait_time_s")
                        p_trans = average_metric(runs, "priority", "priority_time_s")
                        n_red = average_metric(runs, "normal", "red_stops")
                        p_red = average_metric(runs, "priority", "red_stops")

                        all_results.append({
                            "Trip": trip_name,
                            "Scenario": scenario_name,
                            "ML Routing": ml_label,
                            "Route Changed": "Yes" if route_changed else "No",
                            "Actual Road Cost (s)": round(sim_route["total_cost_s"], 2),
                            "Road Segments": len(chosen_route["segments"]),
                            "Normal Journey (s)": n_time,
                            "Priority Journey (s)": p_time,
                            "Signal Time Saved (s)": round(n_time - p_time, 1),
                            "Normal Wait (s)": n_wait,
                            "Priority Transition (s)": p_trans,
                            "Normal Red Stops": n_red,
                            "Priority Red Stops": p_red,
                        })

                        completed += 1
                        progress.progress(completed / total_evals)

            st.session_state["lifelane_ml_analytics"] = pd.DataFrame(all_results)
            status.success("Fair ML OFF vs ML ON benchmark completed successfully.")
        except (NoPath, ValueError) as error:
            status.empty()
            st.error(f"Benchmark failed: {error}")

    if "lifelane_ml_analytics" in st.session_state:
        data = st.session_state["lifelane_ml_analytics"]
        off_df = data[data["ML Routing"] == "Disabled"].set_index(["Trip", "Scenario"])
        on_df = data[data["ML Routing"] == "Enabled"].set_index(["Trip", "Scenario"])
        ml_road_savings = off_df["Actual Road Cost (s)"] - on_df["Actual Road Cost (s)"]
        avg_signal_saved = float(on_df["Signal Time Saved (s)"].mean())

        accident_scenarios = [name for name, item in SCENARIOS.items() if item.get("accident")]
        if accident_scenarios:
            acc_mask = on_df.index.get_level_values("Scenario").isin(accident_scenarios)
            acc_rows = on_df[acc_mask]
            acc_reroutes = int((acc_rows["Route Changed"] == "Yes").sum())
            acc_total = len(acc_rows)
            acc_ml_saved = float(ml_road_savings[acc_mask].mean())
        else:
            acc_reroutes = int((on_df["Route Changed"] == "Yes").sum())
            acc_total = len(on_df)
            acc_ml_saved = float(ml_road_savings.mean())

        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Accident Reroutes (ML ON)",
            f"{acc_reroutes} / {acc_total} Runs",
            "100% bypassed accident" if acc_total and acc_reroutes == acc_total else None,
            delta_color="normal",
        )
        k2.metric(
            "Avg ML Savings in Accident",
            f"{acc_ml_saved:.1f} s",
            f"-{acc_ml_saved:.1f} s road time vs ML OFF" if acc_ml_saved >= 0 else f"+{abs(acc_ml_saved):.1f} s",
            delta_color="inverse",
        )
        k3.metric(
            "Avg Signal Priority Savings",
            f"{avg_signal_saved:.1f} s",
            "across all trips & scenarios",
            delta_color="off",
        )

        c_left, c_right = st.columns([1.45, 1])
        with c_left:
            with st.container(border=True):
                st.markdown('<div class="section-kicker">Chronological Scenario Comparison</div>', unsafe_allow_html=True)
                st.subheader("Actual Road Travel Cost: ML OFF vs ML ON")
                st.altair_chart(
                    build_scenario_comparison_chart(data, "Actual Road Cost (s)", "Road Travel Cost (s)"),
                    width="stretch",
                )
        with c_right:
            with st.container(border=True):
                st.markdown('<div class="section-kicker">Aggregate Means</div>', unsafe_allow_html=True)
                st.subheader("Overall Summary")
                summary_df = (
                    data.groupby("ML Routing")[["Actual Road Cost (s)", "Normal Journey (s)", "Priority Journey (s)", "Signal Time Saved (s)"]]
                    .mean()
                    .round(2)
                )
                st.dataframe(summary_df, width="stretch")

        with st.container(border=True):
            st.markdown('<div class="section-kicker">End-to-End Priority Comparison</div>', unsafe_allow_html=True)
            st.subheader("Priority Journey Time: ML OFF vs ML ON")
            st.altair_chart(
                build_scenario_comparison_chart(data, "Priority Journey (s)", "Priority Journey Time (s)"),
                width="stretch",
            )

        with st.expander("Detailed Evaluation Table & CSV Export"):
            st.dataframe(data, width="stretch", hide_index=True)
            st.download_button(
                "Download Complete ML Comparison CSV",
                data.to_csv(index=False),
                file_name="lifelane_ml_comparison.csv",
                mime="text/csv",
            )


def render_ml_insights_page():
    st.markdown('<div class="section-kicker">Model Validation &amp; Feature Attribution</div>', unsafe_allow_html=True)
    st.title("ML Model & Data Insights")
    st.caption("Temporal holdout metrics (Day 5), leakage prevention checks, and Random Forest feature attribution.")

    metrics_path = Path("outputs/model_metrics.csv")
    imp_path = Path("outputs/feature_importance.csv")

    bento_left, bento_right = st.columns([1, 1.35])

    with bento_left:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Day 5 Temporal Holdout</div>', unsafe_allow_html=True)
            st.subheader("Model Comparison")
            if metrics_path.exists():
                metrics_df = pd.read_csv(metrics_path)
                for _, row in metrics_df.iterrows():
                    cv_note = f" · CV R²: {row['CV_R2']:.4f}" if "CV_R2" in row else ""
                    st.metric(
                        row["model"],
                        f"R² = {row['R2']:.4f}",
                        f"RMSE: {row['RMSE']:.5f}{cv_note}",
                        delta_color="off",
                    )
                st.dataframe(metrics_df.round(6), width="stretch", hide_index=True)
            else:
                st.warning("`outputs/model_metrics.csv` not found. Run `python -m src.train_model`.")

    with bento_right:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Explainability</div>', unsafe_allow_html=True)
            st.subheader("Top 15 Random Forest Feature Importances")
            if imp_path.exists():
                imp_df = pd.read_csv(imp_path).head(15).copy()
                imp_df["Feature"] = (
                    imp_df["feature"]
                    .str.replace("numeric__", "", regex=False)
                    .str.replace("categorical__", "", regex=False)
                )
                chart = (
                    alt.Chart(imp_df)
                    .mark_bar(color=PRIMARY_GREEN, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        x=alt.X("importance:Q", title="Feature Importance"),
                        tooltip=["Feature", alt.Tooltip("importance:Q", format=".4f")],
                    )
                    .properties(height=390)
                )
                st.altair_chart(_configure_editorial_chart(chart), width="stretch")
            else:
                st.warning("`outputs/feature_importance.csv` not found.")

        st.info(
            "Leakage Prevention: `speed_kmph` and `travel_time_min` are excluded from training features, "
            "raw node identifiers are omitted in favor of coordinates, and Days 1–4 are evaluated against Day 5."
        )

    plot_files = [
        ("Actual vs Predicted Delay", Path("outputs/actual_vs_predicted.png")),
        ("Day-5 Holdout Residuals", Path("outputs/residuals.png")),
        ("Average Delay by Time Slot", Path("outputs/eda_delay_by_timeslot.png")),
        ("Delay vs Volume-to-Capacity Ratio", Path("outputs/eda_delay_vs_vc_ratio.png")),
        ("Delay Distribution", Path("outputs/eda_delay_distribution.png")),
    ]
    existing_plots = [(title, path) for title, path in plot_files if path.exists()]
    if existing_plots:
        with st.expander("View Saved Training & EDA Plots"):
            for i in range(0, len(existing_plots), 2):
                p_cols = st.columns(2)
                for col, (title, path) in zip(p_cols, existing_plots[i : i + 2]):
                    with col:
                        st.caption(title)
                        st.image(str(path), width="stretch")


# ---------------- SIDEBAR & ROUTER ----------------

st.sidebar.markdown(
    '<div class="brand-lockup">'
    '<div class="brand-eyebrow">AI Emergency Dispatch</div>'
    '<div class="brand-title">🚑 LifeLane</div>'
    '<div class="brand-sub">Emergency Corridor Dispatch</div>'
    '</div>',
    unsafe_allow_html=True,
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Emergency Simulation",
        "ML vs Baseline Analytics",
        "ML Model & Data Insights",
    ],
)

st.sidebar.divider()

use_ml = st.sidebar.toggle("ML Traffic Prediction", value=True)
if use_ml:
    st.sidebar.markdown('<span class="status-pill status-pill-active">ML Routing Enabled</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-pill status-pill-muted">Free-Flow Baseline</span>', unsafe_allow_html=True)

st.sidebar.caption(
    "Uses Random Forest delay forecasts and lane-blockage capacity physics during route selection."
)


if page == "Overview":
    render_overview_page()
elif page == "Emergency Simulation":
    render_simulation_page(use_ml)
elif page == "ML vs Baseline Analytics":
    render_analytics_page()
elif page == "ML Model & Data Insights":
    render_ml_insights_page()
