"""Owner: Tanay + Vinay. Run every scenario in Normal and Priority, save outputs/results.csv."""

import csv
import statistics
from pathlib import Path

from src.predict import delay_fn
from src.routing import compute_route, get_graph
from src.simulator import load_config, load_signal_nodes, run_simulation


def export_results(config_path="config.yaml", output_path=None):
    """Evaluate all configured trips and scenarios and export summary CSV."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    n_runs = int(cfg.get("simulation", {}).get("n_runs", 30))
    target_path = Path(output_path or paths.get("results", "outputs/results.csv"))
    target_path.parent.mkdir(parents=True, exist_ok=True)

    G = get_graph(config_path)
    signal_nodes = load_signal_nodes(
        paths["nodes"],
        paths["edges"],
        cfg["signals"]["extra_simulated_signals"],
    )

    rows = []
    for index, trip in enumerate(cfg["trips"], start=1):
        trip_name = trip.get("name", f"Trip {index}")
        for scenario in cfg["scenarios"]:
            eval_scenario = {**scenario, "localized_incident_model": bool(scenario.get("accident"))}
            route = compute_route(
                trip["source"],
                trip["hospital"],
                scenario=eval_scenario,
                delay_fn=delay_fn,
                G=G,
            )

            for mode in ("normal", "priority"):
                runs = [
                    run_simulation(route, mode, seed, signal_nodes, cfg)
                    for seed in range(n_runs)
                ]
                rows.append({
                    "trip": trip_name,
                    "source": trip["source"],
                    "hospital": trip["hospital"],
                    "scenario": scenario["name"],
                    "mode": mode,
                    "route_cost_s": round(route["total_cost_s"], 2),
                    "segments": len(route["segments"]),
                    "avg_journey_time_s": round(statistics.mean(r["journey_time_s"] for r in runs), 2),
                    "avg_wait_time_s": round(statistics.mean(r["wait_time_s"] for r in runs), 2),
                    "avg_priority_time_s": round(statistics.mean(r["priority_time_s"] for r in runs), 2),
                    "avg_red_stops": round(statistics.mean(r["red_stops"] for r in runs), 2),
                    "runs": n_runs,
                })

    with open(target_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return target_path


if __name__ == "__main__":
    saved = export_results()
    print(f"Saved results to {saved}")
