# AI-Based Emergency Corridor System for Ambulances (Team Vortex)

AIML Mini Project — GLA University, Mathura.

VORTEX models an intelligent emergency dispatch pipeline on **Koramangala, Bengaluru** OpenStreetMap road geometry (`1,240` junctions, `3,138` directed edges): it predicts road-segment congestion using supervised ML, reroutes around localized accidents via Dijkstra shortest paths, and simulates emergency green-wave signal preemption across `30` randomized signal-cycle seeds.

---

## Architecture

```mermaid
flowchart LR
    A["OSM Road Network + Traffic Data<br/>(nodes, edges, 94,530 traffic rows)"] --> B["ML Delay Estimator<br/>(Random Forest, R² = 0.9071)"]
    B --> C["Dijkstra &amp; Diversified Routing<br/>(Free-Flow + Predicted Delay)"]
    C --> D["Signal Preemption Simulator<br/>(Normal vs Priority, 30 Seeds)"]
    D --> E["Streamlit Dispatch Dashboard<br/>(Maps, Live Playback, Analytics)"]
```

---

## Key Capabilities
- **ML Congestion Forecasting (`src/train_model.py`, `src/predict.py`):** Compares Linear Regression, Random Forest, and HistGradientBoosting with 4-Day Leave-One-Day-Out cross-validation and Day-5 temporal holdout, excluding leakage columns (`speed_kmph`, `travel_time_min`) and raw node IDs.
- **Accident-Aware Corridor Routing (`src/graph.py`, `src/routing.py`):** Computes optimal and diversified backup corridors and models localized accidents via a 75% lane-capacity drop (`vc_ratio` spike + overflow delay), bypassing blocked segments.
- **Signal Preemption State Machine (`src/signals.py`, `src/simulator.py`):** Simulates `NORMAL → PRIORITY_TRANSITION → PRIORITY_GREEN → CROSSED / TIMEOUT → RECOVERY`, quantifying both ambulance time saved and cross-traffic hold time.
- **Interactive Dashboard (`app/app.py`):** Editorial light-mode interface with an Overview topology map, live animated Normal vs Priority race playback, custom junction & blockage testing, ML vs Baseline benchmark, and model feature insights.

---

## Setup & Commands

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Run tests and training/evaluation scripts from the project root:

```bash
python3 -m pytest -q tests                  # Run unit & integration suite (46 tests)
python3 -m src.train_model                  # Retrain models & regenerate metrics/plots
python3 -m src.evaluate                     # Export full scenario summary to outputs/results.csv
python3 evaluate_localized_accident.py      # Validate localized accident delay behavior
python3 evaluate.py                         # Evaluate 30-seed Normal vs Priority averages
```

---

## Project Structure
- `app/app.py` — Multi-page Streamlit dashboard & animated Leaflet race playback
- `src/` — Core ML (`prepare_data.py`, `train_model.py`, `predict.py`, `eda.py`), routing (`graph.py`, `routing.py`), and simulation (`signals.py`, `simulator.py`, `evaluate.py`)
- `data/` — Koramangala `nodes.csv`, `edges.csv`, and synthetic `traffic_raw.csv`
- `models/` — Saved best model (`delay_model.joblib`)
- `outputs/` — Model metrics, feature importances, plots, and evaluation CSVs
- `tests/` — Automated pytest suite (`test_routing.py`, `test_signals.py`, `test_predict.py`, `test_real_routes.py`, `test_dijkstra_small.py`)
- `config.yaml` — Centralized scenarios, signal timings, and ambulance corridor settings

---

## Team and Branches

| Member | Module | Branch |
|---|---|---|
| Tamanna | Dataset + ML | `feature/ml` |
| Muhurt Jaiswal | Routing | `feature/routing` |
| Tanay Dubey | Signal + Simulation | `feature/signals` |
| Vinay Yadav | UI + Integration | `feature/dashboard` |

## Rules
1. Never push directly to `main`. Work on your own branch, merge via Pull Request.
2. Test the app (`pytest` + `streamlit run app/app.py`) before merging.
3. Traffic data is synthetic. All shared settings live in `config.yaml`.
