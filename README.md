# LifeLane — AI-Based Emergency Corridor & Signal Preemption System

**Live Demo:** https://lifelane-ai.streamlit.app

**LifeLane** is an intelligent emergency ambulance dispatch prototype built on **Koramangala, Bengaluru** OpenStreetMap road geometry (`1,240` junctions, `3,138` directed edges, `20` traffic signals). It forecasts road-segment congestion using supervised Machine Learning, routes around localized accident bottlenecks via Dijkstra shortest paths, and simulates emergency green-wave signal preemption across `30` randomized signal-cycle seeds.

---

## Architecture

```mermaid
flowchart LR
    A["OSM Road Network + Traffic Data<br/>(1,240 junctions, 3,138 edges, 94,530 traffic rows)"] --> B["ML Delay Estimator<br/>(Random Forest, R² = 0.9073)"]
    B --> C["Dijkstra &amp; Diversified Routing<br/>(Free-Flow + Predicted Delay)"]
    C --> D["Signal Preemption Simulator<br/>(Normal vs Priority, 30 Seeds)"]
    D --> E["Streamlit Dispatch Dashboard<br/>(Maps, Live Playback, Analytics)"]
```

---

## Key Capabilities
- **ML Congestion Forecasting (`src/train_model.py`, `src/predict.py`):** Compares Linear Regression, Random Forest, and HistGradientBoosting using 4-Day Leave-One-Day-Out cross-validation and an unseen Day-5 temporal holdout (`R² = 0.9073`), excluding leakage columns (`speed_kmph`, `travel_time_min`) and raw node IDs.
- **Accident-Aware Corridor Routing (`src/graph.py`, `src/routing.py`):** Computes optimal and diversified backup corridors and models localized accidents via a 75% lane-capacity drop (`vc_ratio` spike + overflow delay) so routing bypasses blocked segments.
- **Signal Preemption State Machine (`src/signals.py`, `src/simulator.py`):** Simulates `NORMAL → PRIORITY_TRANSITION → PRIORITY_GREEN → CROSSED / PRIORITY_TIMEOUT → RECOVERY`, quantifying both ambulance wait time saved and cross-street hold time across `30` signal-offset seeds.
- **Interactive Dashboard (`app/app.py`):** Editorial light-mode interface with an Overview topology map, live animated Normal vs Priority race playback, custom junction & road-blockage testing, ML vs Baseline analytics, and model feature insights.

---

## Setup & Commands

```bash
pip install -r requirements.txt
python3 -m streamlit run app/app.py
```

Run automated tests, model training, and evaluation scripts from the project root:

```bash
python3 -m pytest -q tests                  # Run automated test suite (48 tests)
python3 -m src.train_model                  # Retrain models & regenerate metrics/plots
python3 -m src.evaluate                     # Export 30-seed summary to outputs/results.csv
python3 evaluate_localized_accident.py      # Validate localized accident delay behavior
python3 evaluate.py                         # Print Normal vs Priority simulation averages
```

---

## Documentation
- **[Project Documentation](docs/PROJECT_DOCUMENTATION.md)** — Complete plain-English walkthrough of the problem statement, architecture, routing, signal state machine, simulation results, and limitations.
- **[ML Notes](docs/ml_notes.md)** — Detailed ML feature engineering, leakage prevention, temporal split, model selection, and capacity-drop physics.

---

## Project Structure
- `app/app.py` — Multi-page Streamlit dashboard & animated Leaflet race playback
- `src/` — Core ML (`prepare_data.py`, `train_model.py`, `predict.py`, `eda.py`), routing (`graph.py`, `routing.py`), and simulation (`signals.py`, `simulator.py`, `evaluate.py`)
- `data/` — Koramangala `nodes.csv`, `edges.csv`, and synthetic `traffic_raw.csv`
- `docs/` — Project documentation and ML technical notes
- `models/` — Saved best model (`delay_model.joblib`)
- `outputs/` — Model metrics, feature importances, plots, and evaluation CSVs
- `tests/` — Automated pytest suite (`test_routing.py`, `test_signals.py`, `test_predict.py`, `test_real_routes.py`, `test_dijkstra_small.py`)
- `config.yaml` — Centralized scenarios, signal timings, and ambulance corridor settings

---

## Contributors

| Member | Module |
|---|---|
| Tamanna | Dataset & ML Delay Estimation |
| Muhurt Jaiswal | Road Graph & Corridor Routing |
| Tanay Dubey | Traffic Signal Preemption & Simulation |
| Vinay Yadav | Streamlit Dashboard & System Integration |

> **Scope Note:** Traffic observations in `data/traffic_raw.csv` are synthetic and signal controllers are simulated in software for Koramangala (`12.93°N, 77.62°E`); LifeLane does not actuate physical roadside hardware.
