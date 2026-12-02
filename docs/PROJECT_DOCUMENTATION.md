# LifeLane — Project Documentation

> **AI-Based Emergency Corridor & Signal Preemption System**  
> **Live Demo:** https://lifelane-ai.streamlit.app  
> A simulation prototype built on **Koramangala, Bengaluru** OpenStreetMap road geometry to route emergency ambulances around congestion and accidents while simulating green-wave traffic signal preemption.

---

## 1. Overview

In urban emergencies, every second lost at a traffic jam or red signal lowers a patient's chance of survival. **LifeLane** simulates an end-to-end intelligent dispatch pipeline that:

1. **Predicts traffic delay** on every road segment using supervised Machine Learning (`Random Forest`).
2. **Finds the fastest corridor (plus backup routes)** using Dijkstra shortest-path routing and avoids localized accidents.
3. **Simulates traffic signal preemption**, turning red signals ahead of the ambulance into a priority green wave.
4. **Visualizes everything in an interactive dashboard**, including a live animated race comparing a Normal ambulance against a Priority ambulance.

> **Scope Note:** LifeLane is a **simulation prototype** built on real Koramangala, Bengaluru road geometry (`1,240` junctions, `3,138` directed road edges, `20` traffic signals) and synthetic traffic data (`94,530` records). It does not control live roadside signal hardware.

---

## 2. Problem Statement & Why Standard Navigation Is Not Enough

### The Problem
- Standard emergency trips suffer from two delays: **road congestion/accidents** and **waiting at red traffic signals**.
- A route that looks short in distance can become slow during morning/evening rush hours or when an accident blocks lanes.

### How LifeLane Differs from Google Maps / Standard GPS Apps

| Feature | Standard Navigation Apps | LifeLane |
|---|---|---|
| Traffic Routing | Uses general live traffic speeds | Predicts segment delay with a trained ML model + models 75% lane-capacity drops during accidents |
| Traffic Signals | Ambulance still waits at red lights like normal traffic | Simulates **Signal Preemption** (requests priority green within max `5 s` transition) |
| Alternative Corridors | Often suggests minor 1-block detours | Computes **diversified backup corridors** by penalizing already-used edges |
| Impact Measurement | No signal-preemption benchmark | Runs **30 randomized signal-cycle seeds** (`Normal` vs `Priority`) and reports time saved & cross-traffic impact |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Koramangala Road Graph + Traffic Data<br/>(1,240 junctions, 3,138 edges, 94,530 rows)"] --> B["ML Delay Estimator<br/>(Random Forest, R² = 0.9073)"]
    B --> C["Dijkstra & Diversified Routing<br/>(Free-Flow Time + Predicted Delay)"]
    C --> D["Signal Preemption Simulator<br/>(Normal vs Priority across 30 seeds)"]
    D --> E["Streamlit Dashboard<br/>(Maps, Live Playback, Analytics)"]
```

### How Data Flows Step-by-Step
1. **Load Network (`src/graph.py`):** Builds a directed graph of Koramangala junctions and roads with free-flow travel times.
2. **Predict Congestion (`src/predict.py`):** Estimates extra delay (in seconds) for each road segment under the chosen time slot and accident conditions.
3. **Compute Corridor (`src/routing.py`):** Finds the minimum-time path where each road's cost is `free_flow_s + predicted_delay_s`.
4. **Simulate Signals (`src/signals.py`, `src/simulator.py`):** Moves the ambulance junction-by-junction and calculates wait times under **Normal** mode vs **Priority** mode across `30` signal-offset seeds.
5. **Display & Compare (`app/app.py`):** Shows routes, congestion heatmaps, live animated race playback, ML-vs-Baseline benchmarks, and model insights.

---

## 4. Dataset & Configuration

### Input Data Files (`data/`)

| File | Records | Purpose | Key Columns |
|---|---:|---|---|
| `data/nodes.csv` | 1,240 junctions | Road intersections & coordinates | `junction_id`, `lat`, `lon`, `has_signal` |
| `data/edges.csv` | 3,151 rows (`3,138` directed graph edges) | Road segments connecting junctions | `segment_id`, `from_node`, `to_node`, `road_class`, `length_km`, `maxspeed`, `oneway` |
| `data/traffic_raw.csv` | 94,530 rows | Synthetic traffic observations across 5 days & time slots | `segment_id`, `day`, `time_slot`, `free_flow_speed_kmph`, `volume`, `capacity`, `speed_kmph`, `travel_time_min`, `delay_min`, `incident_flag` |

### Shared Settings (`config.yaml`)
All modules read shared settings from `config.yaml` so numbers are never duplicated across files:
- **Scenarios (4):** `midday_normal` (`midday`), `morning_peak` (`morning_peak`), `evening_peak` (`evening_peak`), and `evening_peak_accident` (`evening_peak` with `3` blocked/affected segments).
- **Signal Timings:** `cycle_s: 90`, `green_s: 40`, `transition_s: 5`, `crossing_s: 4`, `recovery_s: 2`, `priority_timeout_s: 30`, `extra_simulated_signals: 15`.
- **Monte Carlo Runs:** `n_runs: 30` random signal-offset seeds per mode.
- **Pre-configured Corridors (3):**
  - `Trip 1 · Koramangala North → South-West` (`363775666` → `3716332298`)
  - `Trip 2 · Koramangala East → West` (`309593064` → `7148693828`)
  - `Trip 3 · Koramangala South-East → North` (`305091341` → `2228225821`)

---

## 5. Module-by-Module Explanation

### 5.1 Machine Learning Delay Estimator (`src/prepare_data.py`, `src/train_model.py`, `src/predict.py`)
*(See [docs/ml_notes.md](ml_notes.md) for the complete technical ML specification.)*

- **Goal:** Predict extra segment traffic delay (`delay_min`, converted to seconds for routing).
- **Key Engineered Feature:** `vc_ratio = volume / capacity` (Volume-to-Capacity ratio, showing how crowded a road is relative to its capacity).
- **Preventing Data Leakage:** Target-related columns (`speed_kmph`, `travel_time_min`) and raw IDs are excluded from features.
- **Temporal Split (No Random Row Mixing):**
  - **Days 1–4:** Used for 4-Day Leave-One-Day-Out Cross-Validation (`CV`) and model selection.
  - **Day 5:** Kept completely unseen for final independent testing.

#### Model Comparison (`outputs/model_metrics.csv`)

| Model | Day-5 Test MAE | Day-5 Test RMSE | Day-5 Test R² | 4-Day CV RMSE | 4-Day CV R² | Selected |
|---|---:|---:|---:|---:|---:|---|
| Linear Regression | 0.0040 | 0.0170 | 0.5817 | 0.0170 | 0.5832 | Baseline |
| **Random Forest** | **0.0009** | **0.0080** | **0.9073** | **0.0078** | **0.9126** | **Best (Lowest CV RMSE)** |
| HistGradientBoosting | 0.0010 | 0.0082 | 0.9035 | 0.0080 | 0.9073 | Runner-up |

#### Localized Accident Physics (`localized_incident_model`)
When an accident happens on specific road segments (`affected_segments`), LifeLane models a realistic lane blockage:
1. Remaining road capacity drops by **75%** (only **25%** capacity stays open).
2. `vc_ratio` is recalculated against the reduced capacity and `incident_flag` is set to `True`.
3. If updated `V/C > 1.0`, an overflow congestion delay of `max(V/C - 1, 0) * 12` seconds is added.
4. Unaffected roads keep their normal ML delay, so Dijkstra naturally detours around the accident bottleneck.

---

### 5.2 Graph & Corridor Routing (`src/graph.py`, `src/routing.py`)

- **Directed Graph (`build_graph`):**
  - Reads `nodes.csv` and `edges.csv`, sets `oneway` roads as single-direction edges and two-way roads in both directions.
  - Calculates `free_flow_s = (length_km / kmph) * 3600` (using average traffic speed or road-class default speeds).
  - Keeps the faster road when duplicate edges connect the same two junctions.
  - Uses `largest_component(G)` so custom source/destination selections are always mutually reachable.
- **Fastest Route (`compute_route`):**
  - Runs **Dijkstra's algorithm** where each edge weight is `free_flow_s + delay_fn(segment_id, scenario)`.
  - Signal waiting time is **not** mixed into road weights; it is simulated separately by the signal module.
- **Diversified Backup Routes (`compute_alternative_routes`):**
  - Finds up to `3` distinct corridors. When `min_diversity > 0`, it multiplies costs on previously used edges (`penalty_factor`) so alternatives take genuinely different corridors instead of tiny side-street detours.

---

### 5.3 Traffic Signal Preemption Simulator (`src/signals.py`, `src/simulator.py`, `src/evaluate.py`)

Because OpenStreetMap data contains `5` tagged traffic signals in Koramangala, `load_signal_nodes` adds the `15` busiest junctions (by road degree), giving **`20` active signal junctions** in the network.

#### Signal Cycle & Priority State Flow

```mermaid
flowchart LR
    N["NORMAL<br/>(90s cycle, 40s green)"] -->|"Ambulance arrives at red"| PT["PRIORITY_TRANSITION<br/>(Wait capped at 5s)"]
    PT --> PG["PRIORITY_GREEN<br/>(Up to 30s timeout)"]
    PG -->|"4s crossing"| CR["CROSSED"]
    CR --> RC["RECOVERY<br/>(2s clearance)"]
    RC --> N
```

- **Normal Mode:** If the signal is red on arrival, the ambulance waits the full remaining red duration (`cycle_s - phase`, up to `50 s`).
- **Priority Mode (Green-Wave Preemption):**
  - If already green: `0 s` transition wait.
  - If red: transition delay is capped at `min(normal_red_wait, transition_s)` — at most **`5 s`** instead of waiting up to `50 s`.
  - Logs `PRIORITY_GREEN` (`4 s` crossing) and `RECOVERY` (`2 s` clearance) and tracks total `cross_traffic_delay_s` so the impact on side-road traffic is transparent.
- **30-Seed Monte Carlo Benchmark:** Runs `30` random starting signal offsets (`seed = 0..29`) for both Normal and Priority modes and averages journey time, red stops, signal wait, and transition delay.

---

### 5.4 Interactive Dashboard (`app/app.py`)

The Streamlit application is organized into **4 pages**:
1. **Overview:** Network topology map (`All Corridors` or `Trip 1–3`), junction/edge/signal metrics, 5-stage pipeline summary, and scenario reference tables.
2. **Emergency Simulation:** Pick a pre-configured corridor or custom Koramangala junctions, pick a traffic scenario, toggle ML Prediction ON/OFF, optionally block specific roads on the corridor, compare alternative routes, inspect congestion-colored maps, and run **`Animated Race Playback`** (Normal vs Priority race with live Red/Amber/Green signals).
3. **ML vs Baseline Analytics:** Side-by-side comparison of **ML-Guided Routing vs Free-Flow Baseline** across all `4` scenarios (`Midday Normal`, `Morning Peak`, `Evening Peak`, `Evening Peak + Accident`), with downloadable CSV results.
4. **ML Model & Data Insights:** Displays `outputs/model_metrics.csv`, Random Forest feature importances, and saved evaluation/EDA plots (`actual_vs_predicted.png`, `residuals.png`, EDA charts).

---

## 6. Key Simulation Results (`outputs/results.csv`)

Averages across **`30` signal-offset seeds** per scenario and mode:

| Corridor | Scenario | Normal Avg Time | Priority Avg Time | Time Saved | Normal Signal Wait | Normal Red Stops | Priority Red Stops |
|---|---|---:|---:|---:|---:|---:|---:|
| Trip 1 (North → SW) | `midday_normal` | 274.89 s | 254.03 s | **20.86 s** | 25.39 s | 1.10 | 0 |
| Trip 1 (North → SW) | `morning_peak` | 294.28 s | 275.67 s | **18.61 s** | 23.38 s | 1.07 | 0 |
| Trip 1 (North → SW) | `evening_peak` | 300.79 s | 280.60 s | **20.19 s** | 25.30 s | 1.13 | 0 |
| Trip 1 (North → SW) | `evening_peak_accident` | 352.05 s | 299.47 s | **52.58 s** | 61.17 s | 2.33 | 0 |
| Trip 2 (East → West) | `midday_normal` | 234.51 s | 202.00 s | **32.51 s** | 39.81 s | 1.60 | 0 |
| Trip 2 (East → West) | `morning_peak` | 249.33 s | 217.98 s | **31.35 s** | 38.53 s | 1.60 | 0 |
| Trip 2 (East → West) | `evening_peak` | 253.08 s | 222.15 s | **30.93 s** | 38.30 s | 1.60 | 0 |
| Trip 2 (East → West) | `evening_peak_accident` | 295.36 s | 264.45 s | **30.91 s** | 38.30 s | 1.60 | 0 |
| Trip 3 (SE → North) | `midday_normal` | 291.29 s | 256.82 s | **34.47 s** | 42.19 s | 1.67 | 0 |
| Trip 3 (SE → North) | `morning_peak` | 305.46 s | 274.08 s | **31.38 s** | 38.87 s | 1.60 | 0 |
| Trip 3 (SE → North) | `evening_peak` | 309.19 s | 280.12 s | **29.07 s** | 36.49 s | 1.57 | 0 |
| Trip 3 (SE → North) | `evening_peak_accident` | 333.92 s | 313.48 s | **20.44 s** | 24.89 s | 0.97 | 0 |

**Key Takeaway:** Signal preemption eliminates full red-light stops (`0` full red stops in Priority mode across all runs), while ML routing detects congestion and bypasses localized accident bottlenecks.

---

## 7. Project Structure & Commands

```text
├── app/
│   └── app.py                  # 4-page Streamlit dashboard + animated race playback
├── src/
│   ├── prepare_data.py         # Merge nodes/edges/traffic & engineer vc_ratio
│   ├── train_model.py          # Train & compare 3 regression models (4-day CV + Day-5 test)
│   ├── predict.py              # Inference + 75% capacity-drop accident physics
│   ├── graph.py                # NetworkX road graph builder & largest component
│   ├── routing.py              # Dijkstra & diversified backup corridor routing
│   ├── signals.py              # SignalController priority state machine
│   ├── simulator.py            # 30-seed ambulance & signal simulator
│   ├── evaluate.py             # Batch scenario evaluator -> outputs/results.csv
│   └── eda.py                  # Exploratory data analysis plots
├── data/                       # nodes.csv, edges.csv, traffic_raw.csv
├── docs/
│   ├── PROJECT_DOCUMENTATION.md # Complete system documentation (this file)
│   └── ml_notes.md             # Detailed ML training, leakage check & physics notes
├── models/                     # Trained Random Forest model (delay_model.joblib)
├── outputs/                    # Metrics CSVs, comparison results & plots
├── tests/                      # 48 automated pytest unit & integration tests
├── config.yaml                 # Centralized paths, scenarios, signal timings & trips
└── requirements.txt            # Python dependencies
```

### Run Locally

```bash
pip install -r requirements.txt
python3 -m streamlit run app/app.py
```

### Verification & Regeneration Commands

```bash
python3 -m pytest -q tests               # Run all 48 automated tests
python3 -m src.train_model               # Retrain ML models & refresh outputs/model_metrics.csv
python3 -m src.evaluate                  # Regenerate outputs/results.csv (30 seeds/mode)
python3 evaluate_localized_accident.py   # Verify accident rerouting & delay physics
```

---

## 8. Limitations & Future Scope

### Current Limitations
- **Synthetic Traffic Matrix:** `traffic_raw.csv` simulates realistic time-of-day and incident congestion patterns rather than streaming live sensor feeds.
- **Simulated Signal Controllers:** Real Koramangala OSM data has `5` tagged signals, supplemented by `15` simulated busy-junction signals (`20` total).
- **Single-City Prototype:** Scoped to Koramangala (`12.93°N, 77.62°E`) so routing, visualization, and 30-seed simulation stay responsive in real time.

### Future Scope
- Integrate live traffic APIs and real-time ambulance GPS telemetry.
- Multi-ambulance conflict resolution when two emergency vehicles request overlapping corridors.
- Hardware / V2X (Vehicle-to-Infrastructure) integration with smart city traffic signal controllers.
- Expand OSM ingestion pipeline to cover full metropolitan regions.
