
# ML Notes — AI-Based Emergency Corridor System

## 1. ML Objective

The ML module predicts road-segment traffic delay in minutes.

The predicted delay is used by the routing module to calculate the additional time required on road segments. The routing system uses these predicted delays when selecting an emergency corridor for an ambulance.

The ML target is:

- **Target:** `delay_min`

The prediction is used as a recommendation for routing and is not a permanent label.

## 2. Data Used

The dataset is based on synthetic traffic and road-network data.

The ML data preparation combines:

- `traffic_raw.csv`
- `edges.csv`
- `nodes.csv`

Traffic records are merged using `segment_id`.

Node information is added for both the starting and ending junctions.

The final dataset contains traffic, road, node, signal, and engineered feature information.

Missing values and duplicate records are checked after dataset preparation.

## 3. Features

The ML model uses traffic, road, node, signal, and engineered features.

Important features include:

- `time_slot`
- `free_flow_speed_kmph`
- `volume`
- `capacity`
- `incident_flag`
- `road_class`
- `length_km`
- `maxspeed`
- `oneway`
- `from_lat`
- `from_lon`
- `from_has_signal`
- `to_lat`
- `to_lon`
- `to_has_signal`
- `signal_near_segment`
- `vc_ratio`

### Engineered feature

The volume-to-capacity ratio is calculated as:

`vc_ratio = volume / capacity`

It represents traffic volume relative to road capacity. When capacity is zero, the prediction pipeline uses a safe zero V/C value to avoid invalid predictions.

## 4. Data Leakage Prevention

The target variable is:

`delay_min`

The following columns are excluded from the ML features:

- `speed_kmph`
- `travel_time_min`

These variables are directly related to observed travel conditions and could cause data leakage.

A leakage check is performed during model training.

Expected results:

- `speed_kmph`: False
- `travel_time_min`: False

Neither leakage feature is included in the training feature set.

## 5. Day-Wise Train/Test Split

The data is split by day instead of randomly splitting individual rows.

**Training and cross-validation:**
- Days 1, 2, 3, and 4.

**Final independent test:**
- Day 5.

Day-wise Leave-One-Group-Out cross-validation holds out one training day at a time and evaluates the model on the remaining training days.

Day 5 is not used for model selection. It is reserved for final independent evaluation after the model has been selected using 4-day CV RMSE.

## 6. Models

Three regression models are trained and compared.

### 6.1 Linear Regression

Linear Regression is used as the baseline model.

It provides a simple reference for comparing the performance of the tree-based models.

### 6.2 Random Forest

Random Forest is trained using:

- 100 estimators
- Maximum depth of 12
- Random state of 42

It captures nonlinear relationships between traffic, road, and engineered features.

### 6.3 HistGradientBoosting

HistGradientBoostingRegressor is also evaluated.

Configuration:

- Maximum iterations: 200
- Maximum depth: 8
- Learning rate: 0.08
- Random state: 42

It provides an additional tree-based model for comparison.

### Model evaluation metrics

All three models are evaluated using:

- MAE
- RMSE
- R²
- 4-day CV MAE
- 4-day CV RMSE
- 4-day CV R²

The exact regenerated results are stored in:

`outputs/model_metrics.csv`

CV metrics are calculated from clipped, non-negative validation predictions.

## 7. Model Selection

The best model is selected using the lowest 4-day cross-validation RMSE.

The selection is performed using:

`metrics_df["CV_RMSE"].idxmin()`

This ensures that the final Day-5 test results do not influence model selection.

Random Forest remains the expected best-performing model based on the existing comparison.

The actual winning model is confirmed by the regenerated `outputs/model_metrics.csv`.

The selected model is saved as:

`models/delay_model.joblib`

## 8. Evaluation Outputs

The training process generates the following evaluation artifacts:

- `outputs/model_metrics.csv`
- `outputs/actual_vs_predicted.png`
- `outputs/residuals.png`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.png`

### Model metrics

The CSV contains Day-5 final test metrics and 4-day CV metrics for all three models.

### Actual vs Predicted

The visualization compares actual Day-5 delay values against the selected model's predictions.

### Residual Analysis

`outputs/residuals.png` displays the distribution of Day-5 prediction residuals.

Residuals are calculated as:

`Residual = Actual Delay - Predicted Delay`

### Feature Importance

Feature importance is extracted from the trained Random Forest model and saved as a CSV and visualization.

## 9. Delay Prediction

The ML prediction module provides:

`predict_delay(features)`

It returns predicted delay in minutes.

Predictions are clipped to non-negative values.

The routing module uses:

`delay_fn(segment_id, scenario)`

It returns predicted delay in seconds.

This conversion allows the routing system to combine free-flow travel time with ML-predicted additional delay.

## 10. Accident Scenario and Capacity-Drop Physics

The ML routing integration supports localized accident scenarios using:

`affected_segments`

This is a list of affected segment IDs.

Two accident approaches are supported.

### 10.1 Localized Incident Model

When `localized_incident_model=True`:

- Affected segments receive a 75% capacity reduction.
- Remaining capacity becomes 25% of the original capacity.
- The incident flag is enabled for affected segments.
- The updated volume-to-capacity ratio is calculated.
- An additional overflow delay is applied when V/C exceeds 1.0.

The overflow delay is:

`max(V/C - 1, 0) * 12 seconds`

This models additional congestion caused by reduced road capacity.

### 10.2 Controlled 2x Heuristic

When `localized_incident_model=False`:

- The incident flag remains disabled for the localized accident experiment.
- The affected segment's predicted delay is multiplied by 2.
- Unaffected segments retain their normal predictions.

The two approaches are compared using accident physics tests.

## 11. Scenario Validation

The routing prediction function is:

`delay_fn(segment_id, scenario)`

It supports:

- Normal traffic
- Morning peak
- Evening peak
- Localized accident scenarios

The scenario cache avoids repeating expensive model predictions for an already evaluated scenario.

Unaffected segments retain their normal predictions during localized accident simulations.

## 12. Testing

The prediction and routing integration tests are executed using:

```bash
python -m pytest -q tests/test_predict.py tests/test_real_routes.py
```

The prediction tests cover:

- Numeric and non-negative delay predictions.
- Accident-related delay changes.
- Unaffected segment consistency.
- 75% capacity-drop accident physics.
- Overflow delay compared with the 2x heuristic.
- Zero-capacity handling without invalid delay predictions.

The final test result is recorded after executing the updated test suite.

## 13. Summary

The ML module prepares traffic data, creates useful traffic features such as `vc_ratio`, prevents leakage from `speed_kmph` and `travel_time_min`, and trains three regression models:

- Linear Regression
- Random Forest
- HistGradientBoosting

The best model is selected using 4-day Leave-One-Group-Out CV RMSE, with non-negative clipping applied consistently to validation and Day-5 predictions.

Day 5 remains an independent final test set and is not used for model selection.

The selected model is saved as `models/delay_model.joblib`.

The `delay_fn()` interface provides the routing module with predicted delay in seconds and supports localized accident scenarios using 75% capacity reduction and overflow-delay physics.

The evaluation artifacts include model metrics, actual-versus-predicted plots, residual analysis, and Random Forest feature importance.
