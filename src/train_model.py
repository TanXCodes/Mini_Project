"""Owner: Tamanna. Train Linear Regression, Random Forest, and HistGradientBoosting with day-wise CV."""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from src.prepare_data import build_dataset
except ImportError:
    from prepare_data import build_dataset


TARGET = "delay_min"

# These columns must NOT be used as input features.
# They would cause leakage or inject raw identifiers as continuous numbers.
LEAKAGE_COLUMNS = [
    "delay_min",
    "speed_kmph",
    "travel_time_min",
]
IDENTIFIER_COLUMNS = [
    "segment_id",
    "from_node",
    "to_node",
    "day",
]


def main():
    # 1. Load prepared dataset (Days 1-4 train/val, Day 5 temporal holdout test)
    train, validation, test = build_dataset()
    train_data = pd.concat([train, validation], ignore_index=True)
    test_data = test.copy()

    print("Training days:", sorted(train_data["day"].unique()))
    print("Test days:", sorted(test_data["day"].unique()))

    # 2. Select features (excluding leakage targets & raw identifiers)
    excluded = set(LEAKAGE_COLUMNS) | set(IDENTIFIER_COLUMNS)
    feature_columns = [col for col in train_data.columns if col not in excluded]

    X_train = train_data[feature_columns].copy()
    y_train = train_data[TARGET].copy()
    groups_train = train_data["day"].copy()

    X_test = test_data[feature_columns].copy()
    y_test = test_data[TARGET].copy()

    print("\nFeatures used:", feature_columns)
    print("Leakage check -> speed_kmph:", "speed_kmph" in feature_columns,
          "| travel_time_min:", "travel_time_min" in feature_columns)

    # 3. Preprocessing
    categorical_features = ["time_slot", "road_class"]
    numerical_features = [col for col in feature_columns if col not in categorical_features]

    numerical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    # 4. Candidate models
    models = {
        "Linear Regression": Pipeline(
            steps=[("preprocessor", preprocessor), ("model", LinearRegression())]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=12,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        max_depth=8,
                        learning_rate=0.08,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    # 5. Day-wise Leave-One-Day-Out CV (Days 1-4) + Day 5 Holdout Evaluation
    logo = LeaveOneGroupOut()
    cv_scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    results = []
    predictions = {}

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            groups=groups_train,
            cv=logo,
            scoring=cv_scoring,
            n_jobs=-1,
        )

        model.fit(X_train, y_train)
        y_pred = np.maximum(np.asarray(model.predict(X_test), dtype=float), 0.0)

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(mean_squared_error(y_test, y_pred) ** 0.5)
        r2 = float(r2_score(y_test, y_pred))
        cv_mae = float(-cv_scores["test_mae"].mean())
        cv_rmse = float(-cv_scores["test_rmse"].mean())
        cv_r2 = float(cv_scores["test_r2"].mean())

        print(f"  Day-5 Test -> MAE: {mae:.6f} | RMSE: {rmse:.6f} | R2: {r2:.6f}")
        print(f"  4-Day CV   -> MAE: {cv_mae:.6f} | RMSE: {cv_rmse:.6f} | R2: {cv_r2:.6f}")

        results.append({
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "CV_MAE": cv_mae,
            "CV_RMSE": cv_rmse,
            "CV_R2": cv_r2,
        })
        predictions[model_name] = y_pred

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv("outputs/model_metrics.csv", index=False)

    # 6. Select best model by lowest Day-5 RMSE
    best_model_name = metrics_df.loc[metrics_df["RMSE"].idxmin(), "model"]
    best_model = models[best_model_name]
    best_predictions = predictions[best_model_name]
    print(f"\nBest model: {best_model_name}")

    # 7. Actual vs Predicted plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.3, color="#1B5E3F")
    min_value = min(y_test.min(), best_predictions.min())
    max_value = max(y_test.max(), best_predictions.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="#B91C1C", linestyle="--")
    plt.xlabel("Actual Delay (minutes)")
    plt.ylabel("Predicted Delay (minutes)")
    plt.title(f"Actual vs Predicted Delay — {best_model_name}")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png")
    plt.close()

    # 8. Residual error distribution plot
    residuals = y_test - best_predictions
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=60, color="#1B5E3F", alpha=0.85, edgecolor="#FFFFFF")
    plt.axvline(0.0, color="#B91C1C", linestyle="--", linewidth=1.2)
    plt.xlabel("Prediction Residual (Actual - Predicted, minutes)")
    plt.ylabel("Segment Count")
    plt.title(f"Day-5 Holdout Residual Distribution — {best_model_name}")
    plt.tight_layout()
    plt.savefig("outputs/residuals.png")
    plt.close()

    # 9. Feature importance from Random Forest
    rf_pipeline = models["Random Forest"]
    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipeline.named_steps["model"].feature_importances_

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
    )
    importance_df.to_csv("outputs/feature_importance.csv", index=False)

    top_features = importance_df.head(15)
    plt.figure(figsize=(10, 6))
    plt.barh(top_features["feature"][::-1], top_features["importance"][::-1], color="#1B5E3F")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Random Forest Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png")
    plt.close()

    # 10. Save best model
    joblib.dump(best_model, "models/delay_model.joblib", compress=3)

    print("\nSaved artifacts to outputs/ and models/delay_model.joblib")


if __name__ == "__main__":
    main()
