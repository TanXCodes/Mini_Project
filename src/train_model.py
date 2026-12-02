
"""Owner: Tamanna. Train Linear Regression, Random Forest, and HistGradientBoosting with clipped day-wise CV."""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from src.prepare_data import build_dataset
except ImportError:
    from prepare_data import build_dataset


TARGET = "delay_min"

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
    # 1. Load data: Days 1-4 for training/CV, Day 5 for final testing.
    train, validation, test = build_dataset()

    train_data = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    test_data = test.copy()

    print("Training days:", sorted(train_data["day"].unique()))
    print("Test days:", sorted(test_data["day"].unique()))

    # 2. Select features.
    excluded = set(LEAKAGE_COLUMNS) | set(IDENTIFIER_COLUMNS)

    feature_columns = [
        col for col in train_data.columns
        if col not in excluded
    ]

    X_train = train_data[feature_columns].copy()
    y_train = train_data[TARGET].copy()
    groups_train = train_data["day"].copy()

    X_test = test_data[feature_columns].copy()
    y_test = test_data[TARGET].copy()

    print("\nFeatures used:", feature_columns)

    print(
        "Leakage check -> speed_kmph:",
        "speed_kmph" in feature_columns,
        "| travel_time_min:",
        "travel_time_min" in feature_columns,
    )

    # 3. Preprocessing.
    categorical_features = ["time_slot", "road_class"]

    numerical_features = [
        col for col in feature_columns
        if col not in categorical_features
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    # 4. Candidate models. Keep the existing configurations unchanged.
    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LinearRegression()),
            ]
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

    # 5. Explicit 4-day Leave-One-Day-Out CV.
    # Clip fold predictions exactly as we clip Day-5 predictions.
    logo = LeaveOneGroupOut()

    results = []
    predictions = {}

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        fold_mae = []
        fold_rmse = []
        fold_r2 = []

        for train_idx, validation_idx in logo.split(
            X_train,
            y_train,
            groups=groups_train,
        ):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]

            X_fold_validation = X_train.iloc[validation_idx]
            y_fold_validation = y_train.iloc[validation_idx]

            # Clone to ensure every fold starts with a fresh model.
            fold_model = clone(model)

            fold_model.fit(
                X_fold_train,
                y_fold_train,
            )

            # Apply the same non-negative clipping used on Day 5.
            fold_predictions = np.maximum(
                np.asarray(
                    fold_model.predict(X_fold_validation),
                    dtype=float,
                ),
                0.0,
            )

            fold_mae.append(
                mean_absolute_error(
                    y_fold_validation,
                    fold_predictions,
                )
            )

            fold_rmse.append(
                mean_squared_error(
                    y_fold_validation,
                    fold_predictions,
                ) ** 0.5
            )

            fold_r2.append(
                r2_score(
                    y_fold_validation,
                    fold_predictions,
                )
            )

        # Average the four fold-level metrics.
        cv_mae = float(np.mean(fold_mae))
        cv_rmse = float(np.mean(fold_rmse))
        cv_r2 = float(np.mean(fold_r2))

        # Fit the final model using all four training days.
        model.fit(X_train, y_train)

        # Day 5 is used only for final independent evaluation.
        y_pred = np.maximum(
            np.asarray(model.predict(X_test), dtype=float),
            0.0,
        )

        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(mean_squared_error(y_test, y_pred) ** 0.5)
        r2 = float(r2_score(y_test, y_pred))

        print(
            f"  Day-5 Test -> MAE: {mae:.6f}"
            f" | RMSE: {rmse:.6f} | R2: {r2:.6f}"
        )

        print(
            f"  4-Day CV   -> MAE: {cv_mae:.6f}"
            f" | RMSE: {cv_rmse:.6f} | R2: {cv_r2:.6f}"
        )

        results.append(
            {
                "model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "CV_MAE": cv_mae,
                "CV_RMSE": cv_rmse,
                "CV_R2": cv_r2,
            }
        )

        predictions[model_name] = y_pred

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        "outputs/model_metrics.csv",
        index=False,
    )

    # 6. Select the best model using ONLY 4-day CV RMSE.
    # Day-5 metrics must not influence model selection.
    best_model_index = metrics_df["CV_RMSE"].idxmin()

    best_model_name = metrics_df.loc[
        best_model_index,
        "model",
    ]

    best_model = models[best_model_name]
    best_predictions = predictions[best_model_name]

    print(
        "\nBest model selected using 4-day CV RMSE:",
        best_model_name,
    )

    # 7. Actual vs Predicted plot.
    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        best_predictions,
        alpha=0.3,
        color="#1B5E3F",
    )

    min_value = min(y_test.min(), best_predictions.min())
    max_value = max(y_test.max(), best_predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        color="#B91C1C",
        linestyle="--",
    )

    plt.xlabel("Actual Delay (minutes)")
    plt.ylabel("Predicted Delay (minutes)")
    plt.title(f"Actual vs Predicted Delay — {best_model_name}")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png")
    plt.close()

    # 8. Residual error distribution.
    residuals = y_test - best_predictions

    plt.figure(figsize=(8, 5))

    plt.hist(
        residuals,
        bins=60,
        color="#1B5E3F",
        alpha=0.85,
        edgecolor="#FFFFFF",
    )

    plt.axvline(
        0.0,
        color="#B91C1C",
        linestyle="--",
        linewidth=1.2,
    )

    plt.xlabel("Prediction Residual (Actual - Predicted, minutes)")
    plt.ylabel("Segment Count")
    plt.title(
        f"Day-5 Holdout Residual Distribution — {best_model_name}"
    )

    plt.tight_layout()
    plt.savefig("outputs/residuals.png")
    plt.close()

    # 9. Feature importance from Random Forest.
    rf_pipeline = models["Random Forest"]

    feature_names = (
        rf_pipeline
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importances = (
        rf_pipeline
        .named_steps["model"]
        .feature_importances_
    )

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
            }
        )
        .sort_values(
            "importance",
            ascending=False,
        )
    )

    importance_df.to_csv(
        "outputs/feature_importance.csv",
        index=False,
    )

    top_features = importance_df.head(15)

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["feature"][::-1],
        top_features["importance"][::-1],
        color="#1B5E3F",
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Random Forest Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png")
    plt.close()

    # 10. Save the CV-selected model.
    joblib.dump(
        best_model,
        "models/delay_model.joblib",
        compress=3,
    )

    print("\nSaved artifacts to outputs/ and models/delay_model.joblib")


if __name__ == "__main__":
    main()
