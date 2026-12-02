"""Final evaluation of the automatically selected champion on the untouched
test set for Car Price Prediction.

The champion is chosen in model_building.py using ONLY training data
(cross-validation + size/time criteria). This script never changes that choice;
test metrics for the other models are reported for comparison only.
"""
from pathlib import Path
import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")
TARGET = "msrp"

MODEL_NAMES = [
    "KNN",
    "DecisionTree",
    "SVR",
    "RandomForest",
    "GradientBoosting",
]


def evaluate_model(model, X_test, y_test_log):
    preds_log = model.predict(X_test)
    y_test_actual = np.expm1(y_test_log)
    preds_actual = np.expm1(preds_log)

    return {
        "r2": float(r2_score(y_test_actual, preds_actual)),
        "log_r2": float(r2_score(y_test_log, preds_log)),
        "rmse": float(np.sqrt(mean_squared_error(y_test_actual, preds_actual))),
        "mae": float(mean_absolute_error(y_test_actual, preds_actual)),
        "mape": float(mean_absolute_percentage_error(y_test_actual, preds_actual)),
    }


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    X_test = pd.read_csv(X_TEST_PATH)
    y_test_log = pd.read_csv(Y_TEST_PATH)[TARGET].astype(float)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    champion_path = Path(selection["champion_model_path"])
    champion = joblib.load(champion_path)
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    all_results = {}
    for model_name in MODEL_NAMES:
        model = joblib.load(Path("models") / f"{model_name}.pkl")
        all_results[model_name] = evaluate_model(model, X_test, y_test_log)

    champion_metrics = evaluate_model(champion, X_test, y_test_log)
    test_r2_pct = champion_metrics["r2"] * 100.0

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        "r2": champion_metrics["r2"],
        "log_r2": champion_metrics["log_r2"],
        "rmse": champion_metrics["rmse"],
        "mae": champion_metrics["mae"],
        "mape": champion_metrics["mape"],
        "champion_cv_r2": champion_info["best_cv_r2"],
        "champion_training_r2_pct": criteria["training_r2_pct"],
        "champion_validation_r2_pct": criteria["validation_r2_pct"],
        "champion_r2_gap_pct": criteria["r2_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        "test_vs_validation_gap_pct": criteria["validation_r2_pct"] - test_r2_pct,
    }

    details = {
        "champion_model": champion_name,
        "selection_basis": (
            "automated multi-criteria selection: R2 gap strictly below "
            f"{policy['max_r2_gap_pct (strictly below)']}%, then highest validation "
            "R2 (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_r2_pct",
                    "validation_r2_pct",
                    "r2_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in MODEL_NAMES
        },
        "all_models_test_metrics": all_results,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("selection_method", "multi_criteria_gap_r2_size_time")
        mlflow.log_metrics(
            {
                "test_r2": champion_metrics["r2"],
                "test_log_r2": champion_metrics["log_r2"],
                "test_rmse": champion_metrics["rmse"],
                "test_mae": champion_metrics["mae"],
                "test_mape": champion_metrics["mape"],
                "champion_training_r2_pct": criteria["training_r2_pct"],
                "champion_validation_r2_pct": criteria["validation_r2_pct"],
                "champion_r2_gap_pct": criteria["r2_gap_pct"],
                "champion_model_size_mb": criteria["model_size_mb"],
                "champion_training_time_seconds": criteria["training_time_seconds"],
                "champion_prediction_time_ms": criteria["prediction_time_ms"],
            }
        )
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(DETAILS_PATH))
        mlflow.log_artifact(str(SELECTION_PATH))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(
        f"Validation R2: {criteria['validation_r2_pct']:.2f}%  "
        f"Gap: {criteria['r2_gap_pct']:.2f}pp"
    )
    print(f"Test R2 (Dollar scale): {champion_metrics['r2']:.4f}")
    print(f"Test RMSE: ${champion_metrics['rmse']:,.2f}")
    print(f"Test MAE: ${champion_metrics['mae']:,.2f}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
