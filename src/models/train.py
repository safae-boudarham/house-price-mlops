"""
Model training module.

Responsibility: Train a model on the prepared features, evaluate it,
log everything to MLflow, and save the model artifact locally.

This script is the boundary between Data Science and ML Engineering.
The Data Science part is: choosing an algorithm and evaluating metrics.
The ML Engineering part is: MLflow logging, model registry, artifact saving.

Usage:
    python src/models/train.py
"""
import logging
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("house-price-prediction")

# -------- Logging --------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("models.train")


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r") as f:
        return yaml.safe_load(f)

# -------- Model factory --------
def get_model(params: dict):
    """
    Instantiate a model from the params.yaml configuration.

    The factory pattern here means adding a new algorithm only requires:
    1. Adding it to params.yaml
    2. Adding one elif branch here
    No other code changes needed. This is the Open/Closed principle applied
    to ML pipelines.
    """
    model_name = params["train"]["model"]
    random_state = params["train"]["random_state"]

    if model_name == "linear_regression":
        logger.info("Instantiating: LinearRegression")
        return LinearRegression()

    elif model_name == "random_forest":
        rf_params = params["train"]["random_forest"]
        logger.info(
            f"Instantiating: RandomForestRegressor "
            f"(n_estimators={rf_params['n_estimators']}, "
            f"max_depth={rf_params['max_depth']})"
        )
        return RandomForestRegressor(
            n_estimators=rf_params["n_estimators"],
            max_depth=rf_params["max_depth"],
            min_samples_split=rf_params["min_samples_split"],
            random_state=random_state,
        )

    else:
        raise ValueError(
            f"Unknown model '{model_name}' in params.yaml. "
            f"Supported: 'linear_regression', 'random_forest'"
        )

# -------- Evaluation ---------
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Compute regression metrics on the test set.

    MAE  — Mean Absolute Error: average dollar error. Easy to explain.
    RMSE — Root Mean Squared Error: penalizes large errors more than MAE.
    R²   — Coefficient of determination: proportion of variance explained
           by the model. 1.0 = perfect, 0.0 = no better than predicting
           the mean, negative = worse than predicting the mean.
    """
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    metrics = {"mae": mae, "rmse": rmse, "r2": r2}
    logger.info(
        f"Evaluation results → "
        f"MAE: ${mae:,.0f} | RMSE: ${rmse:,.0f} | R²: {r2:.4f}"
    )
    return metrics

def save_metrics(metrics: dict, output_path: str = "metrics.json") -> None:
    """
    Save evaluation metrics to a JSON file for DVC metrics tracking.

    Why a separate JSON file?
    DVC can read this file and show metric diffs between commits:
        dvc metrics diff HEAD~1
        > mae: 45230 → 42100 (-3130)
        > r2:  0.82  → 0.85  (+0.03)

    This gives you a Git-native way to compare model performance
    across experiments without opening the MLflow UI.
    """
    with open(output_path, "w") as f:
        json.dump(
            {k: round(float(v), 4) for k, v in metrics.items()},
            f,
            indent=2,
        )
    logger.info(f"Saved metrics → {output_path}")

# --------- Pipeline entry point ---------
def main():
    params = load_params()

    # Paths from config
    features_path = "data/processed/features.csv"
    model_artifact_path = params["model"]["artifact_path"]
    target_col = params["features"]["target"]

    # Ensure model output directory exists
    Path(model_artifact_path).parent.mkdir(parents=True, exist_ok=True)

    # -------- Load features --------
    logger.info(f"Loading features from {features_path}")
    df = pd.read_csv(features_path)
    logger.info(f"Dataset shape: {df.shape}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # --------- Train/test split ---------
    # random_state makes the split reproducible. The same random_state
    # always produces the same split, which is essential for fair model
    # comparison across experiments.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["data"]["test_size"],
        random_state=params["train"]["random_state"],
    )
    logger.info(
        f"Split: {len(X_train)} train rows | {len(X_test)} test rows"
    )

    # --------- Train ---------
    model = get_model(params)

    # --------- Log to MLflow ---------
    with mlflow.start_run(run_name="random_forest_run"):
        # log the parameters (the settings we chose)
        mlflow.log_param("model_type", params["train"]["model"])
        if params["train"]["model"] == "random_forest":
            rf = params["train"]["random_forest"]
            mlflow.log_param("n_estimators", rf["n_estimators"])
            mlflow.log_param("max_depth", rf["max_depth"])

        # ... train the model as usual ...
        logger.info("Training model...")
        model.fit(X_train, y_train)
        logger.info("Training complete.")

        # ... evaluate as usual ...
        metrics = evaluate_model(model, X_test, y_test)

        # log the metrics — the results we measured
        mlflow.log_metric("mae", metrics["mae"])
        mlflow.log_metric("rmse", metrics["rmse"])
        mlflow.log_metric("r2", metrics["r2"])

        # log the model itself as an artifact
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    # --------- Save model artifact locally ---------
    # We save a local copy in addition to the MLflow artifact store.
    # DVC will version this file. The inference API loads from this path.
    joblib.dump(model, model_artifact_path)
    logger.info(f"Saved model artifact → {model_artifact_path}")
    # Save metrics for DVC tracking
    save_metrics(metrics)
    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    main()