
import json
import os
import sys
from pathlib import Path

# Running this file from the IDE must not import it again as the mlflow package.
if __name__ == "__main__" and not __package__ and not sys.flags.safe_path:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import mlflow
from sklearn.model_selection import cross_validate

from autovalueat.config import MODELS_DIR, REPORTS_DIR, RANDOM_STATE


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "AutoValueAT"


def setup_mlflow():
    """Connect to the tracking server and select the experiment."""
    # MLflow prints emoji before marking a run finished. Legacy consoles can
    # raise UnicodeEncodeError there and leave the run stuck in RUNNING.
    if getattr(sys.stdout, "encoding", None) not in ("utf-8", "utf8"):
        os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(name, metrics, params=None, artifacts=()):
    """Record an existing experiment without retraining the model."""
    setup_mlflow()

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params or {})
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})

        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))

        return run.info.run_id


def track_model(name, pipeline, X_train, y_train, cv):
    """Evaluate a pipeline with CV and track its validation metrics."""
    setup_mlflow()

    with mlflow.start_run(run_name=name):
        estimator = pipeline.named_steps["model"]
        mlflow.log_params(estimator.get_params(deep=False))
        mlflow.log_params({
            "model": name,
            "train_samples": len(X_train),
            "cv_folds": cv.get_n_splits(X_train, y_train),
        })
        mlflow.log_dict({"features": list(X_train.columns)}, "features.json")

        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
            error_score="raise",
        )

        metrics = {
            "cv_mae": float(-scores["test_mae"].mean()),
            "cv_rmse": float(-scores["test_rmse"].mean()),
            "cv_r2": float(scores["test_r2"].mean()),
            "cv_mae_std": float(scores["test_mae"].std()),
        }
        mlflow.log_metrics(metrics)
        return metrics


def log_saved_training():
    """Upload the latest train.py metrics and artifacts without retraining."""
    metrics_path = REPORTS_DIR / "metrics.json"
    model_path = MODELS_DIR / "model.joblib"
    comparison_path = REPORTS_DIR / "model_comparison.csv"

    for path in (metrics_path, model_path, comparison_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run train.py first.")

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = {key: saved[key] for key in (
        "cv_mae", "test_mae", "test_rmse", "test_r2"
    )}
    params = {
        "model": saved["model"],
        "version": saved["version"],
        "random_state": saved.get("random_state", RANDOM_STATE),
        "train_samples": saved["train_samples"],
        "test_samples": saved["test_samples"],
        **saved.get("best_params", {}),
    }

    run_id = log_run(
        name=f"{saved['model']} - {saved['version']} - final",
        metrics=metrics,
        params=params,
        artifacts=[metrics_path, comparison_path, model_path],
    )
    print(f"MLflow run ID: {run_id}")
    return run_id


if __name__ == "__main__":
    log_saved_training()
