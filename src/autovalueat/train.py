import argparse
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, KFold, cross_validate, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


from autovalueat.config import (
    COUNTRY, PROCESSED_DATA_PATH, MODELS_DIR, REPORTS_DIR, RANDOM_STATE, TARGET
)

NUM_COLS = ["car_age", "mileage_km", "power_hp"]
CAT_COLS = [
    "make", "model", "fuel_type", "transmission", "seller_type", "seller_city"
]

PARAM_GRIDS = {
    "Ridge": {
        "model__alpha": [0.01, 0.1, 1, 10, 100]
    },
    "Lasso": {
        "model__alpha": [0.1, 1, 10, 50, 100, 500]
    },
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [10, 20, None],
        "model__min_samples_leaf": [1, 2, 4]
    },
    "XGBoost": {
        "model__n_estimators": [100, 300],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.05, 0.1]
    }
}


def prepare_data(df):
    """Select features and normalize missing categorical values."""
    required = NUM_COLS + CAT_COLS + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[NUM_COLS + CAT_COLS].copy()
    y = df[TARGET].copy()

    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("price_eur must contain finite, positive values.")

    X[CAT_COLS] = X[CAT_COLS].astype(object)
    X[CAT_COLS] = X[CAT_COLS].where(X[CAT_COLS].notna(), np.nan)
    return X, y


def build_preprocessor():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(
            min_frequency=5,
            handle_unknown="infrequent_if_exist"
        ))
    ])

    return ColumnTransformer([
        ("num", num_pipeline, NUM_COLS),
        ("cat", cat_pipeline, CAT_COLS)
    ])


def build_pipelines():
    preprocessor = build_preprocessor()

    models = {
        "Dummy": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, solver="lsqr"),
        "Lasso": Lasso(alpha=1.0, max_iter=20000),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    return {
        name: Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])
        for name, model in models.items()
    }


def evaluate_baselines(pipelines, X_train, y_train, cv):
    """Compare default models using only the training set."""
    results = []
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    for name, pipeline in pipelines.items():
        print(f"Evaluating {name}...", flush=True)
        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
        )

        results.append({
            "Model": name,
            "Version": "Baseline",
            "CV_MAE": float(-scores["test_mae"].mean()),
            "CV_RMSE": float(-scores["test_rmse"].mean()),
            "CV_R2": float(scores["test_r2"].mean())
        })

    return pd.DataFrame(results)


def tune_models(pipelines, X_train, y_train, cv):
    """Tune selected models using the same CV folds and MAE metric."""
    tuned_models = {}
    results = []

    for name, params in PARAM_GRIDS.items():
        print(f"Tuning {name}...", flush=True)
        grid = GridSearchCV(
            estimator=pipelines[name],
            param_grid=params,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            error_score="raise",
            refit=True
        )
        grid.fit(X_train, y_train)
        tuned_models[name] = grid.best_estimator_

        results.append({
            "Model": name,
            "Version": "Tuned",
            "CV_MAE": float(-grid.best_score_),
            "Best Parameters": grid.best_params_
        })

    return tuned_models, pd.DataFrame(results)


def save_diagnostics(model, X_test, y_test, y_pred, output_dir):
    """Save the notebook's diagnostic figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    from sklearn.inspection import permutation_importance

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.5)
    lower = min(y_test.min(), y_pred.min())
    upper = max(y_test.max(), y_pred.max())
    ax.plot([lower, upper], [lower, upper], "r--")
    ax.set(xlabel="Actual Price (€)", ylabel="Predicted Price (€)",
           title="Actual vs. Predicted Prices")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    residuals = y_test.to_numpy() - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(residuals, bins="auto", density=True, alpha=0.6)
    if len(residuals) > 1 and np.std(residuals) > 0:
        points = np.linspace(residuals.min(), residuals.max(), 200)
        axes[0].plot(points, gaussian_kde(residuals)(points))
    axes[0].set_title("Residual Distribution")
    axes[1].scatter(y_pred, residuals, alpha=0.5)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set(xlabel="Predicted Price (€)", ylabel="Residual (€)",
                title="Residuals vs. Predictions")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=150)
    plt.close(fig)

    importance = permutation_importance(
        model, X_test, y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=1
    )
    feature_importance = pd.Series(
        importance.importances_mean, index=X_test.columns,
        name="increase_in_mae"
    ).sort_values()
    feature_importance.to_csv(output_dir / "feature_importance.csv")
    ax = feature_importance.plot.barh(figsize=(10, 5))
    ax.set(xlabel="Increase in MAE (€)", title="Permutation Feature Importance")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def train(diagnostics=False):
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    if not df["seller_country"].isin([COUNTRY.lower()]).all():
        raise ValueError("Expected Austrian listings only. Run autovalueat.transform first.")
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines = build_pipelines()

    baseline_results = evaluate_baselines(pipelines, X_train, y_train, cv)
    tuned_models, tuning_results = tune_models(pipelines, X_train, y_train, cv)

    comparison = pd.concat(
        [baseline_results, tuning_results], ignore_index=True
    ).sort_values("CV_MAE", kind="stable").reset_index(drop=True)

    print("\nModel comparison:")
    print(comparison[["Model", "Version", "CV_MAE"]].to_string(index=False))

    winner = comparison.iloc[0]
    best_name = winner["Model"]
    version = winner["Version"]

    if version == "Tuned":
        best_model = tuned_models[best_name]
    else:
        best_model = pipelines[best_name]
        best_model.fit(X_train, y_train)

    # The test set is used only after model selection.
    y_pred = best_model.predict(X_test)

    metrics = {
        "model": best_name,
        "version": version,
        "cv_mae": float(winner["CV_MAE"]),
        "test_mae": float(mean_absolute_error(y_test, y_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "test_r2": float(r2_score(y_test, y_pred)),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "best_params": winner["Best Parameters"] if version == "Tuned" else {},
        "random_state": RANDOM_STATE
    }

    print(f"\nBest model: {best_name} ({version})")
    print(f"CV MAE: €{metrics['cv_mae']:.2f}")
    print(f"Test MAE: €{metrics['test_mae']:.2f}")
    print(f"Test RMSE: €{metrics['test_rmse']:.2f}")
    print(f"Test R²: {metrics['test_r2']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "model.joblib")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    with (REPORTS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    if diagnostics:
        save_diagnostics(best_model, X_test, y_test, y_pred, REPORTS_DIR)

    print(f"\nSaved model to {MODELS_DIR}")
    print(f"Saved evaluation results to {REPORTS_DIR}")
    return best_model, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Save plots and permutation feature importance."
    )
    args = parser.parse_args()
    train(diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
