from __future__ import annotations

from pathlib import Path
import numpy as np
import json
import pandas as pd

from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso
from xgboost import XGBRegressor
import joblib

from src.data import load_data
from src.preprocess import build_preprocessor
from src.config import save_train_columns

DEFAULTS_PATH = Path("models/default_row.json")

def save_default_row(X: pd.DataFrame, path: Path = DEFAULTS_PATH):
    """
    Save a default input row using:
    - median for numeric columns
    - mode for categorical columns
    """
    defaults = {}

    # numeric medians
    for col in X.select_dtypes(include=[np.number]).columns:
        defaults[col] = float(X[col].median())

    # categorical modes
    for col in X.select_dtypes(exclude=[np.number]).columns:
        mode = X[col].mode(dropna=True)
        defaults[col] = mode.iloc[0] if not mode.empty else "None"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(defaults, indent=2))

def train_and_select_best(model_dir: str | Path = "models", random_state: int = 42):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_data("data")
    X, y = dataset.X, dataset.y
    save_train_columns(list(X.columns))
    save_default_row(X)
    preprocess = build_preprocessor(X)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = "neg_root_mean_squared_error"

    # -------------------------
    # Ridge
    # -------------------------
    ridge_pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", Ridge(random_state=random_state))
    ])

    ridge_grid = GridSearchCV(
        ridge_pipe,
        param_grid={"model__alpha": np.logspace(-3, 3, 25)},
        scoring=scoring,
        cv=cv,
        n_jobs=-1
    )
    ridge_grid.fit(X, y)
    ridge_rmse = -ridge_grid.best_score_

    # -------------------------
    # Lasso
    # -------------------------
    lasso_pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", Lasso(max_iter=30000, random_state=random_state))
    ])

    lasso_grid = GridSearchCV(
        lasso_pipe,
        param_grid={"model__alpha": np.logspace(-5, -1, 20)},
        scoring=scoring,
        cv=cv,
        n_jobs=-1
    )
    lasso_grid.fit(X, y)
    lasso_rmse = -lasso_grid.best_score_

    # -------------------------
    # XGBoost
    # -------------------------
    xgb_pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_estimators=3000,
            learning_rate=0.03,
            n_jobs=-1
        ))
    ])

    xgb_grid = GridSearchCV(
        xgb_pipe,
        param_grid={
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.7, 0.8, 0.9],
            "model__colsample_bytree": [0.7, 0.8, 0.9],
            "model__reg_lambda": [0.5, 1.0, 2.0],
        },
        scoring=scoring,
        cv=cv,
        n_jobs=-1
    )
    xgb_grid.fit(X, y)
    xgb_rmse = -xgb_grid.best_score_

    # -------------------------
    # Compare and select best
    # -------------------------
    results = [
        ("Ridge", ridge_rmse, ridge_grid.best_params_, ridge_grid.best_estimator_),
        ("Lasso", lasso_rmse, lasso_grid.best_params_, lasso_grid.best_estimator_),
        ("XGBoost", xgb_rmse, xgb_grid.best_params_, xgb_grid.best_estimator_),
    ]
    results.sort(key=lambda x: x[1])  # sort by RMSE ascending

    print("\n=== Model Comparison (5-fold CV, RMSE on log target) ===")
    for name, rmse, params, _ in results:
        print(f"{name:7s} RMSE: {rmse:.5f} | params: {params}")

    best_name, best_rmse, best_params, best_model = results[0]
    print(f"\n✅ Best model: {best_name} (RMSE={best_rmse:.5f})")

    # Save model (includes preprocessing inside the Pipeline)
    out_path = model_dir / "best_model.pkl"
    joblib.dump(best_model, out_path)
    print(f"Saved: {out_path}")

    # Also save metadata
    meta_path = model_dir / "best_model_meta.txt"
    meta_path.write_text(
        f"best_model={best_name}\nrmse={best_rmse}\nparams={best_params}\n"
    )
    print(f"Saved: {meta_path}")

    return best_model


if __name__ == "__main__":
    train_and_select_best()
