from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.data import load_data


def make_submission(
    model_path: str | Path = "models/best_model.pkl",
    out_path: str | Path = "submission/submission.csv",
):
    model_path = Path(model_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_data("data")
    X, y = dataset.X, dataset.y
    X_test, test_ids = dataset.X_test, dataset.test_ids

    # Load model (Pipeline including preprocessing)
    model = joblib.load(model_path)

    # Fit on full training data for best Kaggle performance
    model.fit(X, y)

    # Predict log target, then invert
    pred_log = model.predict(X_test)
    pred = np.expm1(pred_log)

    submission = pd.DataFrame({"Id": test_ids, "SalePrice": pred})
    submission.to_csv(out_path, index=False)

    print(f"Saved submission: {out_path}")
    print(submission.head())

    return submission


if __name__ == "__main__":
    make_submission()
