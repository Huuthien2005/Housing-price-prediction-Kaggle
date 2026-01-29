from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    X_test: pd.DataFrame
    test_ids: pd.Series


def load_data(data_dir: str | Path = "data") -> Dataset:
    """
    Load Kaggle House Prices data.
    - Reads train.csv and test.csv
    - Extracts target (log1p SalePrice)
    - Drops Id and SalePrice from training features
    - Drops Id from test features
    - Returns Dataset container
    """
    data_dir = Path(data_dir)

    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    test_ids = test_df["Id"].copy()

    y = np.log1p(train_df["SalePrice"].values)

    X = train_df.drop(columns=["SalePrice", "Id"])
    X_test = test_df.drop(columns=["Id"])

    return Dataset(X=X, y=y, X_test=X_test, test_ids=test_ids)
