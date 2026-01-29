from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Build the preprocessing ColumnTransformer using ONLY X_train.
    - Numeric: mean/median/log + scaling based on skewness
    - Ordinal: two groups (None-impute vs mode-impute) with explicit order
    - Nominal: two groups (None-impute vs mode-impute) with OneHot
    Returns a fitted-ready ColumnTransformer (not fitted yet).
    """

    # -----------------------------
    # Column groups
    # -----------------------------
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    # Treat MSSubClass as categorical, not numeric
    if "MSSubClass" in num_cols:
        num_cols.remove("MSSubClass")

    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    cat_cols.append("MSSubClass")

    # -----------------------------
    # Numeric skew-based split
    # -----------------------------
    skewness = X_train[num_cols].skew(numeric_only=True)

    mean_cols = skewness[skewness.abs() < 0.5].index.tolist()
    median_cols = skewness[(skewness.abs() >= 0.5) & (skewness.abs() <= 1)].index.tolist()
    log_cols = skewness[skewness.abs() > 1].index.tolist()

    num_mean_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])

    num_median_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    num_log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    # -----------------------------
    # Ordinal columns and mappings
    # -----------------------------
    QUAL_5 = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
    POOL_4 = ["None", "Fa", "TA", "Gd", "Ex"]
    BSMT_EXPOSURE = ["None", "No", "Mn", "Av", "Gd"]
    BSMT_FIN = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
    GARAGE_FINISH = ["None", "Unf", "RFn", "Fin"]
    LOT_SHAPE = ["IR3", "IR2", "IR1", "Reg"]
    LAND_SLOPE = ["Sev", "Mod", "Gtl"]
    PAVED_DRIVE = ["N", "P", "Y"]
    FUNCTIONAL = ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"]

    ordinal_none_cols = [
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "FireplaceQu", "GarageFinish", "GarageQual", "GarageCond", "PoolQC",
    ]

    ordinal_mod_cols = [
        "ExterQual", "ExterCond", "HeatingQC", "KitchenQual",
        "LotShape", "LandSlope", "PavedDrive", "Functional",
    ]
    #mapping
    ordinal_none_categories = [
        QUAL_5, QUAL_5, BSMT_EXPOSURE, BSMT_FIN, BSMT_FIN,
        QUAL_5, GARAGE_FINISH, QUAL_5, QUAL_5, POOL_4
    ]
    #mapping
    ordinal_mod_categories = [
        QUAL_5[1:], QUAL_5[1:], QUAL_5[1:], QUAL_5[1:],
        LOT_SHAPE, LAND_SLOPE, PAVED_DRIVE, FUNCTIONAL
    ]

    # Safety checks to avoid shape mismatch
    assert len(ordinal_none_cols) == len(ordinal_none_categories)
    assert len(ordinal_mod_cols) == len(ordinal_mod_categories)

    ord_none_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("ordinal_encode", OrdinalEncoder(
            categories=ordinal_none_categories,
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
    ])

    ord_mod_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal_encode", OrdinalEncoder(
            categories=ordinal_mod_categories,
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
    ])

    # -----------------------------
    # Nominal columns (OneHot)
    # -----------------------------
    ordinal_cols = ordinal_none_cols + ordinal_mod_cols
    nominal_cols = [c for c in cat_cols if c not in ordinal_cols]

    nominal_none_cols = ["Alley", "GarageType", "Fence", "MiscFeature", "MasVnrType"]
    nominal_mod_cols = [c for c in nominal_cols if c not in nominal_none_cols]

    one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    nom_none_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("one_hot_encode", one_hot_encoder),
    ])

    nom_mod_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot_encode", one_hot_encoder),
    ])

    # -----------------------------
    # ColumnTransformer
    # -----------------------------
    preprocess = ColumnTransformer(
        transformers=[
            ("num_mean", num_mean_pipe, mean_cols),
            ("num_median", num_median_pipe, median_cols),
            ("num_log", num_log_pipe, log_cols),

            ("ord_none", ord_none_pipe, ordinal_none_cols),
            ("ord_mod", ord_mod_pipe, ordinal_mod_cols),

            ("nom_none", nom_none_pipe, nominal_none_cols),
            ("nom_mod", nom_mod_pipe, nominal_mod_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocess
