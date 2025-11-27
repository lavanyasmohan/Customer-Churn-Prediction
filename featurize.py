"""
Feature engineering and preprocessing pipeline.

- Builds a sklearn ColumnTransformer that:
  - StandardScales numeric columns
  - OneHotEncodes categorical columns (drop='first' to avoid collinearity)
- Exposes a helper to fit-transform a DataFrame and return X, y
"""
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


def get_default_feature_columns(df: pd.DataFrame):
    # Typical features from Telco churn dataset
    possible_numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    numeric_cols = [c for c in possible_numeric if c in df.columns]

    possible_categorical = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    categorical_cols = [c for c in possible_categorical if c in df.columns]

    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", drop="first"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def featurize(df: pd.DataFrame):
    if "Churn" not in df.columns:
        raise KeyError("Input dataframe must contain target column 'Churn'")

    y = df["Churn"].astype(int)
    numeric_cols, categorical_cols = get_default_feature_columns(df)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    # The caller (train) will use this preprocessor inside a Pipeline with an estimator
    return preprocessor, numeric_cols, categorical_cols, y
