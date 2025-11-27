#!/usr/bin/env python3
"""
Train script:
- Loads cleaned csv
- Builds pipeline: preprocessor (from featurize) + RandomForestClassifier
- Performs GridSearchCV on a small param grid (3 combos)
- Prints evaluation metrics and saves best model to models/churn_model_v1.pkl

Usage:
python src/train/train.py --data data/processed/clean.csv --model models/churn_model_v1.pkl --seed 42
"""
import argparse
import os
import sys
import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.features.featurize import featurize


def main(data_path: str, model_path: str, seed: int = 42) -> None:
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(data_path)
    preprocessor, numeric_cols, categorical_cols, y = featurize(df)
    X = df[numeric_cols + categorical_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    clf = RandomForestClassifier(random_state=seed, n_jobs=-1)

    pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf)])

    # Small parameter grid with ~3 combos (as example)
    param_grid = [
        {"clf__n_estimators": [100], "clf__max_depth": [None]},
        {"clf__n_estimators": [200], "clf__max_depth": [10]},
        {"clf__n_estimators": [100], "clf__max_depth": [10]},
    ]

    grid = GridSearchCV(pipeline, param_grid=param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print(f"Best params: {grid.best_params_}")

    # Evaluate on test set
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Test ROC-AUC: {roc:.2f}")
    print(f"Test precision: {prec:.2f}, recall: {rec:.2f}, f1: {f1:.3f}")

    # Save model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn model")
    parser.add_argument("--data", required=True, help="Path to cleaned csv")
    parser.add_argument("--model", required=True, help="Path to save trained model (.pkl)")
    parser.add_argument("--seed", required=False, type=int, default=42)
    args = parser.parse_args()
    main(args.data, args.model, seed=args.seed)
