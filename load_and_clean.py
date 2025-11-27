#!/usr/bin/env python3
"""
Reads data/raw/telco_churn.csv, enforces dtypes, fills missing values,
and writes data/processed/clean.csv

Usage:
python src/data/load_and_clean.py --input data/raw/telco_churn.csv --output data/processed/clean.csv
"""
import argparse
import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    info = {}
    # Standardize column names
    df.columns = [c.strip() for c in df.columns]

    # Target column: ensure 'Churn' exists
    if "Churn" not in df.columns:
        raise KeyError("Expected 'Churn' column in input data")

    # Convert TotalCharges: sometimes has empty strings
    if "TotalCharges" in df.columns:
        # Coerce to numeric; empty strings -> NaN
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        missing_total = df["TotalCharges"].isna().sum()
        if missing_total > 0:
            median_val = float(df["TotalCharges"].median(skipna=True))
            df["TotalCharges"] = df["TotalCharges"].fillna(median_val)
            info["TotalCharges_filled_with_median"] = median_val
    else:
        info["TotalCharges_missing"] = True

    # Tenure -> numeric
    if "tenure" in df.columns:
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)

    # MonthlyCharges -> numeric
    if "MonthlyCharges" in df.columns:
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median())

    # SeniorCitizen sometimes numeric 0/1; ensure int
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0).astype(int)

    # Target: convert 'Yes'/'No' to 1/0
    df["Churn"] = df["Churn"].astype(str).str.strip()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})
    # If mapping resulted in NaN, fill with 0 (conservative)
    df["Churn"] = df["Churn"].fillna(0).astype(int)

    # Strip string columns of whitespace
    str_cols = df.select_dtypes(include="object").columns.tolist()
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()

    return df, info


def main(input_path: str, output_path: str) -> None:
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}", file=sys.stderr)
        print(
            "Please download the Telco Customer Churn dataset and place it at the input path.",
            file=sys.stderr,
        )
        sys.exit(2)

    df = load_data(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")

    cleaned_df, info = clean_data(df)

    # Make directories
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    # Print summary messages expected by the task
    if "TotalCharges_filled_with_median" in info:
        print(
            f"Missing 'TotalCharges' filled with median {info['TotalCharges_filled_with_median']:.2f}"
        )
    print(f"Wrote cleaned data to {output_path} ({len(cleaned_df)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and clean Telco churn CSV")
    parser.add_argument("--input", required=True, help="Path to raw csv file")
    parser.add_argument("--output", required=True, help="Path to write cleaned csv")
    args = parser.parse_args()
    main(args.input, args.output)
