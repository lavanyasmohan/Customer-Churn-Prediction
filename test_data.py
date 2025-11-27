import os
import pandas as pd
import joblib
import subprocess
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))

DATA_RAW = os.path.join(ROOT, "data", "raw", "telco_churn.csv")
DATA_CLEAN = os.path.join(ROOT, "data", "processed", "clean.csv")
LOAD_SCRIPT = os.path.join(ROOT, "src", "data", "load_and_clean.py")


def test_load_and_clean_creates_clean_csv(tmp_path, monkeypatch):
    # If sample raw file not present, create a tiny sample for the unit test
    if not os.path.exists(DATA_RAW):
        os.makedirs(os.path.dirname(DATA_RAW), exist_ok=True)
        sample = pd.DataFrame(
            {
                "customerID": ["0001", "0002"],
                "gender": ["Male", "Female"],
                "SeniorCitizen": [0, 1],
                "Partner": ["No", "Yes"],
                "Dependents": ["No", "No"],
                "tenure": [1, 24],
                "PhoneService": ["No", "Yes"],
                "InternetService": ["DSL", "Fiber optic"],
                "Contract": ["Month-to-month", "Two year"],
                "PaymentMethod": ["Electronic check", "Mailed check"],
                "MonthlyCharges": [29.85, 56.95],
                "TotalCharges": ["29.85", "1889.5"],
                "Churn": ["No", "Yes"],
            }
        )
        sample.to_csv(DATA_RAW, index=False)

    # Run the load_and_clean script
    ret = subprocess.run(
        [sys.executable, LOAD_SCRIPT, "--input", DATA_RAW, "--output", DATA_CLEAN],
        capture_output=True,
        text=True,
    )
    assert ret.returncode == 0, f"Script failed: {ret.stderr}"
    assert os.path.exists(DATA_CLEAN)
    df = pd.read_csv(DATA_CLEAN)
    # Target column exists and has no nulls
    assert "Churn" in df.columns
    assert df["Churn"].isnull().sum() == 0
    # Numeric columns are numeric
    assert pd.api.types.is_numeric_dtype(df["MonthlyCharges"])
    if "TotalCharges" in df.columns:
        assert pd.api.types.is_numeric_dtype(df["TotalCharges"])
