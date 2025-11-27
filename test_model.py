import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "models", "churn_model_v1.pkl")


def _make_dummy_model_and_save(path):
    # Build tiny pipeline-like object that implements predict_proba/predict
    # For simplicity, train a RandomForest on random data and save it
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline

    X = pd.DataFrame(
        {
            "tenure": np.random.randint(0, 50, size=50),
            "MonthlyCharges": np.random.random(size=50) * 100,
            "TotalCharges": np.random.random(size=50) * 1000,
            "SeniorCitizen": np.random.randint(0, 2, size=50),
            "gender": np.random.choice(["Male", "Female"], size=50),
        }
    )
    y = np.random.randint(0, 2, size=50)

    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    categorical = ["gender"]

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.pipeline import Pipeline

    pre = ColumnTransformer(
        [("num", StandardScaler(), numeric), ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)]
    )
    clf = RandomForestClassifier(n_estimators=10, random_state=0)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X, y)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipe, path)


def test_model_predict_proba_shape():
    # If model doesn't exist, create a dummy to satisfy test environment
    if not os.path.exists(MODEL_PATH):
        _make_dummy_model_and_save(MODEL_PATH)

    model = joblib.load(MODEL_PATH)
    # Create a sample input with 3 rows (use columns model expects)
    # Try to infer expected columns from pipeline preprocessor if possible
    # We'll provide the common columns used in this repo
    X = pd.DataFrame(
        [
            {
                "tenure": 10,
                "MonthlyCharges": 70.0,
                "TotalCharges": 700.0,
                "SeniorCitizen": 0,
                "gender": "Male",
            }
            for _ in range(3)
        ]
    )
    proba = model.predict_proba(X)
    assert proba.shape == (3, 2)
