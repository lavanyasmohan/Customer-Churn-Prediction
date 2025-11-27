"""
Streamlit app for demo predictions.
Run:
streamlit run app/streamlit_app.py
"""
import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.environ.get("MODEL_PATH", "models/churn_model_v1.pkl")

st.set_page_config(page_title="Churn Prediction Demo", layout="centered")

st.title("Customer Churn Prediction — Demo")
st.markdown(
    "Enter customer features below and click **Predict**. The model outputs churn probability and a simple SHAP explanation (if available)."
)

# Try to load model
model = None
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Failed to load model from {MODEL_PATH}: {e}")

# Input fields (common features)
with st.form("input_form"):
    gender = st.selectbox("Gender", ["Male", "Female"], index=0)
    senior = st.selectbox("SeniorCitizen", [0, 1], index=0)
    partner = st.selectbox("Partner", ["Yes", "No"], index=1)
    dependents = st.selectbox("Dependents", ["Yes", "No"], index=1)
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=200, value=12)
    monthly = st.number_input("MonthlyCharges", min_value=0.0, max_value=10000.0, value=75.0)
    total = st.number_input("TotalCharges", min_value=0.0, max_value=100000.0, value=900.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=0)
    internet = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"], index=0)
    payment = st.selectbox(
        "PaymentMethod",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    submitted = st.form_submit_button("Predict")

if submitted:
    if model is None:
        st.error("Model not loaded. Train and place models/churn_model_v1.pkl and restart.")
    else:
        # Build input dict consistent with featurize expected columns
        input_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": int(senior),
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": int(tenure),
                    "MonthlyCharges": float(monthly),
                    "TotalCharges": float(total),
                    "Contract": contract,
                    "InternetService": internet,
                    "PaymentMethod": payment,
                }
            ]
        )

        try:
            proba = model.predict_proba(input_df)[:, 1][0]
            label = bool(model.predict(input_df)[0])
            st.subheader("Prediction")
            st.write(f"Churn probability: **{proba*100:.1f}%**")
            st.write(f"Churn label (threshold 0.5): **{label}**")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

        # Optional: SHAP explanation (if installed)
        try:
            import shap
            import matplotlib.pyplot as plt

            explainer = shap.Explainer(model.predict_proba, input_df)
            shap_values = explainer(input_df)
            st.subheader("SHAP explanation (approx)")
            fig = shap.plots.waterfall(shap_values[0], show=False)
            st.pyplot(bbox_inches="tight")
        except Exception:
            st.info("SHAP explanation not shown. Install 'shap' to enable local explanations.")
