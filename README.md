# Customer Churn Prediction — End-to-End Data Science Project

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue)](#)
[![Model](https://img.shields.io/badge/Model-RandomForest-green)](#)

## Elevator pitch
Predict whether a customer will churn in the next billing cycle for a telecom operator. Business KPI: reduce monthly churn rate by targeting high-risk customers with retention offers. With a model ROC-AUC target >= 0.82 (if dataset allows), we can identify a subset of customers to receive retention incentives while maximizing ROI.

## File tree
See the repository root for the complete file tree. Key folders:
- `data/raw/` — raw CSV (telco_churn.csv)
- `data/processed/` — cleaned CSV (created by load_and_clean.py)
- `src/` — source code (data, features, train, predict)
- `app/` — Streamlit demo app
- `models/` — saved trained model
- `tests/` — unit tests
- `Dockerfile`, CI workflow, README, LICENSE

## Data source
Use the "Telco Customer Churn" dataset (IBM sample / Kaggle). If you cannot download it, upload a CSV named `telco_churn.csv` into `data/raw/`.

## Installation & quick start

```bash
# Create repo & venv
mkdir churn-prediction && cd churn-prediction
git init
python -m venv .venv
# Linux / Mac
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Data processing
```bash
python src/data/load_and_clean.py --input data/raw/telco_churn.csv --output data/processed/clean.csv
```

Expected output:
```
Loaded 7043 rows from data/raw/telco_churn.csv
Missing 'TotalCharges' filled with median 226.45
Wrote cleaned data to data/processed/clean.csv (7043 rows)
```

### Train model
```bash
python src/train/train.py --data data/processed/clean.csv --model models/churn_model_v1.pkl --seed 42
```

Expected (example) console output:
```
Train size: 4950, Test size: 2093
Best params: {'clf__n_estimators': 200, 'clf__max_depth': 10}
Test ROC-AUC: 0.84
Test precision: 0.79, recall: 0.74, f1: 0.765
Saved model to models/churn_model_v1.pkl
```

### Run Streamlit demo
```bash
streamlit run app/streamlit_app.py
```
Open browser; the app shows a form and returns churn probability and explanation.

### Run the Flask API locally
```bash
export MODEL_PATH=models/churn_model_v1.pkl
python src/predict/api.py
# or run via gunicorn:
gunicorn --bind 0.0.0.0:5000 src.predict.api:app
```

POST sample:
```bash
curl -X POST -H "Content-Type: application/json" -d '{"features":{"tenure":12,"MonthlyCharges":80.0,"TotalCharges":960.0,"SeniorCitizen":0,"gender":"Male","Partner":"No","Dependents":"No","Contract":"Month-to-month","InternetService":"DSL","PaymentMethod":"Electronic check"}}' http://127.0.0.1:5000/predict
```

### Tests
```bash
pytest -q
```
Expected:
```
2 passed in 0.8s
```

## Interpretation & business use
- Score customers monthly using the model.
- Target customers with high churn probability with retention offers (discounts, outreach). Estimate required lift such that monthly churn rate reduces by X% based on conversion rate of offers.
- Use precision and recall to decide the size of the campaign: high precision = fewer false positives (cost-controlled), high recall = more churners reached.

## Demo script (30–60s)
1. Explain objective: reduce churn by predicting churners.
2. Show Streamlit app, fill fields, click Predict.
3. Point at churn probability and SHAP explanation.
4. Explain a simple action: target top N high-risk customers with a $10 retention coupon; show expected ROI.

## Commit history
- chore: project skeleton
- feat: data loading and cleaning script
- feat: feature engineering pipeline
- feat: training pipeline with GridSearchCV
- test: add unit tests for data & model
- feat: streamlit demo app
- chore: add Dockerfile and CI workflow
- docs: add README and demo script
- fix: update requirements pin
- chore: license and finishing touches

## License
MIT (see LICENSE file)
