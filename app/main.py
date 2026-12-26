import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from xgboost import XGBClassifier

from app.schemas import CustomerInput, PredictionOutput

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
THRESHOLD = 0.5

model = XGBClassifier()
model.load_model(MODEL_DIR / "xgb_churn.json")
with open(MODEL_DIR / "feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)

app = FastAPI(title="Churn Prediction API")


def to_model_features(customer: CustomerInput) -> pd.DataFrame:
    data = customer.model_dump()
    geography = data.pop("Geography")
    gender = data.pop("Gender")

    data["Geography_Germany"] = int(geography == "Germany")
    data["Geography_Spain"] = int(geography == "Spain")
    data["Gender_Male"] = int(gender == "Male")
    data["zero_balance"] = int(data["Balance"] == 0)

    return pd.DataFrame([data])[FEATURE_COLUMNS]


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    features = to_model_features(customer)
    probability = float(model.predict_proba(features)[0, 1])
    return PredictionOutput(
        churn_probability=round(probability, 4),
        churn_prediction=int(probability >= THRESHOLD),
        threshold=THRESHOLD,
    )