from fastapi import FastAPI
import pandas as pd
import joblib

from pathlib import Path
from app.schema import TransactionInput, PredictionResponse


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.joblib"


# Load model and threshold
model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)


# Create FastAPI application
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting potentially fraudulent credit card transactions.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Detection API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_transaction(transaction: TransactionInput):

    input_data = pd.DataFrame(
        [transaction.model_dump()]
    )

    fraud_probability = float(
        model.predict_proba(input_data)[0][1]
    )

    prediction = int(
        fraud_probability >= threshold
    )

    label = "Fraud" if prediction == 1 else "Legitimate"

    return PredictionResponse(
        fraud_probability=fraud_probability,
        prediction=prediction,
        label=label
    )