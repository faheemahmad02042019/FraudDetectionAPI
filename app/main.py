"""
Fraud Detection API
Real-time credit card fraud detection using machine learning.
"""

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from app.schemas import (
    TransactionRequest,
    PredictionResponse,
    HealthResponse,
    BatchRequest,
    BatchResponse,
)
from app.model import fraud_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    fraud_model.load()
    print(f"Model loaded: v{fraud_model.metadata['model_version']}")
    yield


app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Real-time credit card fraud detection using a Random Forest model "
        "trained on transaction behavioral features. Returns fraud probability, "
        "risk level, and binary classification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Check API and model health status."""
    return HealthResponse(
        status="healthy",
        model_version=fraud_model.metadata.get("model_version", "unknown"),
        model_loaded=fraud_model.model is not None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_fraud(transaction: TransactionRequest):
    """
    Predict whether a single transaction is fraudulent.

    Returns fraud probability, risk level (LOW/MEDIUM/HIGH/CRITICAL),
    and binary fraud classification.
    """
    try:
        features = transaction.model_dump()
        result = fraud_model.predict(features)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
def predict_batch(batch: BatchRequest):
    """
    Predict fraud for a batch of transactions.

    Accepts up to 100 transactions at once and returns predictions for each.
    """
    if len(batch.transactions) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 transactions per batch")

    predictions = []
    flagged = 0
    for txn in batch.transactions:
        features = txn.model_dump()
        result = fraud_model.predict(features)
        predictions.append(PredictionResponse(**result))
        if result["is_fraud"]:
            flagged += 1

    return BatchResponse(
        predictions=predictions,
        total_transactions=len(predictions),
        flagged_fraud=flagged,
    )


@app.get("/model/info", tags=["System"])
def model_info():
    """Return model metadata and performance metrics."""
    return fraud_model.metadata
