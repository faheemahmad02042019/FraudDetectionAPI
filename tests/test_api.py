"""Tests for the Fraud Detection API endpoints."""

import os
import sys
import pytest

# Ensure we're in the project root for model path resolution
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app.model import fraud_model
from app.main import app

# Load model before tests
fraud_model.load()

client = TestClient(app)

SAMPLE_LEGIT = {
    "amount": 45.00,
    "hour_of_day": 14,
    "day_of_week": 2,
    "is_international": 0,
    "is_online": 0,
    "merchant_risk_score": 0.1,
    "distance_from_home": 3.0,
    "transaction_count_24h": 2,
    "avg_amount_7d": 50.0,
    "time_since_last_txn_minutes": 120.0,
    "card_age_days": 1200.0,
    "num_declined_24h": 0,
}

SAMPLE_FRAUD = {
    "amount": 4500.00,
    "hour_of_day": 3,
    "day_of_week": 6,
    "is_international": 1,
    "is_online": 1,
    "merchant_risk_score": 0.85,
    "distance_from_home": 500.0,
    "transaction_count_24h": 12,
    "avg_amount_7d": 80.0,
    "time_since_last_txn_minutes": 2.0,
    "card_age_days": 15.0,
    "num_declined_24h": 3,
}


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_predict_legit():
    response = client.post("/predict", json=SAMPLE_LEGIT)
    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert data["fraud_probability"] < 0.5


def test_predict_fraud():
    response = client.post("/predict", json=SAMPLE_FRAUD)
    assert response.status_code == 200
    data = response.json()
    assert data["fraud_probability"] > 0.5
    assert data["risk_level"] in ["HIGH", "CRITICAL"]


def test_predict_invalid_input():
    response = client.post("/predict", json={"amount": -100})
    assert response.status_code == 422


def test_batch_predict():
    response = client.post("/predict/batch", json={
        "transactions": [SAMPLE_LEGIT, SAMPLE_FRAUD]
    })
    assert response.status_code == 200
    data = response.json()
    assert data["total_transactions"] == 2
    assert data["flagged_fraud"] >= 1


def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_version" in data
    assert "metrics" in data
