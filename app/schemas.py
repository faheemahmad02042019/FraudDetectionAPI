"""Pydantic models for request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional


class TransactionRequest(BaseModel):
    """Input schema for a single transaction prediction."""

    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour of transaction (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    is_international: int = Field(..., ge=0, le=1, description="1 if international transaction")
    is_online: int = Field(..., ge=0, le=1, description="1 if online transaction")
    merchant_risk_score: float = Field(..., ge=0, le=1, description="Merchant risk score (0-1)")
    distance_from_home: float = Field(..., ge=0, description="Distance from home in miles")
    transaction_count_24h: int = Field(..., ge=0, description="Number of transactions in last 24h")
    avg_amount_7d: float = Field(..., ge=0, description="Average transaction amount in last 7 days")
    time_since_last_txn_minutes: float = Field(..., ge=0, description="Minutes since last transaction")
    card_age_days: float = Field(..., ge=0, description="Card age in days")
    num_declined_24h: int = Field(..., ge=0, description="Number of declined transactions in 24h")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "amount": 450.00,
                    "hour_of_day": 14,
                    "day_of_week": 2,
                    "is_international": 0,
                    "is_online": 1,
                    "merchant_risk_score": 0.15,
                    "distance_from_home": 5.2,
                    "transaction_count_24h": 3,
                    "avg_amount_7d": 120.50,
                    "time_since_last_txn_minutes": 45.0,
                    "card_age_days": 730.0,
                    "num_declined_24h": 0,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Output schema for fraud prediction."""

    is_fraud: bool = Field(..., description="Whether the transaction is predicted as fraud")
    fraud_probability: float = Field(..., description="Probability of fraud (0-1)")
    risk_level: str = Field(..., description="Risk level: LOW, MEDIUM, HIGH, CRITICAL")
    threshold: float = Field(..., description="Decision threshold used")
    model_version: str = Field(..., description="Model version used for prediction")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_version: str
    model_loaded: bool


class BatchRequest(BaseModel):
    """Batch prediction request."""

    transactions: list[TransactionRequest]


class BatchResponse(BaseModel):
    """Batch prediction response."""

    predictions: list[PredictionResponse]
    total_transactions: int
    flagged_fraud: int
