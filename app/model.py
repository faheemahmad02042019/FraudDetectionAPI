"""Load and serve the trained fraud detection model."""

import joblib
import json
import numpy as np
import os

MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_model.pkl")
METADATA_PATH = os.getenv("METADATA_PATH", "models/model_metadata.json")


class FraudDetectionModel:
    """Wrapper around the trained sklearn pipeline."""

    def __init__(self):
        self.model = None
        self.metadata = None
        self.feature_names = None

    def load(self):
        """Load model and metadata from disk."""
        self.model = joblib.load(MODEL_PATH)
        with open(METADATA_PATH, "r") as f:
            self.metadata = json.load(f)
        self.feature_names = self.metadata["features"]

    def predict(self, features: dict) -> dict:
        """Run prediction on a single transaction."""
        # Engineer additional features
        features["amount_to_avg_ratio"] = features["amount"] / (features["avg_amount_7d"] + 1)
        features["is_night"] = int(features["hour_of_day"] >= 22 or features["hour_of_day"] <= 5)
        features["high_velocity"] = int(features["transaction_count_24h"] > 6)

        # Build feature array in correct order
        X = np.array([[features[f] for f in self.feature_names]])

        # Get prediction and probability
        fraud_probability = float(self.model.predict_proba(X)[0][1])
        threshold = self.metadata.get("threshold", 0.5)
        is_fraud = fraud_probability >= threshold

        # Assign risk level
        if fraud_probability < 0.3:
            risk_level = "LOW"
        elif fraud_probability < 0.6:
            risk_level = "MEDIUM"
        elif fraud_probability < 0.85:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"

        return {
            "is_fraud": is_fraud,
            "fraud_probability": round(fraud_probability, 4),
            "risk_level": risk_level,
            "threshold": threshold,
            "model_version": self.metadata.get("model_version", "unknown"),
        }


# Singleton instance
fraud_model = FraudDetectionModel()
