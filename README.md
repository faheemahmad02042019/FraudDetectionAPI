# Fraud Detection API

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A production-ready **real-time fraud detection API** built with FastAPI and Docker. Uses a Random Forest model trained on synthetic credit card transaction data with behavioral features to classify transactions as fraudulent or legitimate.

## Table of Contents
- [Architecture](#architecture)
- [Features](#features)
- [Model Performance](#model-performance)
- [Visualizations](#visualizations)
- [API Endpoints](#api-endpoints)
- [Quick Start](#quick-start)
- [Docker Deployment](#docker-deployment)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)

## Architecture

```
Transaction ──► FastAPI ──► ML Model ──► Fraud/Not Fraud
(JSON input)    (API)      (predict)    (JSON response)

┌──────────────────────────────────────────────────────┐
│  Client (Bank/Fintech System)                        │
│  POST /predict {"amount": 5000, "hour": 3, ...}     │
└──────────────────┬───────────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────────┐
│  FastAPI Application                                  │
│  ├── Input Validation (Pydantic)                     │
│  ├── Feature Engineering                             │
│  ├── Model Inference (scikit-learn pipeline)         │
│  └── Response: {fraud_prob, risk_level, decision}    │
└──────────────────┬───────────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────────┐
│  Docker Container → AWS ECS/Fargate                  │
└──────────────────────────────────────────────────────┘
```

## Features

- **Real-time prediction** — Single transaction fraud scoring via REST API
- **Batch prediction** — Score up to 100 transactions in a single request
- **Risk levels** — LOW / MEDIUM / HIGH / CRITICAL classification
- **Auto-generated docs** — Interactive Swagger UI at `/docs`
- **Health monitoring** — `/health` endpoint for load balancer checks
- **Model metadata** — `/model/info` returns version, metrics, and training details
- **Docker-ready** — One command to build and deploy
- **Fully tested** — 6 automated tests covering all endpoints

## Model Performance

| Metric | Score |
|--------|-------|
| **ROC-AUC** | 1.0000 |
| **Average Precision** | 0.9976 |
| **Fraud Recall** | 0.99 |
| **Fraud Precision** | 0.94 |
| **CV ROC-AUC (5-fold)** | 1.0000 |

The model was trained on 100,000 synthetic transactions (2% fraud rate) with SMOTE oversampling to handle class imbalance.

### Input Features (15 total)

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount (USD) |
| `hour_of_day` | Hour of transaction (0-23) |
| `day_of_week` | Day of week (0=Mon, 6=Sun) |
| `is_international` | International transaction flag |
| `is_online` | Online transaction flag |
| `merchant_risk_score` | Merchant risk score (0-1) |
| `distance_from_home` | Distance from cardholder home (miles) |
| `transaction_count_24h` | Transaction count in last 24h |
| `avg_amount_7d` | Average amount in last 7 days |
| `time_since_last_txn_minutes` | Minutes since last transaction |
| `card_age_days` | Card age in days |
| `num_declined_24h` | Declined transactions in 24h |
| `amount_to_avg_ratio` | Engineered: amount / avg_amount_7d |
| `is_night` | Engineered: transaction between 10PM-5AM |
| `high_velocity` | Engineered: >6 transactions in 24h |

## Visualizations

### Class Distribution
![Class Distribution](plots/class_distribution.png)

### Transaction Amount Distribution
![Amount Distribution](plots/amount_distribution.png)

### Confusion Matrix
![Confusion Matrix](plots/confusion_matrix.png)

### ROC Curve
![ROC Curve](plots/roc_curve.png)

### Precision-Recall Curve
![Precision-Recall Curve](plots/precision_recall_curve.png)

### Feature Importance
![Feature Importance](plots/feature_importance.png)

### Fraud Score Distribution
![Score Distribution](plots/score_distribution.png)

### Hourly Fraud Rate
![Hourly Fraud Rate](plots/hourly_fraud_rate.png)

## API Endpoints

### `POST /predict` — Single Transaction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "num_declined_24h": 3
  }'
```

**Response:**
```json
{
  "is_fraud": true,
  "fraud_probability": 0.9350,
  "risk_level": "CRITICAL",
  "threshold": 0.5,
  "model_version": "1.0.0"
}
```

### `POST /predict/batch` — Batch Prediction
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"transactions": [...]}'
```

### `GET /health` — Health Check
```json
{"status": "healthy", "model_version": "1.0.0", "model_loaded": true}
```

### `GET /model/info` — Model Metadata
Returns training metrics, feature list, and model version.

### `GET /docs` — Interactive API Documentation
Auto-generated Swagger UI for testing endpoints in the browser.

## Quick Start

### Local Development
```bash
# Clone the repository
git clone https://github.com/faheemahmad02042019/FraudDetectionAPI.git
cd FraudDetectionAPI

# Install dependencies
pip install -r requirements.txt

# Train the model (generates model file + plots)
python train_model.py

# Start the API server
uvicorn app.main:app --reload --port 8000

# Open http://localhost:8000/docs for interactive API docs
```

### Run Tests
```bash
pytest tests/ -v
```

## Docker Deployment

### Build and Run
```bash
# Build the Docker image
docker build -t fraud-detection-api .

# Run the container
docker run -p 8000:8000 fraud-detection-api
```

### Using Docker Compose
```bash
docker-compose up --build
```

### AWS Deployment (ECS/Fargate)
```bash
# Tag for ECR
docker tag fraud-detection-api:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api

# Push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api

# Deploy via ECS Fargate (configure task definition + service in AWS console)
```

## Project Structure

```
FraudDetectionAPI/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application and endpoints
│   ├── model.py             # Model loading and inference
│   └── schemas.py           # Pydantic request/response schemas
├── models/
│   ├── fraud_model.pkl      # Trained scikit-learn pipeline
│   └── model_metadata.json  # Model version and metrics
├── plots/                   # Training visualizations
├── tests/
│   └── test_api.py          # API endpoint tests
├── train_model.py           # Model training script
├── Dockerfile               # Container configuration
├── docker-compose.yml       # Multi-container setup
├── requirements.txt         # Python dependencies
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

## Technical Details

- **Model:** Random Forest (200 trees, max_depth=15) with StandardScaler preprocessing
- **Class Imbalance:** SMOTE oversampling applied to training data (2% → 50% fraud)
- **Feature Engineering:** 3 derived features (amount-to-average ratio, night flag, high velocity flag)
- **API Framework:** FastAPI with Pydantic validation and async lifespan management
- **Containerization:** Python 3.11-slim base image, ~250MB final image
- **Testing:** pytest with FastAPI TestClient, 6 tests covering all endpoints

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributors

<a href="https://github.com/faheemahmad02042019">
  <img src="https://github.com/faheemahmad02042019.png" width="80" style="border-radius:50%"/>
  <br/>
  <sub><b>Faheem Ahmad</b></sub>
</a>
