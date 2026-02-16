"""
Train a fraud detection model on synthetic credit card transaction data.
Saves the trained model and preprocessing pipeline for API serving.
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
)
from imblearn.over_sampling import SMOTE
from datetime import datetime

RANDOM_STATE = 42
MODEL_DIR = "models"
PLOT_DIR = "plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def generate_synthetic_data(n_samples=100000):
    """Generate realistic synthetic credit card transaction data."""
    np.random.seed(RANDOM_STATE)

    fraud_ratio = 0.02
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        "amount": np.random.lognormal(mean=3.5, sigma=1.2, size=n_legit),
        "hour_of_day": np.random.choice(range(24), size=n_legit, p=np.array([
            1, 1, 1, 1, 1, 2, 3, 5,
            7, 8, 8, 8, 8, 7, 6, 5,
            4, 5, 5, 4, 3, 3, 2, 2,
        ]) / 100),
        "day_of_week": np.random.choice(range(7), size=n_legit),
        "is_international": np.random.choice([0, 1], size=n_legit, p=[0.85, 0.15]),
        "is_online": np.random.choice([0, 1], size=n_legit, p=[0.6, 0.4]),
        "merchant_risk_score": np.random.beta(2, 8, size=n_legit),
        "distance_from_home": np.random.exponential(scale=20, size=n_legit),
        "transaction_count_24h": np.random.poisson(lam=3, size=n_legit),
        "avg_amount_7d": np.random.lognormal(mean=3.5, sigma=0.8, size=n_legit),
        "time_since_last_txn_minutes": np.random.exponential(scale=120, size=n_legit),
        "card_age_days": np.random.uniform(30, 3650, size=n_legit),
        "num_declined_24h": np.random.choice([0, 1, 2], size=n_legit, p=[0.9, 0.08, 0.02]),
        "is_fraud": 0,
    })

    # Fraudulent transactions (different distributions)
    fraud = pd.DataFrame({
        "amount": np.random.lognormal(mean=5.5, sigma=1.5, size=n_fraud),
        "hour_of_day": np.random.choice(range(24), size=n_fraud, p=[
            0.06, 0.07, 0.08, 0.08, 0.07, 0.05, 0.03, 0.02,
            0.02, 0.02, 0.02, 0.02, 0.02, 0.03, 0.03, 0.03,
            0.04, 0.04, 0.04, 0.04, 0.05, 0.05, 0.05, 0.04,
        ]),
        "day_of_week": np.random.choice(range(7), size=n_fraud),
        "is_international": np.random.choice([0, 1], size=n_fraud, p=[0.5, 0.5]),
        "is_online": np.random.choice([0, 1], size=n_fraud, p=[0.25, 0.75]),
        "merchant_risk_score": np.random.beta(6, 4, size=n_fraud),
        "distance_from_home": np.random.exponential(scale=150, size=n_fraud),
        "transaction_count_24h": np.random.poisson(lam=8, size=n_fraud),
        "avg_amount_7d": np.random.lognormal(mean=3.0, sigma=1.0, size=n_fraud),
        "time_since_last_txn_minutes": np.random.exponential(scale=15, size=n_fraud),
        "card_age_days": np.random.uniform(1, 365, size=n_fraud),
        "num_declined_24h": np.random.choice([0, 1, 2, 3], size=n_fraud, p=[0.3, 0.3, 0.25, 0.15]),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)

    # Engineered features
    df["amount_to_avg_ratio"] = df["amount"] / (df["avg_amount_7d"] + 1)
    df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype(int)
    df["high_velocity"] = (df["transaction_count_24h"] > 6).astype(int)

    return df


def create_plots(df, y_test, y_pred, y_proba, model, feature_names):
    """Generate all visualization plots."""
    sns.set_theme(style="whitegrid")

    # 1. Class Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["is_fraud"].value_counts()
    bars = ax.bar(["Legitimate", "Fraud"], counts.values, color=["#2ecc71", "#e74c3c"])
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                f"{count:,}\n({count/len(df)*100:.2f}%)", ha="center", fontsize=11)
    ax.set_title("Transaction Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Amount Distribution by Class
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df[df["is_fraud"] == 0]["amount"].clip(upper=2000), bins=80, alpha=0.6, label="Legitimate", color="#2ecc71")
    ax.hist(df[df["is_fraud"] == 1]["amount"].clip(upper=2000), bins=80, alpha=0.6, label="Fraud", color="#e74c3c")
    ax.set_title("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")
    ax.set_xlabel("Amount ($)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/amount_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"], ax=ax, annot_kws={"size": 14})
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#3498db", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="#e67e22", lw=2, label=f"PR Curve (AP = {avg_prec:.4f})")
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/precision_recall_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 6. Feature Importance
    importances = model.named_steps["classifier"].feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    feat_imp.plot(kind="barh", color="#3498db", ax=ax)
    ax.set_title("Feature Importance (Random Forest)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 7. Fraud Score Distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(y_proba[y_test == 0], bins=50, alpha=0.6, label="Legitimate", color="#2ecc71")
    ax.hist(y_proba[y_test == 1], bins=50, alpha=0.6, label="Fraud", color="#e74c3c")
    ax.set_title("Fraud Probability Score Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Fraud Probability")
    ax.set_ylabel("Count")
    ax.legend()
    ax.axvline(x=0.5, color="black", linestyle="--", alpha=0.5, label="Threshold (0.5)")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/score_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 8. Hourly Fraud Pattern
    hourly = df.groupby("hour_of_day")["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(hourly.index, hourly.values, color="#9b59b6")
    ax.set_title("Fraud Rate by Hour of Day", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_xticks(range(24))
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/hourly_fraud_rate.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"All plots saved to {PLOT_DIR}/")


def main():
    print("=" * 60)
    print("FRAUD DETECTION MODEL TRAINING")
    print("=" * 60)

    # Generate data
    print("\n1. Generating synthetic transaction data...")
    df = generate_synthetic_data(n_samples=100000)
    print(f"   Dataset: {len(df):,} transactions ({df['is_fraud'].sum():,} fraud, {df['is_fraud'].mean()*100:.2f}%)")

    # Prepare features
    feature_cols = [
        "amount", "hour_of_day", "day_of_week", "is_international", "is_online",
        "merchant_risk_score", "distance_from_home", "transaction_count_24h",
        "avg_amount_7d", "time_since_last_txn_minutes", "card_age_days",
        "num_declined_24h", "amount_to_avg_ratio", "is_night", "high_velocity",
    ]
    X = df[feature_cols]
    y = df["is_fraud"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"   Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Apply SMOTE on training data
    print("\n2. Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"   After SMOTE - Legit: {(y_train_res==0).sum():,} | Fraud: {(y_train_res==1).sum():,}")

    # Build pipeline
    print("\n3. Training Random Forest model...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train_res, y_train_res)

    # Evaluate
    print("\n4. Evaluating model...")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud'])}")
    print(f"   ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"   Average Precision: {average_precision_score(y_test, y_proba):.4f}")

    # Cross-validation
    print("\n5. Cross-validation (5-fold)...")
    cv_scores = cross_val_score(pipeline, X_train_res, y_train_res, cv=5, scoring="roc_auc")
    print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Save model
    print("\n6. Saving model artifacts...")
    model_path = os.path.join(MODEL_DIR, "fraud_model.pkl")
    joblib.dump(pipeline, model_path)
    print(f"   Model saved: {model_path}")

    # Save metadata
    metadata = {
        "model_version": "1.0.0",
        "trained_at": datetime.now().isoformat(),
        "features": feature_cols,
        "n_training_samples": len(X_train_res),
        "n_test_samples": len(X_test),
        "metrics": {
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            "avg_precision": round(average_precision_score(y_test, y_proba), 4),
            "cv_roc_auc_mean": round(cv_scores.mean(), 4),
        },
        "threshold": 0.5,
    }
    meta_path = os.path.join(MODEL_DIR, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"   Metadata saved: {meta_path}")

    # Generate plots
    print("\n7. Generating visualizations...")
    create_plots(df, y_test, y_pred, y_proba, pipeline, feature_cols)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
