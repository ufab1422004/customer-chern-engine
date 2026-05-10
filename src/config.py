# src/config.py
"""
Configuration module for the Customer Churn Prediction Engine.
Centralizes all paths, constants, and model parameters.
"""

import os
from pathlib import Path

# ── Project root ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent

# ── Data ────────────────────────────────────────────────────────────────────
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "telecom_churn.csv"

# ── Models ──────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "churn_model.pkl"
PIPELINE_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"

# ── Reports ─────────────────────────────────────────────────────────────────
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ── Target column ───────────────────────────────────────────────────────────
TARGET_COLUMN = "Churn"

# ── Feature definitions ─────────────────────────────────────────────────────
NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# ── Model hyperparameters ────────────────────────────────────────────────────
XGBOOST_PARAMS: dict = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

# ── Churn probability threshold ──────────────────────────────────────────────
CHURN_THRESHOLD: float = 0.5

# ── SHAP sample size (keep small for free-tier memory) ───────────────────────
SHAP_SAMPLE_SIZE: int = 100

# ── Ensure directories exist ─────────────────────────────────────────────────
for _dir in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)