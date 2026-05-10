# src/preprocessing.py
"""
Data preprocessing module.

Builds a reusable Scikit-learn Pipeline that handles:
- Missing values (SimpleImputer)
- Categorical encoding (OneHotEncoder)
- Numerical scaling (StandardScaler)
- Combined via ColumnTransformer
"""

import logging
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PIPELINE_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)


# ── Dataset loading ──────────────────────────────────────────────────────────

def load_raw_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the raw telecom churn CSV dataset.

    Parameters
    ----------
    path : str | None
        Override path for the CSV file. Defaults to RAW_DATA_PATH.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    csv_path = path or RAW_DATA_PATH

    # Auto-generate dataset if file is missing or empty
    if not Path(csv_path).exists() or Path(csv_path).stat().st_size < 100:
        logger.warning("Dataset not found or empty at %s — generating synthetic data …", csv_path)
        _generate_and_save_dataset(csv_path)

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("Dataset shape: %s", df.shape)
    return df


def _generate_and_save_dataset(csv_path) -> None:
    """
    Generate a synthetic telecom churn dataset and save it to csv_path.
    Called automatically when the CSV is missing or empty.
    """
    import urllib.request

    # First try to download the real IBM dataset
    url = (
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
        "/master/data/Telco-Customer-Churn.csv"
    )
    try:
        logger.info("Attempting to download dataset from IBM GitHub …")
        urllib.request.urlretrieve(url, csv_path)
        # Verify it downloaded correctly
        df_check = pd.read_csv(csv_path)
        if len(df_check) > 100:
            logger.info("Real dataset downloaded successfully (%d rows).", len(df_check))
            return
    except Exception as exc:
        logger.warning("Download failed (%s). Falling back to synthetic data …", exc)

    # Fallback: generate synthetic data
    logger.info("Generating synthetic telecom churn dataset (7,043 rows) …")
    rng = np.random.default_rng(42)
    n = 7043

    tenure = rng.integers(0, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21],
    )
    security = rng.choice(["No", "Yes", "No internet service"], n, p=[0.50, 0.29, 0.21])
    support  = rng.choice(["No", "Yes", "No internet service"], n, p=[0.49, 0.29, 0.22])
    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])

    monthly_charges = (
        20
        + (internet == "Fiber optic") * 40
        + (internet == "DSL") * 20
        + (contract == "Month-to-month") * 10
        + rng.uniform(0, 25, n)
    ).round(2)
    total_charges = (tenure * monthly_charges + rng.normal(0, 30, n)).clip(0).round(2)

    logit = (
        -1.5
        + (contract == "Month-to-month") * 1.8
        + (contract == "One year") * 0.6
        + (internet == "Fiber optic") * 0.8
        + (payment == "Electronic check") * 0.6
        + (security == "No") * 0.5
        + (support == "No") * 0.5
        + (paperless == "Yes") * 0.3
        - tenure * 0.04
        + rng.normal(0, 0.5, n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob).astype(bool)

    df = pd.DataFrame({
        "customerID":      [f"CUST-{i:05d}" for i in range(n)],
        "gender":          rng.choice(["Male", "Female"], n),
        "SeniorCitizen":   rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner":         rng.choice(["Yes", "No"], n, p=[0.48, 0.52]),
        "Dependents":      rng.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "tenure":          tenure,
        "PhoneService":    rng.choice(["Yes", "No"], n, p=[0.90, 0.10]),
        "MultipleLines":   rng.choice(["No", "Yes", "No phone service"], n, p=[0.42, 0.48, 0.10]),
        "InternetService": internet,
        "OnlineSecurity":  security,
        "OnlineBackup":    rng.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "DeviceProtection":rng.choice(["No", "Yes", "No internet service"], n, p=[0.44, 0.34, 0.22]),
        "TechSupport":     support,
        "StreamingTV":     rng.choice(["No", "Yes", "No internet service"], n, p=[0.40, 0.39, 0.21]),
        "StreamingMovies": rng.choice(["No", "Yes", "No internet service"], n, p=[0.40, 0.39, 0.21]),
        "Contract":        contract,
        "PaperlessBilling":paperless,
        "PaymentMethod":   payment,
        "MonthlyCharges":  monthly_charges,
        "TotalCharges":    total_charges.astype(str),
        "Churn":           np.where(churn, "Yes", "No"),
    })

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info("Synthetic dataset saved to %s (%d rows, %.0f%% churn rate).",
                csv_path, len(df), churn.mean() * 100)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform minimal, safe cleaning on the raw DataFrame.

    Steps
    -----
    1. Strip whitespace from ``customerID`` if present.
    2. Convert ``TotalCharges`` to float (it ships as object in WA018).
    3. Convert ``SeniorCitizen`` to string so it's treated as categorical.
    4. Convert ``Churn`` Yes/No → 1/0.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    df = df.copy()

    # Drop customerID if present (not a feature)
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # TotalCharges sometimes contains spaces → convert to NaN, then float
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # SeniorCitizen is 0/1 integer — treat as categorical string
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    # Encode target
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    logger.info("Cleaned data shape: %s", df.shape)
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split a cleaned DataFrame into X (features) and y (target).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        Feature matrix X and target vector y.
    """
    available_features = [c for c in ALL_FEATURES if c in df.columns]
    X = df[available_features]
    y = df[TARGET_COLUMN]
    logger.info("Features: %d  |  Target distribution:\n%s", len(available_features), y.value_counts())
    return X, y


# ── Pipeline construction ────────────────────────────────────────────────────

def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Build a lightweight Scikit-learn ColumnTransformer pipeline.

    Numerical pipeline  : median imputation → standard scaling
    Categorical pipeline: constant imputation ('missing') → one-hot encoding

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer.
    """
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Only include features that are expected in the dataset
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    logger.info("Preprocessing pipeline built successfully.")
    return preprocessor


# ── Persistence helpers ──────────────────────────────────────────────────────

def save_pipeline(pipeline: ColumnTransformer, path: str | None = None) -> None:
    """Serialise the fitted preprocessing pipeline to disk with joblib."""
    out = path or PIPELINE_PATH
    joblib.dump(pipeline, out)
    logger.info("Pipeline saved to %s", out)


def load_pipeline(path: str | None = None) -> ColumnTransformer:
    """Deserialise the preprocessing pipeline from disk."""
    src = path or PIPELINE_PATH
    logger.info("Loading pipeline from %s", src)
    return joblib.load(src)


def preprocess_input(df: pd.DataFrame, pipeline: ColumnTransformer) -> np.ndarray:
    """
    Apply the fitted pipeline to a raw input DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input (must contain expected feature columns).
    pipeline : ColumnTransformer
        Already-fitted preprocessing pipeline.

    Returns
    -------
    np.ndarray
        Transformed feature matrix ready for model inference.
    """
    # Ensure SeniorCitizen is string
    if "SeniorCitizen" in df.columns:
        df = df.copy()
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    # TotalCharges numeric coercion
    if "TotalCharges" in df.columns:
        df = df.copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return pipeline.transform(df)