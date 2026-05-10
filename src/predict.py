# src/predict.py
"""
Prediction module.

Handles:
- Model training (run once locally)
- Model serialisation / loading
- Single and batch inference
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import (
    CHURN_THRESHOLD,
    MODEL_PATH,
    PIPELINE_PATH,
    XGBOOST_PARAMS,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    clean_data,
    load_pipeline,
    load_raw_data,
    preprocess_input,
    save_pipeline,
    split_features_target,
)

logger = logging.getLogger(__name__)


# ── Model training ───────────────────────────────────────────────────────────

def train_model(data_path: str | None = None) -> Dict:
    """
    Full training pipeline — run this once locally to generate model artifacts.

    Steps
    -----
    1. Load and clean raw data.
    2. Split into train / test sets (80/20, stratified).
    3. Fit preprocessing pipeline on training data.
    4. Train XGBoost classifier.
    5. Evaluate on test set.
    6. Persist model + pipeline to disk.

    Parameters
    ----------
    data_path : str | None
        Override CSV path. Uses config default when None.

    Returns
    -------
    dict
        Evaluation metrics: accuracy, roc_auc, classification_report.
    """
    logger.info("=" * 60)
    logger.info("Starting model training …")

    # 1. Load & clean
    df_raw = load_raw_data(data_path)
    df = clean_data(df_raw)

    # 2. Feature / target split
    X, y = split_features_target(df)

    # 3. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info("Train size: %d  |  Test size: %d", len(X_train), len(X_test))

    # 4. Preprocessing pipeline
    preprocessor = build_preprocessing_pipeline()
    X_train_tf = preprocessor.fit_transform(X_train)
    X_test_tf = preprocessor.transform(X_test)

    # 5. XGBoost classifier
    model = XGBClassifier(**XGBOOST_PARAMS)
    model.fit(
        X_train_tf,
        y_train,
        eval_set=[(X_test_tf, y_test)],
        verbose=False,
    )

    # 6. Evaluate
    y_pred = model.predict(X_test_tf)
    y_prob = model.predict_proba(X_test_tf)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "classification_report": classification_report(y_test, y_pred),
    }

    logger.info("Accuracy : %.4f", metrics["accuracy"])
    logger.info("ROC-AUC  : %.4f", metrics["roc_auc"])
    logger.info("\n%s", metrics["classification_report"])

    # 7. Persist
    save_pipeline(preprocessor)
    save_model(model)

    logger.info("Training complete. Artifacts saved.")
    return metrics


def train_baseline(data_path: str | None = None) -> Dict:
    """
    Train a Logistic Regression baseline model for comparison.

    Returns
    -------
    dict
        Evaluation metrics for the baseline.
    """
    df_raw = load_raw_data(data_path)
    df = clean_data(df_raw)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessing_pipeline()
    X_train_tf = preprocessor.fit_transform(X_train)
    X_test_tf = preprocessor.transform(X_test)

    baseline = LogisticRegression(max_iter=1000, random_state=42)
    baseline.fit(X_train_tf, y_train)

    y_pred = baseline.predict(X_test_tf)
    y_prob = baseline.predict_proba(X_test_tf)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "classification_report": classification_report(y_test, y_pred),
    }

    logger.info("[Baseline] Accuracy: %.4f  ROC-AUC: %.4f", metrics["accuracy"], metrics["roc_auc"])
    return metrics


# ── Persistence ──────────────────────────────────────────────────────────────

def save_model(model: XGBClassifier, path: str | None = None) -> None:
    """Serialise trained model to disk."""
    out = path or MODEL_PATH
    joblib.dump(model, out)
    logger.info("Model saved to %s", out)


def load_model(path: str | None = None) -> XGBClassifier:
    """Load model from disk. Raises FileNotFoundError if not found."""
    src = path or MODEL_PATH
    if not Path(src).exists():
        raise FileNotFoundError(
            f"Model not found at {src}. Run `python main.py train` first."
        )
    logger.info("Loading model from %s", src)
    return joblib.load(src)


# ── Inference ────────────────────────────────────────────────────────────────

def predict_single(
    input_data: Dict,
    model: XGBClassifier,
    pipeline,
    threshold: float = CHURN_THRESHOLD,
) -> Dict:
    """
    Predict churn for a single customer.

    Parameters
    ----------
    input_data : dict
        Feature dictionary (column name → value).
    model : XGBClassifier
    pipeline : fitted ColumnTransformer
    threshold : float

    Returns
    -------
    dict
        {churn_prediction, churn_probability, risk_level}
    """
    df = pd.DataFrame([input_data])
    X_tf = preprocess_input(df, pipeline)
    prob = float(model.predict_proba(X_tf)[0, 1])
    prediction = int(prob >= threshold)

    risk_level = (
        "High" if prob >= 0.70
        else "Medium" if prob >= 0.40
        else "Low"
    )

    return {
        "churn_prediction": prediction,
        "churn_probability": round(prob, 4),
        "risk_level": risk_level,
    }


def predict_batch(
    df: pd.DataFrame,
    model: XGBClassifier,
    pipeline,
    threshold: float = CHURN_THRESHOLD,
) -> pd.DataFrame:
    """
    Predict churn for a batch of customers.

    Parameters
    ----------
    df : pd.DataFrame
        Raw feature DataFrame (may contain extra columns).
    model : XGBClassifier
    pipeline : fitted ColumnTransformer
    threshold : float

    Returns
    -------
    pd.DataFrame
        Original DataFrame with appended prediction columns.
    """
    result = df.copy()
    X_tf = preprocess_input(df, pipeline)
    probs = model.predict_proba(X_tf)[:, 1]
    preds = (probs >= threshold).astype(int)

    result["churn_probability"] = probs.round(4)
    result["churn_prediction"] = preds
    result["risk_level"] = pd.cut(
        probs,
        bins=[-0.001, 0.40, 0.70, 1.001],
        labels=["Low", "Medium", "High"],
    )

    logger.info(
        "Batch prediction complete. Churn rate: %.1f%%",
        preds.mean() * 100,
    )
    return result


def get_feature_names(pipeline) -> List[str]:
    """
    Extract human-readable feature names from a fitted ColumnTransformer.

    Returns
    -------
    List[str]
    """
    names: List[str] = []
    for name, transformer, cols in pipeline.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "steps"):
            last_step = transformer.steps[-1][1]
            if hasattr(last_step, "get_feature_names_out"):
                names.extend(last_step.get_feature_names_out(cols).tolist())
            else:
                names.extend(cols if isinstance(cols, list) else list(cols))
        else:
            names.extend(cols if isinstance(cols, list) else list(cols))
    return names