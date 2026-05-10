# src/explainability.py
"""
SHAP-based explainability module.

Provides:
- SHAP summary plots (global feature importance)
- SHAP waterfall / force plots (individual explanations)
- Lightweight caching to reduce memory usage on free-tier hosts
"""

import logging
from functools import lru_cache
from typing import List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import SHAP_SAMPLE_SIZE

# Use non-interactive backend — safe for servers and Streamlit
matplotlib.use("Agg")

logger = logging.getLogger(__name__)


# ── Explainer construction ───────────────────────────────────────────────────

def build_explainer(model, X_background: np.ndarray) -> shap.TreeExplainer:
    """
    Build a cached SHAP TreeExplainer for XGBoost.

    Uses a small background sample to keep RAM usage low on free tiers.

    Parameters
    ----------
    model : XGBClassifier
        Fitted model.
    X_background : np.ndarray
        Background dataset (already preprocessed). A random sample of
        SHAP_SAMPLE_SIZE rows is used if larger.

    Returns
    -------
    shap.TreeExplainer
    """
    n = min(SHAP_SAMPLE_SIZE, X_background.shape[0])
    idx = np.random.choice(X_background.shape[0], n, replace=False)
    background = X_background[idx]

    logger.info("Building SHAP TreeExplainer with %d background samples.", n)
    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    return explainer


def compute_shap_values(
    explainer: shap.TreeExplainer,
    X: np.ndarray,
    max_samples: int = SHAP_SAMPLE_SIZE,
) -> np.ndarray:
    """
    Compute SHAP values for a (possibly large) array.

    Limits computation to ``max_samples`` rows to protect free-tier RAM.

    Parameters
    ----------
    explainer : shap.TreeExplainer
    X : np.ndarray
        Preprocessed feature matrix.
    max_samples : int

    Returns
    -------
    np.ndarray  shape (n_samples, n_features)
        SHAP values for the positive class (churn = 1).
    """
    n = min(max_samples, X.shape[0])
    X_sample = X[:n]

    logger.info("Computing SHAP values for %d samples.", n)
    shap_vals = explainer.shap_values(X_sample)

    # TreeExplainer returns list[array] for multi-class; take class-1 slice
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    return shap_vals


# ── Plotting helpers ─────────────────────────────────────────────────────────

def plot_summary(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: List[str],
    max_display: int = 15,
) -> plt.Figure:
    """
    Render a SHAP beeswarm summary plot.

    Parameters
    ----------
    shap_values : np.ndarray
    X_transformed : np.ndarray
    feature_names : List[str]
    max_display : int

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed[: shap_values.shape[0]],
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_type="dot",
    )
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: List[str],
    max_display: int = 15,
) -> plt.Figure:
    """
    Bar chart of mean |SHAP| feature importance.

    Parameters
    ----------
    shap_values : np.ndarray
    feature_names : List[str]
    max_display : int

    Returns
    -------
    matplotlib.figure.Figure
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    idx_sorted = np.argsort(mean_abs)[-max_display:]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [feature_names[i] for i in idx_sorted],
        mean_abs[idx_sorted],
        color="#e74c3c",
        edgecolor="white",
    )
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title("Feature Importance (SHAP)", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_single_explanation(
    explainer: shap.TreeExplainer,
    X_single: np.ndarray,
    feature_names: List[str],
) -> plt.Figure:
    """
    Waterfall plot for a single customer prediction.

    Parameters
    ----------
    explainer : shap.TreeExplainer
    X_single : np.ndarray  shape (1, n_features)
    feature_names : List[str]

    Returns
    -------
    matplotlib.figure.Figure
    """
    shap_vals = explainer(X_single)

    # Handle multi-output explainers
    if shap_vals.values.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    explanation = shap.Explanation(
        values=shap_vals.values[0],
        base_values=shap_vals.base_values[0] if shap_vals.base_values.ndim > 1 else shap_vals.base_values,
        data=X_single[0],
        feature_names=feature_names,
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(explanation, show=False, max_display=12)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def get_top_churn_drivers(
    shap_values_single: np.ndarray,
    feature_names: List[str],
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Return a ranked DataFrame of the top churn-driving features for one customer.

    Parameters
    ----------
    shap_values_single : np.ndarray  shape (n_features,)
    feature_names : List[str]
    top_n : int

    Returns
    -------
    pd.DataFrame  columns: [feature, shap_value, direction]
    """
    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values_single,
    })
    df["abs_shap"] = df["shap_value"].abs()
    df = df.nlargest(top_n, "abs_shap").copy()
    df["direction"] = df["shap_value"].apply(lambda v: "↑ Increases churn" if v > 0 else "↓ Decreases churn")
    return df[["feature", "shap_value", "direction"]].reset_index(drop=True)