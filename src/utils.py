# src/utils.py
"""
Utility helpers — logging setup, gauge rendering, CSV helpers, etc.
"""

import io
import logging
import sys
from typing import Any, Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure root logger with a consistent format.

    Parameters
    ----------
    level : int
        Logging level (default INFO).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# ── Sample data ──────────────────────────────────────────────────────────────

def get_sample_customer() -> Dict[str, Any]:
    """Return a representative sample customer feature dictionary."""
    return {
        "gender": "Male",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 56.95,
        "TotalCharges": 683.40,
    }


# ── Gauge chart ──────────────────────────────────────────────────────────────

def plot_churn_gauge(probability: float) -> plt.Figure:
    """
    Render a half-donut gauge showing churn probability.

    Parameters
    ----------
    probability : float  [0, 1]

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={"aspect": "equal"})
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-0.2, 1.4)

    # Background arc (grey)
    theta = np.linspace(np.pi, 0, 200)
    ax.fill_between(np.cos(theta), np.sin(theta) * 0.6, np.sin(theta), color="#f0f0f0", zorder=1)

    # Colour zones
    zones = [(0, 0.40, "#2ecc71"), (0.40, 0.70, "#f39c12"), (0.70, 1.0, "#e74c3c")]
    for lo, hi, colour in zones:
        t = np.linspace(np.pi - lo * np.pi, np.pi - hi * np.pi, 100)
        ax.fill_between(np.cos(t), np.sin(t) * 0.6, np.sin(t), color=colour, zorder=2, alpha=0.85)

    # Needle
    angle = np.pi - probability * np.pi
    ax.annotate(
        "",
        xy=(0.75 * np.cos(angle), 0.75 * np.sin(angle)),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "-|>", "color": "#2c3e50", "lw": 2.5, "mutation_scale": 18},
        zorder=5,
    )
    ax.plot(0, 0, "o", color="#2c3e50", markersize=8, zorder=6)

    # Label
    ax.text(
        0, -0.15,
        f"{probability * 100:.1f}%",
        ha="center", va="center",
        fontsize=22, fontweight="bold",
        color="#2c3e50",
    )
    ax.text(0, -0.38, "Churn Probability", ha="center", fontsize=10, color="#7f8c8d")

    ax.axis("off")
    fig.tight_layout()
    return fig


# ── CSV helpers ──────────────────────────────────────────────────────────────

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def validate_batch_csv(df: pd.DataFrame, required_columns: list) -> tuple[bool, str]:
    """
    Validate that an uploaded CSV contains all required columns.

    Returns
    -------
    (is_valid, error_message)
    """
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    return True, ""


# ── Risk badge ───────────────────────────────────────────────────────────────

RISK_COLOURS = {
    "High": ("#e74c3c", "⚠️"),
    "Medium": ("#f39c12", "⚡"),
    "Low": ("#2ecc71", "✅"),
}


def risk_badge(level: str) -> str:
    """Return an HTML badge string for the given risk level."""
    colour, emoji = RISK_COLOURS.get(level, ("#95a5a6", "❓"))
    return (
        f'<span style="background:{colour};color:white;'
        f'padding:3px 10px;border-radius:12px;font-weight:bold;">'
        f"{emoji} {level} Risk</span>"
    )