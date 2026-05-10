#!/usr/bin/env python3
# main.py
"""
CLI entry point for the Customer Churn Prediction Engine.

Usage
-----
    python main.py train          # Train and save model artifacts
    python main.py predict        # Run a sample single prediction
    python main.py api            # Start the FastAPI server
    python main.py app            # Start the Streamlit dashboard
"""

import argparse
import logging
import sys
import warnings

warnings.filterwarnings("ignore")

from src.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def cmd_train(args: argparse.Namespace) -> None:
    """Train XGBoost model and save artifacts."""
    from src.predict import train_model, train_baseline

    logger.info("Training XGBoost model …")
    metrics = train_model()
    logger.info("XGBoost  | Accuracy: %.4f  ROC-AUC: %.4f", metrics["accuracy"], metrics["roc_auc"])

    logger.info("Training Logistic Regression baseline …")
    base = train_baseline()
    logger.info("Baseline | Accuracy: %.4f  ROC-AUC: %.4f", base["accuracy"], base["roc_auc"])

    if metrics["roc_auc"] < 0.75:
        logger.warning(
            "ROC-AUC (%.4f) is below 0.75 — this may indicate a small or synthetic dataset.",
            metrics["roc_auc"],
        )


def cmd_predict(args: argparse.Namespace) -> None:
    """Run a single prediction using the saved model."""
    from src.predict import load_model, predict_single
    from src.preprocessing import load_pipeline
    from src.utils import get_sample_customer

    model = load_model()
    pipeline = load_pipeline()
    customer = get_sample_customer()

    result = predict_single(customer, model, pipeline)
    logger.info("=" * 40)
    logger.info("Sample Customer Prediction")
    logger.info("  Churn Prediction : %s", "YES" if result["churn_prediction"] else "NO")
    logger.info("  Churn Probability: %.2f%%", result["churn_probability"] * 100)
    logger.info("  Risk Level       : %s", result["risk_level"])


def cmd_api(args: argparse.Namespace) -> None:
    """Start the FastAPI backend server."""
    import uvicorn
    logger.info("Starting FastAPI server on http://0.0.0.0:8000 …")
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False, log_level="info")


def cmd_app(args: argparse.Namespace) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    logger.info("Starting Streamlit dashboard …")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/app.py", "--server.port", "8501"],
        check=True,
    )


# ── CLI parsing ──────────────────────────────────────────────────────────────

COMMANDS = {
    "train": cmd_train,
    "predict": cmd_predict,
    "api": cmd_api,
    "app": cmd_app,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="churn-engine",
        description="Customer Churn Prediction Engine — CLI",
    )
    parser.add_argument(
        "command",
        choices=list(COMMANDS.keys()),
        help="Command to run",
    )
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()