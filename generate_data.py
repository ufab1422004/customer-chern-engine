"""
generate_data.py
----------------
Downloads the IBM Telco Customer Churn dataset and saves it locally.
Falls back to a synthetic dataset if the download fails.
"""

import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "telecom_churn.csv"


def generate_synthetic_data(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset that mirrors the WA_Fn-UseC_-Telco-Customer-Churn structure."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, n)
    monthly_charges = rng.uniform(18, 119, n).round(2)
    total_charges = (tenure * monthly_charges + rng.normal(0, 20, n)).clip(0).round(2)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21],
    )

    # Churn probability driven by features
    churn_prob = (
        0.1
        + (contract == "Month-to-month") * 0.25
        + (internet == "Fiber optic") * 0.15
        + (tenure < 12) * 0.20
        + rng.uniform(-0.05, 0.05, n)
    ).clip(0.02, 0.95)

    churn = rng.binomial(1, churn_prob).astype(bool)

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:05d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": rng.choice(["Yes", "No"], n, p=[0.48, 0.52]),
        "Dependents": rng.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], n, p=[0.90, 0.10]),
        "MultipleLines": rng.choice(["No", "Yes", "No phone service"], n, p=[0.42, 0.48, 0.10]),
        "InternetService": internet,
        "OnlineSecurity": rng.choice(["No", "Yes", "No internet service"], n, p=[0.50, 0.29, 0.21]),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "DeviceProtection": rng.choice(["No", "Yes", "No internet service"], n, p=[0.44, 0.34, 0.22]),
        "TechSupport": rng.choice(["No", "Yes", "No internet service"], n, p=[0.49, 0.29, 0.22]),
        "StreamingTV": rng.choice(["No", "Yes", "No internet service"], n, p=[0.40, 0.39, 0.21]),
        "StreamingMovies": rng.choice(["No", "Yes", "No internet service"], n, p=[0.40, 0.39, 0.21]),
        "Contract": contract,
        "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges.astype(str),  # intentionally object dtype as in original
        "Churn": np.where(churn, "Yes", "No"),
    })

    return df


if __name__ == "__main__":
    if DATA_PATH.exists():
        logger.info("Dataset already exists at %s", DATA_PATH)
        sys.exit(0)

    try:
        import urllib.request
        url = (
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
            "/master/data/Telco-Customer-Churn.csv"
        )
        logger.info("Downloading dataset from IBM GitHub …")
        urllib.request.urlretrieve(url, DATA_PATH)
        logger.info("Dataset saved to %s", DATA_PATH)
    except Exception as exc:
        logger.warning("Download failed (%s). Generating synthetic data …", exc)
        df = generate_synthetic_data()
        df.to_csv(DATA_PATH, index=False)
        logger.info("Synthetic dataset (%d rows) saved to %s", len(df), DATA_PATH)