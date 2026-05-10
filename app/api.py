# app/api.py
"""
FastAPI backend for the Customer Churn Prediction Engine.

Endpoints
---------
GET  /health          → Service health check
POST /predict         → Single customer churn prediction
POST /predict/batch   → Batch prediction from JSON list
"""

import logging
import time
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import ALL_FEATURES, CHURN_THRESHOLD
from src.predict import load_model, predict_batch, predict_single
from src.preprocessing import load_pipeline
from src.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Lightweight churn prediction powered by XGBoost + SHAP.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy model loading ────────────────────────────────────────────────────────
# Models are loaded once on first request to keep startup time fast.

_model = None
_pipeline = None


def _get_model_and_pipeline():
    global _model, _pipeline
    if _model is None:
        logger.info("Loading model artifacts …")
        _model = load_model()
        _pipeline = load_pipeline()
        logger.info("Model artifacts loaded.")
    return _model, _pipeline


# ── Schemas ───────────────────────────────────────────────────────────────────

class CustomerFeatures(BaseModel):
    """Input schema for a single customer prediction."""

    gender: str = Field("Male", example="Male")
    SeniorCitizen: str = Field("0", example="0")
    Partner: str = Field("Yes", example="Yes")
    Dependents: str = Field("No", example="No")
    tenure: int = Field(12, ge=0, le=72, example=12)
    PhoneService: str = Field("Yes", example="Yes")
    MultipleLines: str = Field("No", example="No")
    InternetService: str = Field("DSL", example="DSL")
    OnlineSecurity: str = Field("No", example="No")
    OnlineBackup: str = Field("Yes", example="Yes")
    DeviceProtection: str = Field("No", example="No")
    TechSupport: str = Field("No", example="No")
    StreamingTV: str = Field("No", example="No")
    StreamingMovies: str = Field("No", example="No")
    Contract: str = Field("Month-to-month", example="Month-to-month")
    PaperlessBilling: str = Field("Yes", example="Yes")
    PaymentMethod: str = Field("Electronic check", example="Electronic check")
    MonthlyCharges: float = Field(56.95, ge=0, example=56.95)
    TotalCharges: float = Field(683.40, ge=0, example=683.40)


class PredictionResponse(BaseModel):
    """Output schema for a single prediction."""

    churn_prediction: int
    churn_probability: float
    risk_level: str
    threshold_used: float
    inference_time_ms: float


class BatchPredictionResponse(BaseModel):
    """Output schema for a batch prediction."""

    total_customers: int
    predicted_churners: int
    churn_rate_pct: float
    predictions: List[Dict[str, Any]]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
def health_check() -> Dict[str, str]:
    """
    Simple health check endpoint.

    Returns service status and version.
    """
    return {"status": "healthy", "version": "1.0.0", "model": "XGBoost"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """
    Predict churn probability for a single customer.

    Returns churn prediction (0/1), probability, and risk level.
    """
    try:
        model, pipeline = _get_model_and_pipeline()
        input_dict = customer.model_dump()

        t0 = time.perf_counter()
        result = predict_single(input_dict, model, pipeline, threshold=CHURN_THRESHOLD)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return PredictionResponse(
            **result,
            threshold_used=CHURN_THRESHOLD,
            inference_time_ms=round(elapsed_ms, 2),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal prediction error.") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch_endpoint(customers: List[CustomerFeatures]) -> BatchPredictionResponse:
    """
    Predict churn for a list of customers (max 500).

    Returns aggregated stats and per-customer predictions.
    """
    if len(customers) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 customers per batch request.")

    try:
        model, pipeline = _get_model_and_pipeline()
        data = [c.model_dump() for c in customers]
        df = pd.DataFrame(data)

        result_df = predict_batch(df, model, pipeline)

        predictions = result_df[["churn_prediction", "churn_probability", "risk_level"]].to_dict(
            orient="records"
        )
        n_churners = int(result_df["churn_prediction"].sum())

        return BatchPredictionResponse(
            total_customers=len(customers),
            predicted_churners=n_churners,
            churn_rate_pct=round(n_churners / len(customers) * 100, 2),
            predictions=predictions,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal batch prediction error.") from exc