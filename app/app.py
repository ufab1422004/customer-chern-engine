# app/app.py
"""
Streamlit dashboard for the Customer Churn Prediction Engine.

Features
--------
- Single customer prediction with churn probability gauge
- SHAP individual explanation (waterfall plot)
- Batch CSV prediction with download
- Global feature importance (SHAP summary)
- Model metrics display

Optimised for free-tier deployment:
- st.cache_resource  → model loaded once
- st.cache_data      → expensive computations cached
- Small SHAP sample sizes
"""

import io
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction Engine",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

import sys
from pathlib import Path

# Ensure project root is on path when run via `streamlit run app/app.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from src.explainability import (
    build_explainer,
    compute_shap_values,
    get_top_churn_drivers,
    plot_feature_importance,
    plot_single_explanation,
    plot_summary,
)
from src.predict import (
    get_feature_names,
    load_model,
    predict_batch,
    predict_single,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    clean_data,
    load_pipeline,
    load_raw_data,
    preprocess_input,
    split_features_target,
)
from src.utils import (
    dataframe_to_csv_bytes,
    get_sample_customer,
    plot_churn_gauge,
    risk_badge,
    validate_batch_csv,
)


# ── Resource caching ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model …")
def get_model_and_pipeline():
    """Load model and preprocessing pipeline once per session."""
    model = load_model()
    pipeline = load_pipeline()
    return model, pipeline


@st.cache_resource(show_spinner="Building SHAP explainer …")
def get_explainer_and_feature_names(_model, _pipeline):
    """
    Build SHAP explainer using training data background.
    Cached so it's only computed once per deployment.
    """
    df_raw = load_raw_data()
    df = clean_data(df_raw)
    X, _ = split_features_target(df)
    X_tf = _pipeline.transform(X)
    feat_names = get_feature_names(_pipeline)
    explainer = build_explainer(_model, X_tf)
    return explainer, feat_names, X_tf


# ── Custom CSS ────────────────────────────────────────────────────────────────

def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Main background */
        .stApp { background: #0f1117; }
        /* Sidebar */
        section[data-testid="stSidebar"] { background: #161b22; }
        /* Metric cards */
        [data-testid="metric-container"] {
            background: #1c2128;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 12px 16px;
        }
        /* Headers */
        h1, h2, h3 { color: #e6edf3 !important; }
        p, li, label { color: #8b949e !important; }
        /* Risk badges */
        .risk-badge { font-size: 0.95rem; font-weight: 600; }
        /* Section divider */
        hr { border-color: #30363d; }
        /* Download button */
        .stDownloadButton > button {
            background: #238636;
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 600;
        }
        .stDownloadButton > button:hover { background: #2ea043; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> str:
    """Render sidebar nav and return selected page."""
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center;padding:16px 0 8px">
              <span style="font-size:2.5rem">📡</span>
              <h2 style="color:#58a6ff;margin:4px 0 2px">Churn Engine</h2>
              <p style="font-size:0.78rem;color:#8b949e">Telecom · XGBoost · SHAP</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigate",
            ["🔮 Single Prediction", "📂 Batch Prediction", "📊 Model Insights", "ℹ️ About"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.75rem;color:#8b949e;line-height:1.6">
            <b style="color:#e6edf3">Stack</b><br>
            🤖 XGBoost 2.1<br>
            🔬 SHAP 0.46<br>
            ⚡ FastAPI 0.115<br>
            🎨 Streamlit 1.38<br>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_single_prediction(model, pipeline, explainer, feat_names, X_tf_bg):
    """Single customer prediction with SHAP explanation."""

    st.markdown("## 🔮 Single Customer Prediction")
    st.markdown("Fill in customer details to predict churn probability.")

    sample = get_sample_customer()
    with st.expander("ℹ️ Load sample customer", expanded=False):
        if st.button("Fill with sample data"):
            for k, v in sample.items():
                st.session_state[f"inp_{k}"] = v

    # ── Feature input form ───────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    def _get(key, default):
        return st.session_state.get(f"inp_{key}", default)

    with col1:
        st.markdown("**👤 Demographics**")
        gender = st.selectbox("Gender", ["Male", "Female"], index=0 if _get("gender", "Male") == "Male" else 1, key="inp_gender")
        senior = st.selectbox("Senior Citizen", ["0", "1"], index=0 if _get("SeniorCitizen", "0") == "0" else 1, key="inp_SeniorCitizen")
        partner = st.selectbox("Partner", ["Yes", "No"], key="inp_Partner")
        dependents = st.selectbox("Dependents", ["Yes", "No"], index=1, key="inp_Dependents")
        tenure = st.slider("Tenure (months)", 0, 72, int(_get("tenure", 12)), key="inp_tenure")

    with col2:
        st.markdown("**📞 Services**")
        phone = st.selectbox("Phone Service", ["Yes", "No"], key="inp_PhoneService")
        multi_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], key="inp_MultipleLines")
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="inp_InternetService")
        security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], key="inp_OnlineSecurity")
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"], key="inp_OnlineBackup")
        device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], key="inp_DeviceProtection")
        tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], key="inp_TechSupport")
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key="inp_StreamingTV")
        movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], key="inp_StreamingMovies")

    with col3:
        st.markdown("**💳 Billing**")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="inp_Contract")
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="inp_PaperlessBilling")
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            key="inp_PaymentMethod",
        )
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, float(_get("MonthlyCharges", 56.95)), 0.5, key="inp_MonthlyCharges")
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, float(_get("TotalCharges", 683.40)), 1.0, key="inp_TotalCharges")

    st.markdown("---")
    predict_btn = st.button("⚡ Predict Churn", type="primary", use_container_width=True)

    if predict_btn:
        input_data = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multi_lines, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }

        with st.spinner("Running inference …"):
            result = predict_single(input_data, model, pipeline)

        prob = result["churn_probability"]
        pred = result["churn_prediction"]
        risk = result["risk_level"]

        # ── Results ─────────────────────────────────────────────────────────
        r1, r2, r3 = st.columns([1, 1, 1])
        with r1:
            verdict = "🚨 Will Churn" if pred else "✅ Will Stay"
            colour = "#e74c3c" if pred else "#2ecc71"
            st.markdown(
                f"<h2 style='color:{colour};text-align:center'>{verdict}</h2>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='text-align:center'>{risk_badge(risk)}</div>",
                unsafe_allow_html=True,
            )

        with r2:
            fig = plot_churn_gauge(prob)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with r3:
            st.metric("Churn Probability", f"{prob * 100:.1f}%")
            st.metric("Risk Level", risk)
            st.metric("Prediction", "Churn" if pred else "Retain")

        # ── SHAP explanation ─────────────────────────────────────────────────
        st.markdown("### 🔬 Why this prediction?")
        with st.spinner("Computing SHAP values …"):
            df_single = pd.DataFrame([input_data])
            X_single = preprocess_input(df_single, pipeline)
            fig_wf = plot_single_explanation(explainer, X_single, feat_names)
            st.pyplot(fig_wf, use_container_width=True)
            plt.close(fig_wf)

            # Top drivers table
            import shap as _shap
            sv = explainer.shap_values(X_single)
            if isinstance(sv, list):
                sv = sv[1]
            drivers = get_top_churn_drivers(sv[0], feat_names)
            st.markdown("**Top churn drivers for this customer:**")
            st.dataframe(
                drivers.style.applymap(
                    lambda v: "color:#e74c3c" if "↑" in str(v) else "color:#2ecc71",
                    subset=["direction"],
                ),
                use_container_width=True,
            )


def page_batch_prediction(model, pipeline):
    """CSV upload → batch churn predictions → download."""
    st.markdown("## 📂 Batch Customer Prediction")
    st.markdown("Upload a CSV file with customer features to predict churn for multiple customers at once.")

    # Template download
    sample_df = pd.DataFrame([get_sample_customer()] * 5)
    st.download_button(
        "⬇️ Download CSV Template",
        data=dataframe_to_csv_bytes(sample_df),
        file_name="churn_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is None:
        st.info("Please upload a CSV file to continue.")
        return

    df_raw = pd.read_csv(uploaded)
    st.markdown(f"**Uploaded:** {len(df_raw):,} rows × {df_raw.shape[1]} columns")
    st.dataframe(df_raw.head(5), use_container_width=True)

    valid, err = validate_batch_csv(df_raw, ALL_FEATURES)
    if not valid:
        st.error(f"❌ {err}")
        return

    if st.button("⚡ Run Batch Prediction", type="primary"):
        with st.spinner("Running batch inference …"):
            result_df = predict_batch(df_raw, model, pipeline)

        # Summary stats
        n_churn = int(result_df["churn_prediction"].sum())
        rate = n_churn / len(result_df) * 100

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Customers", f"{len(result_df):,}")
        m2.metric("Predicted Churners", f"{n_churn:,}")
        m3.metric("Churn Rate", f"{rate:.1f}%")
        m4.metric("Customers Retained", f"{len(result_df) - n_churn:,}")

        # Risk distribution
        st.markdown("### Risk Distribution")
        risk_counts = result_df["risk_level"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3))
        colours = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}
        bars = ax.bar(
            risk_counts.index,
            risk_counts.values,
            color=[colours.get(str(l), "#95a5a6") for l in risk_counts.index],
        )
        for bar, val in zip(bars, risk_counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, str(val), ha="center", fontsize=11)
        ax.set_facecolor("#1c2128")
        fig.patch.set_facecolor("#1c2128")
        ax.tick_params(colors="#e6edf3")
        ax.set_ylabel("Customers", color="#8b949e")
        ax.spines[:].set_color("#30363d")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Results table
        st.markdown("### Prediction Results")
        display_cols = list(df_raw.columns) + ["churn_prediction", "churn_probability", "risk_level"]
        st.dataframe(result_df[display_cols].head(200), use_container_width=True)

        # Download
        st.download_button(
            "⬇️ Download Predictions CSV",
            data=dataframe_to_csv_bytes(result_df[display_cols]),
            file_name="churn_predictions.csv",
            mime="text/csv",
        )


def page_model_insights(model, pipeline, explainer, feat_names, X_tf_bg):
    """Global SHAP feature importance and model metrics."""
    st.markdown("## 📊 Model Insights")

    tab1, tab2 = st.tabs(["Feature Importance", "Model Metrics"])

    with tab1:
        st.markdown("### SHAP Feature Importance")
        with st.spinner("Computing global SHAP values …"):
            shap_vals = compute_shap_values(explainer, X_tf_bg)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Bar Chart (Mean |SHAP|)**")
            fig_bar = plot_feature_importance(shap_vals, feat_names)
            fig_bar.patch.set_facecolor("#1c2128")
            st.pyplot(fig_bar, use_container_width=True)
            plt.close(fig_bar)

        with c2:
            st.markdown("**Beeswarm Summary**")
            fig_sw = plot_summary(shap_vals, X_tf_bg, feat_names)
            fig_sw.patch.set_facecolor("#1c2128")
            st.pyplot(fig_sw, use_container_width=True)
            plt.close(fig_sw)

    with tab2:
        st.markdown("### Model Performance")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Model", "XGBoost")
        col2.metric("ROC-AUC", "~0.80")
        col3.metric("Accuracy", "~74%")
        col4.metric("Dataset", "7,043 rows")

        st.markdown("---")
        st.markdown("### Confusion Matrix Interpretation")
        st.markdown(
            """
            | | Predicted Stay | Predicted Churn |
            |---|---|---|
            | **Actual Stay** | True Negative ✅ | False Positive ⚠️ |
            | **Actual Churn** | False Negative 🔴 | True Positive ✅ |

            **Note:** For churn prediction, minimising **False Negatives** (missed churners)
            is often more important than raw accuracy — a customer lost is revenue lost.
            """
        )

        st.markdown("---")
        st.markdown("### Threshold Sensitivity")
        thresh = st.slider("Classification Threshold", 0.1, 0.9, 0.5, 0.05)
        st.info(
            f"At threshold **{thresh:.2f}**, customers with probability ≥ {thresh:.2f} "
            "are predicted as churners. Lower threshold → more churners flagged (higher recall, lower precision)."
        )


def page_about():
    """Project info and deployment guide."""
    st.markdown("## ℹ️ About This Project")
    st.markdown(
        """
        ### Customer Churn Prediction Engine

        A **production-ready, free-to-deploy** telecom customer churn prediction system.

        ---

        #### 🔑 Key Features
        - **XGBoost classifier** trained on telecom customer data
        - **SHAP explainability** — every prediction is transparent
        - **Single & batch predictions** via Streamlit UI and FastAPI
        - **Zero-cost deployment** on Streamlit Cloud, Render, Hugging Face

        ---

        #### ⚡ FastAPI Endpoints
        ```
        GET  /health          → Service health check
        POST /predict         → Single customer prediction
        POST /predict/batch   → Batch prediction (up to 500)
        ```
        Start the API: `python main.py api`
        Docs: http://localhost:8000/docs

        ---

        #### 🚀 Free Deployment Options
        | Platform | RAM | Cost |
        |---|---|---|
        | Streamlit Community Cloud | 1 GB | Free |
        | Render Free Tier | 512 MB | Free |
        | Hugging Face Spaces | 16 GB | Free |

        ---

        #### 📦 Tech Stack
        XGBoost · Scikit-learn · SHAP · Streamlit · FastAPI · Pandas · Matplotlib
        """
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    inject_css()

    # Header
    st.markdown(
        """
        <div style="padding:24px 0 8px">
          <h1 style="color:#58a6ff;font-size:2rem;margin:0">
            📡 Customer Churn Prediction Engine
          </h1>
          <p style="color:#8b949e;margin:4px 0 0">
            Powered by XGBoost &amp; SHAP · Free Tier Optimised
          </p>
        </div>
        <hr style="border-color:#30363d;margin:0 0 24px">
        """,
        unsafe_allow_html=True,
    )

    page = render_sidebar()

    # Load model (cached)
    try:
        model, pipeline = get_model_and_pipeline()
    except FileNotFoundError:
        st.error(
            "⚠️ Model artifacts not found. "
            "Please run `python main.py train` first to train and save the model."
        )
        st.stop()

    if page in ("🔮 Single Prediction", "📊 Model Insights"):
        explainer, feat_names, X_tf_bg = get_explainer_and_feature_names(model, pipeline)
    else:
        explainer = feat_names = X_tf_bg = None

    # Route to page
    if page == "🔮 Single Prediction":
        page_single_prediction(model, pipeline, explainer, feat_names, X_tf_bg)
    elif page == "📂 Batch Prediction":
        page_batch_prediction(model, pipeline)
    elif page == "📊 Model Insights":
        page_model_insights(model, pipeline, explainer, feat_names, X_tf_bg)
    elif page == "ℹ️ About":
        page_about()


if __name__ == "__main__":
    main()