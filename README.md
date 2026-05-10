# 📡 Customer Churn Prediction Engine

> Telecom customer churn prediction powered by XGBoost, SHAP, Streamlit, and FastAPI.

---

## 📋 Requirements

Before starting, make sure you have installed:

- **Python 3.11** → https://www.python.org/downloads/
  - Windows: during install check ✅ **"Add Python to PATH"**
- **Git** → https://git-scm.com/downloads

Verify:
```bash
python --version   # Python 3.11.x
pip --version      # pip 23.x or higher
```

---

## 🚀 Run Locally

### Step 1 — Get the Project

Download and extract the zip, then open a terminal inside the project folder:

```bash
cd customer-churn-engine
```

---

### Step 2 — Create Virtual Environment

**Windows:**
```bash
python -m venv venv
```

**macOS / Linux:**
```bash
python3.11 -m venv venv
```

---

### Step 3 — Activate Virtual Environment

You must do this every time you open a new terminal.

**Windows — Command Prompt:**
```cmd
venv\Scripts\activate.bat
```

**Windows — PowerShell:**
```powershell
venv\Scripts\Activate.ps1
```

> ⚠️ PowerShell blocked? Run this once as Administrator, then try again:
> ```powershell
> Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**macOS / Linux:**
```bash
source venv/bin/activate
```

Your prompt will change to show `(venv)` — this confirms it is active:
```
(venv) C:\Users\you\customer-churn-engine>
```

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

This downloads and installs all packages into the `venv/` folder.
Takes 2–5 minutes on first run. ✅

---

### Step 5 — Train the Model

```bash
python main.py train
```

This will:
- Auto-generate the dataset if `data/telecom_churn.csv` is missing
- Train the XGBoost model
- Save `models/churn_model.pkl` and `models/preprocessing_pipeline.pkl`

Expected output:
```
INFO | Starting model training …
INFO | Generating synthetic dataset (7,043 rows) …
INFO | Train size: 5634  |  Test size: 1409
INFO | Accuracy : 0.7360
INFO | ROC-AUC  : 0.7989
INFO | Training complete. Artifacts saved.
```

> You only need to run this **once**. The saved model is reused for all future predictions.

---

### Step 6 — Launch the Streamlit Dashboard

```bash
streamlit run app/app.py
```

Opens automatically in your browser at:
```
http://localhost:8501
```

**Dashboard pages** (navigate using the left sidebar):

| Page | What it does |
|---|---|
| 🔮 Single Prediction | Enter one customer's details → get churn probability + gauge |
| 📂 Batch Prediction | Upload a CSV → predictions for all rows + download results |
| 📊 Model Insights | SHAP feature importance charts |
| ℹ️ About | Project info |

Stop the server: `Ctrl + C`

---

### Step 7 — Run the FastAPI Server (Optional)

Open a **second terminal**, activate venv again (Step 3), then:

```bash
python main.py api
```

API is live at:
```
http://localhost:8000/docs    ← interactive docs, test endpoints here
http://localhost:8000/health  ← quick health check
```

---

### Step 8 — Deactivate When Done

```bash
deactivate
```

---

## ⚠️ Troubleshooting

| Error | Fix |
|---|---|
| `python` not found | Use `py` instead of `python` on Windows, or reinstall Python with "Add to PATH" checked |
| `(venv)` not showing | Virtual environment is not active — repeat Step 3 |
| `ModuleNotFoundError` | venv not active, or run `pip install -r requirements.txt` again |
| `EmptyDataError` on CSV | Run `python main.py train` — it auto-generates the dataset |
| Model not found | Run `python main.py train` before launching the dashboard |
| Port 8501 already in use | `streamlit run app/app.py --server.port 8502` |
| Port 8000 already in use | Edit `main.py` and change `port=8000` to `port=8001` |
| PowerShell execution error | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` as Admin |

---

## 🏗️ Project Structure

```
customer-churn-engine/
├── data/
│   └── telecom_churn.csv           # Auto-generated on first train
├── models/
│   ├── churn_model.pkl             # Saved after training
│   └── preprocessing_pipeline.pkl  # Saved after training
├── src/
│   ├── config.py                   # Paths and settings
│   ├── preprocessing.py            # Data cleaning + pipeline
│   ├── predict.py                  # Train and inference logic
│   ├── explainability.py           # SHAP plots
│   └── utils.py                    # Helpers
├── app/
│   ├── app.py                      # Streamlit dashboard
│   └── api.py                      # FastAPI backend
├── requirements.txt
└── main.py                         # CLI entry point
```

---

## 🛠️ Tech Stack

| | |
|---|---|
| ML Model | XGBoost 2.1.1 |
| Preprocessing | Scikit-learn 1.5.1 |
| Explainability | SHAP 0.46.0 |
| Dashboard | Streamlit 1.38.0 |
| API | FastAPI 0.115.0 + Uvicorn 0.30.6 |
| Language | Python 3.11 |