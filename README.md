![Cloud Resource Anomaly Detection Dashboard](src/mock.png)
![Cloud Resource Anomaly Detection Dashboard](src/mock1.png)


# ☁️ Cloud Resource Usage Anomaly Detection

> An end-to-end ML system that detects abnormal cloud resource usage patterns using supervised and unsupervised machine learning models, served through a REST API and an interactive Streamlit dashboard.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Project](#-running-the-project)
- [API Reference](#-api-reference)
- [Streamlit Dashboard](#-streamlit-dashboard)
- [ML Models & Results](#-ml-models--results)
- [Architecture](#-architecture)
- [Future Improvements](#-future-improvements)

---

## 🌐 Overview

This project monitors cloud infrastructure metrics (CPU, memory, disk I/O, network I/O) and automatically flags anomalous behaviour — such as unauthorized crypto mining, runaway backup jobs, or unusual workload spikes.

It is built as a **full-stack ML system**:

```
Dataset → ML Pipelines → FastAPI REST Backend → Streamlit Dashboard
```

---

## 📦 Dataset

**Source:** [Cloud Resource Usage Dataset for Anomaly Detection](https://www.kaggle.com/datasets/programmer3/cloud-resource-usage-dataset-for-anomaly-detection/data)

| Column | Description |
|---|---|
| `Timestamp` | Minute-level timestamp |
| `CPU_Usage` | CPU utilization (%) |
| `Memory_Usage` | RAM utilization (%) |
| `Disk_IO` | Disk read/write activity (MB/s) |
| `Network_IO` | Network traffic (MB/s) |
| `Workload_Type` | Type of cloud workload |
| `User_ID` | User identifier |
| `Anomaly_Label` | 0 = Normal, 1 = Anomaly |

**Stats:**
- 14,400 records
- 8.7% anomaly rate
- 5 workload types: `Web_Service`, `Database_Query`, `Video_Streaming`, `Backup`, `Crypto_Mining`

---

## ✨ Features

- 📊 **Exploratory Data Analysis** — histograms, heatmaps, box plots
- 🧱 **Scikit-learn Pipelines** — preprocessing + model bundled in one reusable object
- 🤖 **Three anomaly detection models:**
  - Random Forest (supervised)
  - XGBoost (supervised)
  - Isolation Forest (unsupervised)
- 🌐 **FastAPI REST Backend** with:
  - Single-row JSON prediction endpoint
  - CSV batch upload endpoint
  - Auto-generated Swagger UI
- 🖥️ **Streamlit Dashboard** with:
  - Project overview & live metrics
  - Interactive EDA charts
  - Live prediction with sliders
  - Batch CSV upload & downloadable results

---

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data | Pandas, NumPy |
| ML | Scikit-learn, XGBoost, Imbalanced-learn |
| Visualization | Plotly, Matplotlib, Seaborn |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit |
| HTTP | Requests, Python-Multipart |
| Runtime | Python 3.10+ |

---

## 📁 Project Structure

```
ba/
├── cloud_dataset.csv           ← Raw dataset
├── app.py                      ← Streamlit dashboard
├── requirements.txt            ← All dependencies
│
├── src/
│   └── pipeline.py             ← Train & save all ML pipelines
│
├── api/
│   ├── main.py                 ← FastAPI application entry point
│   ├── schemas.py              ← Pydantic request/response models
│   └── routes/
│       ├── predict.py          ← POST /api/v1/predict
│       └── batch.py            ← POST /api/v1/predict/batch
│
└── outputs/
    ├── pipeline_rf.pkl         ← Trained Random Forest pipeline
    ├── pipeline_xgb.pkl        ← Trained XGBoost pipeline
    └── pipeline_iso.pkl        ← Trained Isolation Forest pipeline
```

---

## ⚙️ Installation & Setup

### 1. Clone / open the project

```powershell
# Open the folder in VS Code
code "c:\Users\pc\Desktop\ba"
```

### 2. (Optional) Create a virtual environment

```powershell
# Windows PowerShell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the ML pipelines

> Only needed once. Creates the `.pkl` model files in `outputs/`.

```bash
python src/pipeline.py
```

Expected output:
```
📂  Loading data …
  Rows: 14,400  |  Anomaly rate: 8.7%
🌲  Training Random Forest pipeline …  ROC-AUC: 1.0000 ✅
⚡  Training XGBoost pipeline …        ROC-AUC: 1.0000 ✅
🔍  Training Isolation Forest pipeline … ✅
✅  All pipelines saved to outputs/
```

---

## ▶️ Running the Project

You need **two terminals** running simultaneously.

### Terminal 1 — Start the FastAPI backend

```bash
python -m uvicorn api.main:app --reload --port 8000
```

- API root: [http://localhost:8000](http://localhost:8000)
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

### Terminal 2 — Start the Streamlit dashboard

```bash
python -m streamlit run app.py
```

- Dashboard: [http://localhost:8501](http://localhost:8501)

---

## 🌐 API Reference

### `GET /health`
Liveness check.
```json
{ "status": "ok", "message": "Cloud Anomaly Detection API is running" }
```

---

### `GET /api/v1/models`
Check which trained models are loaded.
```json
{ "rf": true, "xgb": true, "iso": true }
```

---

### `POST /api/v1/predict`
Predict anomaly for a **single row**.

**Request body:**
```json
{
  "CPU_Usage":     92.5,
  "Memory_Usage":  44.3,
  "Disk_IO":       11.2,
  "Network_IO":    5.8,
  "Workload_Type": "Crypto_Mining",
  "model":         "rf"
}
```

**Response:**
```json
{
  "anomaly":     1,
  "label":       "Anomaly",
  "probability": 0.97,
  "model_used":  "rf",
  "risk_level":  "HIGH"
}
```

**Model options:** `rf` | `xgb` | `iso`

**Risk levels:** `LOW` (< 40%) | `MEDIUM` (40–70%) | `HIGH` (> 70%)

---

### `POST /api/v1/predict/batch`
Predict anomalies for an entire **CSV file**.

```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch?model=rf" \
     -F "file=@cloud_dataset.csv"
```

**Response:**
```json
{
  "summary": {
    "total_rows":      14400,
    "anomalies_found": 1252,
    "normal_count":    13148,
    "anomaly_rate":    0.0869,
    "model_used":      "rf"
  },
  "predictions": [ ... ]
}
```

> ✅ The interactive Swagger UI at `/docs` lets you test all endpoints without writing any code.

---

## 🖥️ Streamlit Dashboard

| Page | Description |
|---|---|
| 🏠 **Overview** | Total records, anomaly rate, class distribution pie chart, workload bar chart, system architecture |
| 📊 **EDA** | Feature histograms by class, correlation heatmap, box plots, descriptive statistics |
| 🔮 **Live Predict** | Sliders for all inputs, model selector, calls the API, shows result with probability bar |
| 📦 **Batch Upload** | Upload any CSV, view summary + full prediction table, download results as CSV |

The sidebar shows real-time API status and which models are loaded.

---

## 📈 ML Models & Results

All models use a **scikit-learn `Pipeline`** (preprocessor + model), eliminating data leakage between training and prediction.

**Preprocessing:**
- `StandardScaler` on numeric features (`CPU_Usage`, `Memory_Usage`, `Disk_IO`, `Network_IO`)
- `OneHotEncoder` on categorical features (`Workload_Type`)

| Model | Type | ROC-AUC | Notes |
|---|---|---|---|
| Random Forest | Supervised | **1.000** | 200 estimators, `class_weight=balanced` |
| XGBoost | Supervised | **1.000** | `scale_pos_weight` for class imbalance |
| Isolation Forest | Unsupervised | — | No labels used, contamination = 5% |

> High ROC-AUC is expected here — anomalies in this dataset (e.g. Crypto_Mining with CPU > 80%) have very distinct signatures that tree-based models capture perfectly.

---

## 🗺️ Architecture

```
cloud_dataset.csv
      │
      ▼
src/pipeline.py  ──trains──▶  outputs/pipeline_*.pkl
                                      │
                             api/main.py  (FastAPI :8000)
                                      │
              ┌───────────────────────┼──────────────────────┐
              ▼                       ▼                      ▼
     POST /predict           POST /predict/batch        GET /models
     (single JSON)           (CSV file upload)          (status)
              │                       │
              └───────────┬───────────┘
                          ▼
                 app.py  (Streamlit :8501)
                 ├── Overview
                 ├── EDA
                 ├── Live Predict  ◀── calls API
                 └── Batch Upload  ◀── calls API
```

---

## 🚀 Future Improvements

- [ ] Add SHAP feature importance explainability
- [ ] MLflow experiment tracking and model versioning
- [ ] Docker / docker-compose for one-command deployment
- [ ] JWT authentication on the API
- [ ] Real-time streaming prediction (WebSockets)
- [ ] Additional sampling strategies for class imbalance (SMOTE, etc.)
- [ ] Automated retraining pipeline with CI/CD

---

## 👥 Team Contributions

| Task | Description |
|---|---|
| Data preparation | Loaded, cleaned, and clipped sensor noise from the cloud usage CSV |
| ML pipelines | Built and evaluated RF, XGBoost, and Isolation Forest pipelines |
| REST API | Designed and implemented FastAPI backend with single + batch endpoints |
| Dashboard | Built interactive Streamlit app with EDA, live prediction, and batch upload |
| Documentation | README, inline code comments, API schema documentation |

---

## 📄 License

This project is for academic/educational purposes.
