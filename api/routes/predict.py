"""
api/routes/predict.py
---------------------
POST /api/v1/predict  — single-row anomaly prediction
GET  /api/v1/models   — check which models are loaded
"""

import os
import pickle
import pandas as pd
from fastapi import APIRouter, HTTPException
from api.schemas import PredictRequest, PredictResponse, ModelStatus

router = APIRouter()

# ── Load pipelines at import time ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")

PIPELINE_PATHS = {
    "rf":  os.path.join(OUTPUT_DIR, "pipeline_rf.pkl"),
    "xgb": os.path.join(OUTPUT_DIR, "pipeline_xgb.pkl"),
    "iso": os.path.join(OUTPUT_DIR, "pipeline_iso.pkl"),
}

PIPELINES: dict = {}

def _load_pipelines() -> None:
    for key, path in PIPELINE_PATHS.items():
        if os.path.exists(path):
            with open(path, "rb") as f:
                PIPELINES[key] = pickle.load(f)
        # else: model not trained yet — will raise at predict time

_load_pipelines()   # called once on startup

FEATURE_COLS = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO", "Workload_Type"]


def _risk_level(prob: float | None) -> str:
    if prob is None:
        return "UNKNOWN"
    if prob < 0.4:
        return "LOW"
    if prob < 0.7:
        return "MEDIUM"
    return "HIGH"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/models", response_model=ModelStatus, summary="Check loaded models")
def get_model_status():
    """Returns which trained pipelines are currently loaded."""
    return ModelStatus(
        rf  = "rf"  in PIPELINES,
        xgb = "xgb" in PIPELINES,
        iso = "iso" in PIPELINES,
    )


@router.post("/predict", response_model=PredictResponse,
             summary="Predict anomaly for a single row")
def predict(request: PredictRequest):
    """
    Send cloud resource metrics and get back an anomaly prediction.

    - **rf**  → Random Forest (supervised, gives probability)
    - **xgb** → XGBoost (supervised, gives probability)
    - **iso** → Isolation Forest (unsupervised, no probability)
    """
    model_key = request.model

    if model_key not in PIPELINES:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Model '{model_key}' is not loaded. "
                f"Run `python src/pipeline.py` first to train all models."
            ),
        )

    pipe = PIPELINES[model_key]

    # Build a single-row DataFrame with the exact columns the pipeline expects
    row = pd.DataFrame([{
        "CPU_Usage":     request.CPU_Usage,
        "Memory_Usage":  request.Memory_Usage,
        "Disk_IO":       request.Disk_IO,
        "Network_IO":    request.Network_IO,
        "Workload_Type": request.Workload_Type,
    }])

    if model_key == "iso":
        # IsolationForest: -1 = anomaly, +1 = normal
        raw     = pipe.predict(row)[0]
        anomaly = 1 if raw == -1 else 0
        prob    = None
    else:
        anomaly = int(pipe.predict(row)[0])
        prob    = float(pipe.predict_proba(row)[0][1])

    return PredictResponse(
        anomaly    = anomaly,
        label      = "Anomaly" if anomaly == 1 else "Normal",
        probability= prob,
        model_used = model_key,
        risk_level = _risk_level(prob if model_key != "iso" else (1.0 if anomaly else 0.0)),
    )
