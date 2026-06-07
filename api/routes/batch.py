"""
api/routes/batch.py
-------------------
POST /api/v1/predict/batch — upload a CSV, get predictions for every row.
"""

import io
import os
import pickle
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

router = APIRouter()

# ── Load pipelines (mirrors predict.py) ──────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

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

_load_pipelines()

FEATURE_COLS = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO", "Workload_Type"]


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/predict/batch", summary="Batch prediction from CSV upload")
async def batch_predict(
    file: UploadFile = File(..., description="CSV with columns: CPU_Usage, Memory_Usage, Disk_IO, Network_IO, Workload_Type"),
    model: str = Query(default="rf", enum=["rf", "xgb", "iso"],
                       description="Model to use: rf | xgb | iso"),
):
    """
    Upload a CSV file containing cloud resource metrics.  
    Returns every row annotated with `Anomaly_Pred`, `Label`, and
    (for supervised models) `Probability`.

    The CSV must have at minimum these columns:
    `CPU_Usage, Memory_Usage, Disk_IO, Network_IO, Workload_Type`
    """
    if model not in PIPELINES:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model}' not loaded. Run `python src/pipeline.py` first.",
        )

    # ── Read uploaded file ────────────────────────────────────────────────────
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot parse CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=422, detail="CSV file is empty.")

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {missing}",
        )

    # Clip numeric floor at 0 (same as training)
    for col in ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]:
        df[col] = df[col].clip(lower=0)

    X    = df[FEATURE_COLS]
    pipe = PIPELINES[model]

    # ── Predict ───────────────────────────────────────────────────────────────
    if model == "iso":
        raw_preds          = pipe.predict(X)
        df["Anomaly_Pred"] = [1 if p == -1 else 0 for p in raw_preds]
        df["Probability"]  = None
    else:
        df["Anomaly_Pred"] = pipe.predict(X).tolist()
        df["Probability"]  = pipe.predict_proba(X)[:, 1].round(4).tolist()

    df["Label"] = df["Anomaly_Pred"].map({0: "Normal", 1: "Anomaly"})

    # ── Build response ────────────────────────────────────────────────────────
    total      = len(df)
    n_anomaly  = int(df["Anomaly_Pred"].sum())
    rate       = round(n_anomaly / total, 4) if total else 0.0

    # Return top anomalies first so they're easy to spot
    result_df  = df.sort_values("Anomaly_Pred", ascending=False)
    records    = result_df.to_dict(orient="records")

    return JSONResponse(content={
        "summary": {
            "total_rows":      total,
            "anomalies_found": n_anomaly,
            "normal_count":    total - n_anomaly,
            "anomaly_rate":    rate,
            "model_used":      model,
        },
        "predictions": records,
    })
