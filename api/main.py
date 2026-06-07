"""
api/main.py
-----------
FastAPI application entry point.

Run with:
    uvicorn api.main:app --reload --port 8000

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from api.routes.predict import router as predict_router
from api.routes.batch   import router as batch_router

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "☁️ Cloud Anomaly Detection API",
    description = (
        "REST API for detecting anomalies in cloud resource usage.\n\n"
        "**Models available:**\n"
        "- `rf`  — Random Forest (supervised)\n"
        "- `xgb` — XGBoost (supervised)\n"
        "- `iso` — Isolation Forest (unsupervised)\n\n"
        "Train all models first: `python src/pipeline.py`"
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ── CORS — allow Streamlit (localhost:8501) to call the API ───────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],      # lock down in production
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(predict_router, prefix="/api/v1", tags=["🔮 Prediction"])
app.include_router(batch_router,   prefix="/api/v1", tags=["📦 Batch"])


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    return """
    <html><body style="font-family:sans-serif;padding:40px;background:#0f172a;color:#e2e8f0">
      <h1>☁️ Cloud Anomaly Detection API</h1>
      <p>API is running. Visit the links below:</p>
      <ul>
        <li><a href="/docs"   style="color:#38bdf8">📖 Swagger UI (interactive)</a></li>
        <li><a href="/redoc"  style="color:#38bdf8">📚 ReDoc</a></li>
        <li><a href="/health" style="color:#38bdf8">💚 Health check</a></li>
      </ul>
    </body></html>
    """


@app.get("/health", tags=["⚙️ System"])
def health():
    """Simple liveness check."""
    return {"status": "ok", "message": "Cloud Anomaly Detection API is running"}
