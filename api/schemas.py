"""
api/schemas.py
--------------
Pydantic request and response models for the prediction API.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ── Shared constants ──────────────────────────────────────────────────────────

WORKLOAD_TYPES = Literal[
    "Web_Service",
    "Database_Query",
    "Video_Streaming",
    "Backup",
    "Crypto_Mining",
]

MODEL_KEYS = Literal["rf", "xgb", "iso"]


# ── Request bodies ────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    CPU_Usage: float = Field(
        ..., ge=0, le=100,
        description="CPU usage in percent (0–100)",
        json_schema_extra={"example": 85.5},
    )
    Memory_Usage: float = Field(
        ..., ge=0, le=100,
        description="Memory usage in percent (0–100)",
        json_schema_extra={"example": 45.0},
    )
    Disk_IO: float = Field(
        ..., ge=0,
        description="Disk I/O activity (MB/s)",
        json_schema_extra={"example": 12.3},
    )
    Network_IO: float = Field(
        ..., ge=0,
        description="Network I/O activity (MB/s)",
        json_schema_extra={"example": 5.6},
    )
    Workload_Type: WORKLOAD_TYPES = Field(
        ...,
        description="Type of cloud workload",
        json_schema_extra={"example": "Crypto_Mining"},
    )
    model: MODEL_KEYS = Field(
        default="rf",
        description="Which trained model to use: rf | xgb | iso",
    )

    model_config = {"json_schema_extra": {
        "example": {
            "CPU_Usage": 92.5,
            "Memory_Usage": 44.3,
            "Disk_IO": 11.2,
            "Network_IO": 5.8,
            "Workload_Type": "Crypto_Mining",
            "model": "rf",
        }
    }}


# ── Response bodies ───────────────────────────────────────────────────────────

class PredictResponse(BaseModel):
    anomaly: int              = Field(..., description="0 = Normal, 1 = Anomaly")
    label: str                = Field(..., description="'Normal' or 'Anomaly'")
    probability: Optional[float] = Field(
        None, description="Anomaly confidence (supervised models only)"
    )
    model_used: str           = Field(..., description="Model key that was used")
    risk_level: str           = Field(
        ..., description="LOW | MEDIUM | HIGH based on probability"
    )


class BatchSummary(BaseModel):
    total_rows:     int
    anomalies_found: int
    anomaly_rate:   float
    model_used:     str


class ModelStatus(BaseModel):
    rf:  bool
    xgb: bool
    iso: bool
