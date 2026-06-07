"""
src/pipeline.py
---------------
Trains and saves three scikit-learn Pipeline objects:
  - pipeline_rf.pkl   (Random Forest  — supervised)
  - pipeline_xgb.pkl  (XGBoost        — supervised)
  - pipeline_iso.pkl  (Isolation Forest — unsupervised)

Run once from the project root:
    python src/pipeline.py
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "cloud_dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Feature groups ────────────────────────────────────────────────────────────
NUMERIC_FEATURES     = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]
CATEGORICAL_FEATURES = ["Workload_Type"]
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET               = "Anomaly_Label"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load and lightly clean the dataset."""
    df = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
    # Drop timestamp & user id — not used as model features
    df = df.drop(columns=["Timestamp", "User_ID"], errors="ignore")
    # Clip any numerical outliers caused by sensor noise
    for col in NUMERIC_FEATURES:
        df[col] = df[col].clip(lower=0)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Shared preprocessing: scale numerics, one-hot categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
        ]
    )


def evaluate_supervised(pipe: Pipeline, X_test: pd.DataFrame,
                         y_test: pd.Series, name: str) -> None:
    """Print classification report + ROC-AUC for a supervised pipeline."""
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    print(f"\n{'='*50}")
    print(f"  {name} — Evaluation on hold-out test set")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Anomaly"]))
    print(f"  ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")


def save_pipeline(pipe: Pipeline, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    print(f"  💾  Saved → {path}")
    return path


# ── Training functions ────────────────────────────────────────────────────────

def train_random_forest(X_train, X_test, y_train, y_test) -> Pipeline:
    print("\n🌲  Training Random Forest pipeline …")
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X_train, y_train)
    evaluate_supervised(pipe, X_test, y_test, "Random Forest")
    save_pipeline(pipe, "pipeline_rf.pkl")
    return pipe


def train_xgboost(X_train, X_test, y_train, y_test) -> Pipeline:
    print("\n⚡  Training XGBoost pipeline …")
    # Compute scale_pos_weight to handle class imbalance
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    spw = neg / pos if pos > 0 else 1.0

    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )),
    ])
    pipe.fit(X_train, y_train)
    evaluate_supervised(pipe, X_test, y_test, "XGBoost")
    save_pipeline(pipe, "pipeline_xgb.pkl")
    return pipe


def train_isolation_forest(X_full: pd.DataFrame) -> Pipeline:
    """Isolation Forest is unsupervised — trained on the full feature set."""
    print("\n🔍  Training Isolation Forest pipeline …")
    # Estimate contamination from the dataset
    contamination = 0.05

    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("detector", IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X_full)          # no y labels needed
    save_pipeline(pipe, "pipeline_iso.pkl")
    print(f"  Contamination set to {contamination}")
    return pipe


# ── Main ──────────────────────────────────────────────────────────────────────

def train_and_save_all() -> None:
    print("📂  Loading data …")
    df = load_data()
    print(f"  Rows: {len(df):,}  |  Anomaly rate: "
          f"{df[TARGET].mean():.1%}")

    X = df[ALL_FEATURES]
    y = df[TARGET]

    # Stratified split to keep anomaly ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    train_random_forest(X_train, X_test, y_train, y_test)
    train_xgboost(X_train, X_test, y_train, y_test)
    train_isolation_forest(X)          # uses full dataset

    print("\n✅  All pipelines saved to outputs/")


if __name__ == "__main__":
    train_and_save_all()
