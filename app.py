"""
app.py
------
Streamlit dashboard for Cloud Resource Usage Anomaly Detection.
Connects to the FastAPI backend for predictions.

Run:
    streamlit run app.py
(API must be running separately: uvicorn api.main:app --reload --port 8000)
"""

import io
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE  = "http://localhost:8000/api/v1"
DATA_PATH = "cloud_dataset.csv"

st.set_page_config(
    page_title = "Cloud Anomaly Detection",
    page_icon  = "☁️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0f172a; }

.metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}

.anomaly-badge {
    background: linear-gradient(135deg, #ef4444, #b91c1c);
    color: white; border-radius: 8px; padding: 6px 16px;
    font-weight: 700; font-size: 1.1rem;
}
.normal-badge {
    background: linear-gradient(135deg, #22c55e, #15803d);
    color: white; border-radius: 8px; padding: 6px 16px;
    font-weight: 700; font-size: 1.1rem;
}
.risk-high   { color: #ef4444; font-weight: 700; }
.risk-medium { color: #f59e0b; font-weight: 700; }
.risk-low    { color: #22c55e; font-weight: 700; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
    for col in ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]:
        df[col] = df[col].clip(lower=0)
    return df


def check_api() -> bool:
    try:
        r = requests.get(f"{API_BASE.replace('/api/v1', '')}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def check_models() -> dict:
    try:
        r = requests.get(f"{API_BASE}/models", timeout=2)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ☁️ Cloud Anomaly\nDetection")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Overview", "📊 EDA", "🔮 Live Predict", "📦 Batch Upload"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    api_ok = check_api()
    models = check_models()

    st.markdown("### API Status")
    if api_ok:
        st.success("✅ API Online")
    else:
        st.error("❌ API Offline")
        st.caption("Start: `uvicorn api.main:app --reload`")

    st.markdown("### Models Loaded")
    for key, label in [("rf", "Random Forest"), ("xgb", "XGBoost"), ("iso", "Isolation Forest")]:
        status = "✅" if models.get(key) else "❌"
        st.caption(f"{status} {label}")

    if not any(models.values()):
        st.warning("Run: `python src/pipeline.py`")


# ── Pages ─────────────────────────────────────────────────────────────────────

# ════════════════════════════════════════════════════════════
# 🏠 Overview
# ════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("# ☁️ Cloud Resource Anomaly Detection")
    st.markdown("*ML-powered detection of abnormal cloud resource usage patterns*")
    st.markdown("---")

    try:
        df = load_data()
        total     = len(df)
        anomalies = df["Anomaly_Label"].sum()
        normals   = total - anomalies
        rate      = anomalies / total * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📋 Total Records", f"{total:,}")
        c2.metric("🚨 Anomalies",     f"{int(anomalies):,}")
        c3.metric("✅ Normal",        f"{int(normals):,}")
        c4.metric("📈 Anomaly Rate",  f"{rate:.1f}%")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                values=[normals, anomalies],
                names=["Normal", "Anomaly"],
                color_discrete_map={"Normal": "#22c55e", "Anomaly": "#ef4444"},
                title="Class Distribution",
                hole=0.4,
            )
            fig.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            wt_counts = df["Workload_Type"].value_counts().reset_index()
            wt_counts.columns = ["Workload_Type", "Count"]
            fig2 = px.bar(
                wt_counts, x="Workload_Type", y="Count",
                color="Workload_Type",
                title="Records by Workload Type",
            )
            fig2.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0",
                               showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

    except FileNotFoundError:
        st.error(f"Dataset not found at `{DATA_PATH}`.")

    st.markdown("---")
    st.markdown("""
    ### 🗺️ Architecture
    ```
    cloud_dataset.csv
         │
         ▼
    src/pipeline.py  ──trains──▶  outputs/pipeline_*.pkl
                                        │
                               api/main.py (FastAPI)
                                        │
                     ┌──────────────────┼──────────────────┐
                     ▼                  ▼                   ▼
              POST /predict     POST /predict/batch    GET /models
                     │                  │
                     └──────────────────┘
                                  │
                             app.py (Streamlit)
    ```
    """)


# ════════════════════════════════════════════════════════════
# 📊 EDA
# ════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.markdown("# 📊 Exploratory Data Analysis")
    st.markdown("---")

    try:
        df = load_data()

        st.markdown("### 📋 Dataset Sample")
        st.dataframe(df.head(50), use_container_width=True)

        st.markdown("### 📈 Feature Distributions by Label")
        metric = st.selectbox("Select metric", ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"])

        fig = px.histogram(
            df, x=metric, color="Anomaly_Label",
            barmode="overlay", nbins=60,
            color_discrete_map={0: "#22c55e", 1: "#ef4444"},
            labels={"Anomaly_Label": "Label"},
            title=f"{metric} distribution — Normal (0) vs Anomaly (1)",
        )
        fig.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🔥 Correlation Heatmap")
        numeric_cols = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO", "Anomaly_Label"]
        corr = df[numeric_cols].corr()
        fig3 = px.imshow(
            corr, text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation",
        )
        fig3.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0")
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("### 📦 Box Plots")
        bcol = st.selectbox("Feature for box plot", ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"], key="bp")
        fig4 = px.box(
            df, x=df["Anomaly_Label"].map({0: "Normal", 1: "Anomaly"}),
            y=bcol, color=df["Anomaly_Label"].map({0: "Normal", 1: "Anomaly"}),
            color_discrete_map={"Normal": "#22c55e", "Anomaly": "#ef4444"},
            title=f"{bcol} by Class",
        )
        fig4.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0", showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("### 📊 Descriptive Statistics")
        st.dataframe(df[numeric_cols].describe().T.round(3), use_container_width=True)

    except FileNotFoundError:
        st.error(f"Dataset not found at `{DATA_PATH}`.")


# ════════════════════════════════════════════════════════════
# 🔮 Live Predict
# ════════════════════════════════════════════════════════════
elif page == "🔮 Live Predict":
    st.markdown("# 🔮 Live Anomaly Prediction")
    st.markdown("Adjust the sliders and click **Predict** to check if the resource pattern is anomalous.")
    st.markdown("---")

    col_in, col_out = st.columns([1, 1])

    with col_in:
        st.markdown("### ⚙️ Input Parameters")

        cpu     = st.slider("🖥️ CPU Usage (%)",    0.0, 100.0, 30.0, 0.1)
        mem     = st.slider("🧠 Memory Usage (%)", 0.0, 100.0, 45.0, 0.1)
        disk    = st.slider("💾 Disk I/O (MB/s)",  0.0, 100.0, 10.0, 0.1)
        net     = st.slider("🌐 Network I/O (MB/s)", 0.0, 50.0, 5.0, 0.1)
        workload = st.selectbox(
            "⚙️ Workload Type",
            ["Web_Service", "Database_Query", "Video_Streaming", "Backup", "Crypto_Mining"]
        )
        model_choice = st.selectbox(
            "🤖 Model",
            options=["rf", "xgb", "iso"],
            format_func=lambda x: {"rf": "Random Forest", "xgb": "XGBoost", "iso": "Isolation Forest"}[x],
        )

        predict_btn = st.button("🔮 Predict", type="primary", use_container_width=True)

    with col_out:
        st.markdown("### 📊 Result")

        if predict_btn:
            if not api_ok:
                st.error("❌ API is offline. Start it first:\n```\nuvicorn api.main:app --reload\n```")
            else:
                with st.spinner("Running prediction …"):
                    try:
                        resp = requests.post(f"{API_BASE}/predict", json={
                            "CPU_Usage":     cpu,
                            "Memory_Usage":  mem,
                            "Disk_IO":       disk,
                            "Network_IO":    net,
                            "Workload_Type": workload,
                            "model":         model_choice,
                        }, timeout=10)

                        if resp.status_code == 200:
                            r = resp.json()

                            if r["anomaly"] == 1:
                                st.markdown(f'<div class="anomaly-badge">🚨 ANOMALY DETECTED</div>', unsafe_allow_html=True)
                            else:
                                st.markdown(f'<div class="normal-badge">✅ NORMAL</div>', unsafe_allow_html=True)

                            st.markdown("---")
                            m1, m2 = st.columns(2)
                            m1.metric("Prediction", r["label"])
                            m2.metric("Risk Level", r["risk_level"])

                            if r["probability"] is not None:
                                prob = r["probability"]
                                st.metric("Anomaly Probability", f"{prob:.1%}")
                                st.progress(prob)

                            st.markdown("---")
                            st.markdown("**Raw API Response:**")
                            st.json(r)

                        elif resp.status_code == 404:
                            st.error(f"Model not trained. Run: `python src/pipeline.py`")
                        else:
                            st.error(f"API error {resp.status_code}: {resp.text}")

                    except requests.exceptions.ConnectionError:
                        st.error("Cannot reach the API. Is it running?")
        else:
            st.info("👈 Set the parameters on the left and click **Predict**")

            # Show a preview of what a typical anomaly looks like
            st.markdown("**Typical anomaly signature:**")
            st.markdown("""
            | Feature | Normal Range | Anomaly Range |
            |---|---|---|
            | CPU Usage | 10–55 % | > 80 % |
            | Workload | Any | Crypto_Mining (often) |
            | Memory | 15–65 % | varies |
            """)


# ════════════════════════════════════════════════════════════
# 📦 Batch Upload
# ════════════════════════════════════════════════════════════
elif page == "📦 Batch Upload":
    st.markdown("# 📦 Batch Prediction via CSV Upload")
    st.markdown("Upload a CSV file with cloud metrics — get every row labeled as Normal or Anomaly.")
    st.markdown("---")

    st.markdown("### Required columns")
    st.code("CPU_Usage, Memory_Usage, Disk_IO, Network_IO, Workload_Type")

    batch_model = st.selectbox(
        "🤖 Model to use",
        options=["rf", "xgb", "iso"],
        format_func=lambda x: {"rf": "Random Forest", "xgb": "XGBoost", "iso": "Isolation Forest"}[x],
        key="batch_model",
    )

    uploaded = st.file_uploader("📂 Upload CSV", type=["csv"])

    if uploaded:
        if not api_ok:
            st.error("❌ API is offline. Start it first:\n```\nuvicorn api.main:app --reload\n```")
        else:
            with st.spinner("Sending to API and running predictions …"):
                try:
                    resp = requests.post(
                        f"{API_BASE}/predict/batch",
                        params={"model": batch_model},
                        files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                        timeout=60,
                    )

                    if resp.status_code == 200:
                        data    = resp.json()
                        summary = data["summary"]
                        preds   = pd.DataFrame(data["predictions"])

                        st.markdown("### 📊 Summary")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Total Rows",      f"{summary['total_rows']:,}")
                        c2.metric("Anomalies Found", f"{summary['anomalies_found']:,}")
                        c3.metric("Normal",          f"{summary['normal_count']:,}")
                        c4.metric("Anomaly Rate",    f"{summary['anomaly_rate']:.1%}")

                        # Chart
                        fig = px.pie(
                            values=[summary["normal_count"], summary["anomalies_found"]],
                            names=["Normal", "Anomaly"],
                            color_discrete_map={"Normal": "#22c55e", "Anomaly": "#ef4444"},
                            hole=0.4, title="Prediction Distribution",
                        )
                        fig.update_layout(paper_bgcolor="#0f172a", font_color="#e2e8f0")
                        st.plotly_chart(fig, use_container_width=True)

                        st.markdown("### 📋 Predictions (anomalies first)")
                        st.dataframe(preds, use_container_width=True)

                        # Download button
                        csv_bytes = preds.to_csv(index=False).encode()
                        st.download_button(
                            "⬇️ Download Results CSV",
                            data    = csv_bytes,
                            file_name = f"predictions_{batch_model}.csv",
                            mime    = "text/csv",
                        )
                    elif resp.status_code == 404:
                        st.error("Model not trained. Run: `python src/pipeline.py`")
                    else:
                        st.error(f"API error {resp.status_code}: {resp.text}")

                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach the API.")
    else:
        st.info("💡 You can test with your `cloud_dataset.csv` file.")
