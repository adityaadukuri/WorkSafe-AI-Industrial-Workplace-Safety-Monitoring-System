#streamlit
import streamlit as st
import numpy as np

from dataset_loader_UCI import load_generic_csv
from src.fatigue_logic import compute_fatigue_index
from src.risk_logic import compute_risk_score


st.set_page_config(
    page_title="WorkSafe AI Dashboard",
    layout="wide"
)

st.title("🦺 WorkSafe AI – Industrial Safety Dashboard")

# -------------------------
# LOAD DATA
# -------------------------
st.sidebar.header("Dataset Selection")

activity = st.sidebar.selectbox(
    "Select activity file",
    ["walking.csv", "sitting.csv"]
)

file_path = f"data/wisdm/{activity}"

X, y, unsafe = load_generic_csv(file_path, activity_label=0)

# -------------------------
# METRICS
# -------------------------
fatigue = compute_fatigue_index(X)

risk = compute_risk_score(
    unsafe_bend_count=unsafe.sum(),
    fatigue_index=fatigue,
    sudden_motion_events=5,
    window_count=len(unsafe)
)

# -------------------------
# DASHBOARD METRICS
# -------------------------
col1, col2, col3 = st.columns(3)

col1.metric(
    "Unsafe Posture Windows",
    int(unsafe.sum())
)

col2.metric(
    "Fatigue Index",
    round(fatigue, 3)
)

col3.metric(
    "Overall Risk Score",
    f"{risk} / 100"
)

# -------------------------
# VISUALIZATION
# -------------------------
st.subheader("Unsafe Bending Over Time")

st.line_chart(unsafe.astype(int))

st.subheader("System Interpretation")

if risk < 30:
    st.success("🟢 Low Risk – Safe working conditions")
elif risk < 60:
    st.warning("🟡 Medium Risk – Monitor worker posture")
else:
    st.error("🔴 High Risk – Immediate action recommended")
