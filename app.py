import os
from io import BytesIO
from typing import List

import pandas as pd
import streamlit as st

from model import get_or_train_model, preprocess_input_dataframe, predict_conditions
from alert import send_alert


# ---------- App Config ----------
st.set_page_config(
    page_title="Remote Patient Monitoring - Vital Signs",
    page_icon="🩺",
    layout="wide",
)


# ---------- Session State ----------
if "alerts" not in st.session_state:
    st.session_state["alerts"] = []  # list of dicts: {patient_id, message}

if "analyzed_df" not in st.session_state:
    st.session_state["analyzed_df"] = pd.DataFrame()


# ---------- Helpers ----------
VITAL_COLUMNS = [
    "PatientID",
    "HeartRate",
    "BP_Systolic",
    "BP_Diastolic",
    "Temperature",
    "SpO2",
    "RespirationRate",
]


def style_status(s: str) -> str:
    if s == "Critical":
        return "🔴 Critical"
    if s == "Warning":
        return "🟠 Warning"
    return "🟢 Normal"


def trigger_alerts(df: pd.DataFrame) -> None:
    critical_rows = df[df["Prediction"] == "Critical"]
    for _, row in critical_rows.iterrows():
        patient_id = row.get("PatientID", "Unknown")
        message = (
            f"ALERT: Critical vital signs detected for Patient {patient_id}. "
            f"HR={row.get('HeartRate')}, BP={row.get('BP_Systolic')}/{row.get('BP_Diastolic')}, "
            f"Temp={row.get('Temperature')}°C, SpO2={row.get('SpO2')}%, RR={row.get('RespirationRate')}/min."
        )
        try:
            send_alert(message)
            st.session_state["alerts"].append({"patient_id": patient_id, "message": message})
        except Exception as exc:
            st.warning(f"Failed to send SMS for Patient {patient_id}: {exc}")


# ---------- Load / Train Model ----------
model = get_or_train_model()


# ---------- UI ----------
st.title("🩺 Real-Time Vital Sign Abnormality Detection")
st.caption("Continuous Remote Patient Monitoring with ML + SMS Alerts")

tab_upload, tab_results, tab_alerts, tab_model = st.tabs(
    [
        "Upload / Input Data",
        "Results",
        "Alerts Log",
        "Model Overview",
    ]
)


# ----- Tab: Upload / Input Data -----
with tab_upload:
    st.subheader("Provide Patient Vitals")
    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown("**Upload CSV/Excel**")
        uploaded = st.file_uploader(
            "Upload patient vitals file",
            type=["csv", "xlsx", "xls"],
        )
        if uploaded is not None:
            try:
                if uploaded.name.lower().endswith(".csv"):
                    df = pd.read_csv(uploaded)
                else:
                    df = pd.read_excel(uploaded)
                st.write("Preview:")
                st.dataframe(df.head(50), use_container_width=True)

                if st.button("Analyze Uploaded Data", type="primary"):
                    processed = preprocess_input_dataframe(df)
                    preds = predict_conditions(model, processed)
                    analyzed = processed.copy()
                    analyzed["Prediction"] = preds
                    analyzed["StatusBadge"] = analyzed["Prediction"].map(style_status)
                    st.session_state["analyzed_df"] = analyzed
                    trigger_alerts(analyzed)
                    st.success("Analysis complete. See Results tab.")
            except Exception as exc:
                st.error(f"Failed to read file: {exc}")

    with right_col:
        st.markdown("**Manual Entry**")
        with st.form("manual_form", clear_on_submit=False):
            pid = st.text_input("Patient ID", value="P_MANUAL")
            hr = st.number_input("Heart Rate (bpm)", min_value=0, max_value=260, value=80)
            bp_sys = st.number_input("Systolic BP (mmHg)", min_value=0, max_value=260, value=120)
            bp_dia = st.number_input("Diastolic BP (mmHg)", min_value=0, max_value=200, value=80)
            temp = st.number_input("Body Temperature (°C)", min_value=30.0, max_value=45.0, value=36.8, step=0.1)
            spo2 = st.number_input("SpO₂ (%)", min_value=50, max_value=100, value=98)
            rr = st.number_input("Respiration Rate (breaths/min)", min_value=5, max_value=60, value=16)
            submitted = st.form_submit_button("Analyze Manual Entry", type="primary")

        if submitted:
            manual_df = pd.DataFrame([
                {
                    "PatientID": pid,
                    "HeartRate": hr,
                    "BP_Systolic": bp_sys,
                    "BP_Diastolic": bp_dia,
                    "Temperature": temp,
                    "SpO2": spo2,
                    "RespirationRate": rr,
                }
            ])
            processed = preprocess_input_dataframe(manual_df)
            preds = predict_conditions(model, processed)
            analyzed = processed.copy()
            analyzed["Prediction"] = preds
            analyzed["StatusBadge"] = analyzed["Prediction"].map(style_status)
            st.session_state["analyzed_df"] = analyzed
            trigger_alerts(analyzed)
            st.success("Manual entry analyzed. See Results tab.")


# ----- Tab: Results -----
with tab_results:
    st.subheader("Analysis Results")
    if st.session_state["analyzed_df"].empty:
        st.info("No results yet. Upload data or use manual entry in the first tab.")
    else:
        df = st.session_state["analyzed_df"].copy()
        # Show color-coded badge column first
        display_df = df[["StatusBadge"] + [c for c in df.columns if c != "StatusBadge"]]
        st.dataframe(display_df, use_container_width=True)

        # Summary counts
        counts = df["Prediction"].value_counts().reindex(["Normal", "Warning", "Critical"], fill_value=0)
        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 Normal", int(counts.get("Normal", 0)))
        c2.metric("🟠 Warning", int(counts.get("Warning", 0)))
        c3.metric("🔴 Critical", int(counts.get("Critical", 0)))

        st.bar_chart(counts, use_container_width=True)

        # Download analyzed CSV
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download analyzed results (CSV)",
            data=csv_bytes,
            file_name="analyzed_results.csv",
            mime="text/csv",
        )

        if st.button("Clear Results"):
            st.session_state["analyzed_df"] = pd.DataFrame()
            st.experimental_rerun()


# ----- Tab: Alerts Log -----
with tab_alerts:
    st.subheader("SMS Alerts Log")
    if not st.session_state["alerts"]:
        st.info("No alerts sent yet.")
    else:
        log_df = pd.DataFrame(st.session_state["alerts"]) if st.session_state["alerts"] else pd.DataFrame()
        if not log_df.empty:
            st.dataframe(log_df, use_container_width=True)


# ----- Tab: Model Overview -----
with tab_model:
    st.subheader("Model Overview")
    st.write(
        "This app trains a small RandomForest model on synthetic data based on clinically-inspired thresholds."
    )

    st.markdown(
        """
        Training rules used to label synthetic data:

        - Critical if any of: HeartRate > 100, BP_Systolic > 140, Temperature > 38, SpO2 < 90
        - Warning if any of: HeartRate > 90, Temperature > 37.5
        - Otherwise Normal
        """
    )

    model_path = os.path.abspath("vitals_model.pkl")
    st.code(f"Model file: {model_path}")
    if os.path.exists(model_path):
        st.success("Model file found.")
    else:
        st.warning("Model file missing; it will be created on first run.")




# ---------- Requirements ----------
st.sidebar.header("Install Requirements")
if st.sidebar.button("Install Packages"):
    with st.spinner("Installing packages..."):
        os.system("pip install streamlit pandas openpyxl twilio")
        st.success("Packages installed. Please refresh the app.")


