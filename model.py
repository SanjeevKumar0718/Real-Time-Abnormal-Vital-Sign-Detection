from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_PATH = "vitals_model.pkl"


def _label_row(hr: float, bp_sys: float, temp: float, spo2: float) -> str:
    if (hr > 100) or (bp_sys > 140) or (temp > 38) or (spo2 < 90):
        return "Critical"
    if (hr > 90) or (temp > 37.5):
        return "Warning"
    return "Normal"


def _generate_synthetic_dataset(n: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    patient_ids = [f"SYN_{i:04d}" for i in range(n)]
    heart_rate = rng.normal(loc=85, scale=20, size=n).clip(40, 180)
    bp_systolic = rng.normal(loc=125, scale=20, size=n).clip(80, 220)
    bp_diastolic = rng.normal(loc=80, scale=12, size=n).clip(40, 130)
    temperature = rng.normal(loc=36.9, scale=0.7, size=n).clip(34, 42)
    spo2 = rng.normal(loc=96, scale=3, size=n).clip(70, 100)
    respiration_rate = rng.normal(loc=17, scale=4, size=n).clip(8, 40)

    labels = [
        _label_row(hr=float(hr), bp_sys=float(sys), temp=float(t), spo2=float(s2))
        for hr, sys, t, s2 in zip(heart_rate, bp_systolic, temperature, spo2)
    ]

    df = pd.DataFrame(
        {
            "PatientID": patient_ids,
            "HeartRate": heart_rate.round(0).astype(int),
            "BP_Systolic": bp_systolic.round(0).astype(int),
            "BP_Diastolic": bp_diastolic.round(0).astype(int),
            "Temperature": temperature.round(1),
            "SpO2": spo2.round(0).astype(int),
            "RespirationRate": respiration_rate.round(0).astype(int),
            "Label": labels,
        }
    )
    return df


def _train_model(df: pd.DataFrame) -> Pipeline:
    feature_cols = [
        "HeartRate",
        "BP_Systolic",
        "BP_Diastolic",
        "Temperature",
        "SpO2",
        "RespirationRate",
    ]
    X = df[feature_cols]
    y = df["Label"]

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=42,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
    clf.fit(X, y)
    return clf


def get_or_train_model(model_path: str = MODEL_PATH) -> Pipeline:
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass

    df = _generate_synthetic_dataset()
    model = _train_model(df)
    joblib.dump(model, model_path)
    return model


def preprocess_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce expected columns, fix types, clip to plausible ranges, and return sanitized DF."""
    expected = [
        "PatientID",
        "HeartRate",
        "BP_Systolic",
        "BP_Diastolic",
        "Temperature",
        "SpO2",
        "RespirationRate",
    ]
    # Standardize column names (case-insensitive mapping)
    rename_map = {c.lower(): c for c in expected}
    df_cols_lower = {c.lower(): c for c in df.columns}
    for k_lower, v_std in rename_map.items():
        if k_lower in df_cols_lower and df_cols_lower[k_lower] != v_std:
            df = df.rename(columns={df_cols_lower[k_lower]: v_std})

    # Fill missing required columns
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan

    # Types and ranges
    df["PatientID"] = df["PatientID"].fillna("UNKNOWN").astype(str)

    numeric_specs = {
        "HeartRate": (0, 260, int),
        "BP_Systolic": (0, 260, int),
        "BP_Diastolic": (0, 200, int),
        "Temperature": (30.0, 45.0, float),
        "SpO2": (50, 100, int),
        "RespirationRate": (5, 60, int),
    }

    for col, (mn, mx, typ) in numeric_specs.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].clip(lower=mn, upper=mx)
        if typ is int:
            df[col] = df[col].round(0).astype("Int64").fillna(0).astype(int)
        else:
            df[col] = df[col].astype(float).fillna(mn)

    # Keep only expected ordering
    return df[expected]


def predict_conditions(model: Pipeline, df: pd.DataFrame) -> List[str]:
    feature_cols = [
        "HeartRate",
        "BP_Systolic",
        "BP_Diastolic",
        "Temperature",
        "SpO2",
        "RespirationRate",
    ]
    preds = model.predict(df[feature_cols])
    return preds.tolist()


