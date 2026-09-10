from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from pytorch_tabnet.tab_model import TabNetClassifier

try:
    from trackers.stream_utils import append_rolling_csv
    from trackers.feature_schema import FEATURE_COLUMNS
except ImportError:
    from stream_utils import append_rolling_csv
    from feature_schema import FEATURE_COLUMNS

# ==========================================================
# MindTrace V2 — IEEE Live Stress Prediction Engine
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = ROOT / "data" / "live_features.csv"
MODEL_PATH = ROOT / "models" / "mindtrace_tabnet.zip"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
ENCODER_PATH = ROOT / "models" / "label_encoder.pkl"

OUTPUT_COLUMNS = [
    "timestamp",
    "stress_probability",
    "stress_level",
    "prediction_confidence",
    "focus_score",
    "burnout_risk",
    "typing_fatigue",
    "mouse_speed",
    "cursor_distance",
    "social_media_ratio",
    "keyboard_idle_ratio",
    "mouse_idle_ratio",
    "pause_frequency",
    "late_night_ratio",
    "sentiment_score",
]

# ----------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------

model = TabNetClassifier()
model.load_model(str(MODEL_PATH))
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

print("TabNet model, scaler, and label encoder loaded successfully.")

previous_probability = 0.35

# ----------------------------------------------------------
# BURNOUT
# ----------------------------------------------------------

def burnout_score(row):

    burnout = (
        row["typing_fatigue"] * 0.30
        + row["pause_frequency"] * 4
        + row["keyboard_idle_ratio"] * 22
        + row["mouse_idle_ratio"] * 18
        + row["late_night_ratio"] * 28
        + row["social_media_ratio"] * 0.18
    )

    return round(min(max(burnout, 0), 100), 2)

# ----------------------------------------------------------
# ADAPTIVE SMOOTHING
# ----------------------------------------------------------

def smoothing_alpha(change):

    if change > 18:
        return 0.75

    if change > 8:
        return 0.55

    return 0.35

# ----------------------------------------------------------
# PREDICTION
# ----------------------------------------------------------

def predict_latest():

    global previous_probability

    if not FEATURE_FILE.exists():
        return

    df = pd.read_csv(FEATURE_FILE)

    if df.empty:
        return

    window = df.tail(5).fillna(0)

    latest = window.iloc[-1]
    averaged = window.mean(numeric_only=True)

    # ---------------- EXACT MODEL FEATURES ----------------

    feature_dict = {}

    for feature in FEATURE_COLUMNS:
        feature_dict[feature] = float(averaged.get(feature, 0))

    feature_frame = pd.DataFrame([feature_dict], columns=FEATURE_COLUMNS)
    X = scaler.transform(feature_frame).astype(np.float32)

    probs = model.predict_proba(X)[0]

    raw_probability = float(np.max(probs))
    confidence = round(raw_probability * 100, 2)

    predicted_class = int(np.argmax(probs))
    predicted_label = str(label_encoder.inverse_transform([predicted_class])[0])

    class_probability = float(probs[predicted_class])

    if predicted_label == "Low":
        stress = class_probability * 30
    elif predicted_label == "Moderate":
        stress = 35 + class_probability * 30
    else:
        stress = 70 + class_probability * 30

    # Behaviour change
    behaviour_change = float(
        window.std(numeric_only=True).mean()
    )

    alpha = smoothing_alpha(behaviour_change)

    stress = alpha * stress + (1 - alpha) * previous_probability * 100

    previous_probability = stress / 100

    # Behaviour correction (small only)

    stress += latest["typing_fatigue"] * 0.04
    stress += latest["social_media_ratio"] * 0.03
    stress -= latest["coding_ratio"] * 0.02
    stress -= latest["education_ratio"] * 0.02

    stress = round(max(min(stress, 99), 0), 2)

    level = predicted_label

    burnout = burnout_score(latest)

    record = {
        "timestamp": latest["timestamp"],
        "stress_probability": stress,
        "stress_level": level,
        "prediction_confidence": confidence,
        "focus_score": latest["focus_score"],
        "burnout_risk": burnout,
        "typing_fatigue": latest["typing_fatigue"],
        "mouse_speed": latest["mouse_speed"],
        "cursor_distance": latest["cursor_distance"],
        "social_media_ratio": latest["social_media_ratio"],
        "keyboard_idle_ratio": latest["keyboard_idle_ratio"],
        "mouse_idle_ratio": latest["mouse_idle_ratio"],
        "pause_frequency": latest["pause_frequency"],
        "late_night_ratio": latest["late_night_ratio"],
        "sentiment_score": latest["sentiment_score"],
    }

    append_rolling_csv(
        "live_stress.csv",
        record,
        OUTPUT_COLUMNS,
    )

    print(
        f"Stress: {stress:.1f}% | "
        f"Confidence: {confidence:.0f}% | "
        f"Focus: {latest['focus_score']:.1f} | "
        f"Burnout: {burnout:.1f} | "
        f"Level: {level}"
    )

# ----------------------------------------------------------
# LOOP
# ----------------------------------------------------------

def run(stop_event=None, interval=3):

    if stop_event is None:
        stop_event = threading.Event()

    print("Live Prediction Engine Running...")

    while not stop_event.wait(interval):

        try:
            predict_latest()

        except Exception as e:
            print("Prediction Error:", e)


if __name__ == "__main__":
    run()