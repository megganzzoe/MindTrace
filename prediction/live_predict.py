from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
from pytorch_tabnet.tab_model import TabNetClassifier

try:
    from trackers.stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv


# ==========================================================
# MindTrace - Real-Time Stress Prediction Engine (IEEE FINAL)
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = ROOT / "data" / "live_features.csv"
MODEL_PATH = ROOT / "models" / "mindtrace_tabnet.zip"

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

# ==========================================================
# LOAD TABNET MODEL
# ==========================================================

model = TabNetClassifier()
model.load_model(str(MODEL_PATH))
print("TabNet Model Loaded Successfully.")

# Previous prediction for smoothing
previous_stress = 35.0

# Rolling history for smoothing
stress_history = []

# ==========================================================
# TABNET FEATURE ORDER (29 FEATURES EXACTLY)
# ==========================================================

MODEL_FEATURES = [
    "typing_speed",
    "instant_wpm",
    "keys_per_second",
    "typing_acceleration",
    "pause_frequency",
    "typing_fatigue",
    "keyboard_idle_ratio",
    "typing_consistency",
    "burst_intensity",
    "mouse_speed",
    "mouse_acceleration",
    "mouse_jitter",
    "cursor_distance",
    "scroll_velocity",
    "movement_entropy",
    "mouse_idle_ratio",
    "click_rate",
    "productivity_ratio",
    "education_ratio",
    "coding_ratio",
    "social_media_ratio",
    "entertainment_ratio",
    "shopping_ratio",
    "career_ratio",
    "search_ratio",
    "late_night_ratio",
    "sentiment_score",
    "emotion_confidence",
    "focus_score",
]

# ==========================================================
# FEATURE NORMALIZATION
# ==========================================================

LIMITS = {
    "typing_speed": 80,
    "instant_wpm": 80,
    "keys_per_second": 12,
    "typing_acceleration": 10,
    "pause_frequency": 8,
    "typing_fatigue": 100,
    "keyboard_idle_ratio": 1,
    "typing_consistency": 1,
    "burst_intensity": 20,
    "mouse_speed": 2000,
    "mouse_acceleration": 4000,
    "mouse_jitter": 1500,
    "cursor_distance": 6000,
    "scroll_velocity": 30,
    "movement_entropy": 10,
    "mouse_idle_ratio": 1,
    "click_rate": 10,
    "productivity_ratio": 100,
    "education_ratio": 100,
    "coding_ratio": 100,
    "social_media_ratio": 100,
    "entertainment_ratio": 100,
    "shopping_ratio": 100,
    "career_ratio": 100,
    "search_ratio": 100,
    "late_night_ratio": 1,
    "sentiment_score": 1,
    "emotion_confidence": 1,
    "focus_score": 100,
}


def normalize_features(features):
    normalized = {}

    for feature in MODEL_FEATURES:
        value = float(features.get(feature, 0))

        if feature in LIMITS:
            value /= LIMITS[feature]

        normalized[feature] = max(0.0, min(value, 1.0))

    return np.array([normalized[f] for f in MODEL_FEATURES], dtype=np.float32)


# ==========================================================
# FOCUS SCORE
# ==========================================================

def calculate_focus(row):
    score = 50

    score += row.get("coding_ratio", 0) * 0.35
    score += row.get("productivity_ratio", 0) * 0.25
    score += row.get("education_ratio", 0) * 0.20

    score -= row.get("social_media_ratio", 0) * 0.30
    score -= row.get("entertainment_ratio", 0) * 0.20

    score -= row.get("keyboard_idle_ratio", 0) * 25
    score -= row.get("mouse_idle_ratio", 0) * 20

    return round(max(0, min(score, 100)), 2)


# ==========================================================
# BURNOUT SCORE
# ==========================================================

def calculate_burnout(row):
    score = 0

    score += row.get("typing_fatigue", 0) * 0.35
    score += row.get("keyboard_idle_ratio", 0) * 18
    score += row.get("mouse_idle_ratio", 0) * 15
    score += row.get("pause_frequency", 0) * 4
    score += row.get("late_night_ratio", 0) * 18
    score += row.get("social_media_ratio", 0) * 0.15

    score -= row.get("coding_ratio", 0) * 0.08
    score -= row.get("education_ratio", 0) * 0.05

    return round(max(0, min(score, 100)), 2)


# ==========================================================
# ADAPTIVE SMOOTHING
# ==========================================================

def adaptive_alpha(change):
    if change > 20:
        return 0.85
    elif change > 8:
        return 0.60
    return 0.35


# ==========================================================
# MAIN PREDICTION
# ==========================================================

def predict_latest():
    global previous_stress

    if not FEATURE_FILE.exists():
        return

    try:
        df = pd.read_csv(FEATURE_FILE)
    except Exception:
        return

    if df.empty:
        return

    # Last 10 windows
    window = df.tail(10).fillna(0)

    latest = window.iloc[-1]
    averaged = window.mean(numeric_only=True)

    focus = calculate_focus(latest)
    burnout = calculate_burnout(latest)

    averaged["focus_score"] = focus

    # Remove dashboard-only column
    averaged = averaged.drop(labels=["distraction_score"], errors="ignore")

    X = normalize_features(averaged).reshape(1, -1)

    probabilities = model.predict_proba(X)[0]
    probability = float(probabilities[1])

    # Dynamic confidence
    margin = abs(probabilities[1] - probabilities[0])
    confidence = round(55 + margin * 45, 2)

    # Rolling smoothing
    stress_history.append(probability)

    if len(stress_history) > 8:
        stress_history.pop(0)

    probability = float(np.mean(stress_history))

    behaviour_change = float(window.std(numeric_only=True).mean())
    alpha = adaptive_alpha(behaviour_change)

    stress = alpha * probability * 100 + (1 - alpha) * previous_stress
    previous_stress = stress

    # Behaviour adjustments
    stress += latest.get("typing_fatigue", 0) * 0.05
    stress += latest.get("social_media_ratio", 0) * 0.03
    stress += latest.get("keyboard_idle_ratio", 0) * 8
    stress += latest.get("mouse_idle_ratio", 0) * 6
    stress -= latest.get("coding_ratio", 0) * 0.02
    stress -= latest.get("education_ratio", 0) * 0.02

    stress = round(max(0, min(stress, 99)), 2)

    # Classification
    if stress < 40:
        level = "Low"
    elif stress < 70:
        level = "Medium"
    else:
        level = "High"

    record = {
        "timestamp": latest["timestamp"],
        "stress_probability": stress,
        "stress_level": level,
        "prediction_confidence": confidence,
        "focus_score": focus,
        "burnout_risk": burnout,
        "typing_fatigue": latest.get("typing_fatigue", 0),
        "mouse_speed": latest.get("mouse_speed", 0),
        "cursor_distance": latest.get("cursor_distance", 0),
        "social_media_ratio": latest.get("social_media_ratio", 0),
        "keyboard_idle_ratio": latest.get("keyboard_idle_ratio", 0),
        "mouse_idle_ratio": latest.get("mouse_idle_ratio", 0),
        "pause_frequency": latest.get("pause_frequency", 0),
        "late_night_ratio": latest.get("late_night_ratio", 0),
        "sentiment_score": latest.get("sentiment_score", 0),
    }

    append_rolling_csv("live_stress.csv", record, OUTPUT_COLUMNS)

    print(
        f"Stress: {stress:.1f}% | "
        f"Confidence: {confidence:.0f}% | "
        f"Focus: {focus:.1f} | "
        f"Burnout: {burnout:.1f} | "
        f"Level: {level}"
    )


# ==========================================================
# RUN LOOP
# ==========================================================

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