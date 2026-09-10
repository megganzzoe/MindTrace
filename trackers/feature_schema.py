from __future__ import annotations

"""
=========================================================
MindTrace V2 — Unified Feature Schema
=========================================================

This file defines ONE feature order used everywhere.

Imported by:
• live_feature_aggregator.py
• generate_dataset.py
• train_tabnet.py
• live_predict.py
• dashboard.py

IEEE Conference Version
=========================================================
"""

FEATURE_COLUMNS = [

    # ---------------- Keyboard ---------------- #

    "typing_speed",
    "instant_wpm",
    "keys_per_second",
    "typing_acceleration",
    "pause_frequency",
    "typing_fatigue",
    "keyboard_idle_ratio",
    "typing_consistency",
    "burst_intensity",

    # ---------------- Mouse ---------------- #

    "mouse_speed",
    "mouse_acceleration",
    "mouse_jitter",
    "cursor_distance",
    "scroll_velocity",
    "movement_entropy",
    "mouse_idle_ratio",
    "click_rate",

    # ---------------- Browser ---------------- #

    "productivity_ratio",
    "education_ratio",
    "coding_ratio",
    "social_media_ratio",
    "entertainment_ratio",
    "shopping_ratio",
    "career_ratio",
    "search_ratio",
    "late_night_ratio",

    # ---------------- Emotion ---------------- #

    "sentiment_score",
    "emotion_confidence",

    # ---------------- Behaviour ---------------- #

    "focus_score"
]

MODEL_COLUMNS = FEATURE_COLUMNS.copy()

FEATURE_LIMITS = {

    # Keyboard

    "typing_speed": 80,
    "instant_wpm": 80,
    "keys_per_second": 12,
    "typing_acceleration": 10,
    "pause_frequency": 8,
    "typing_fatigue": 100,
    "keyboard_idle_ratio": 1,
    "typing_consistency": 1,
    "burst_intensity": 20,

    # Mouse

    "mouse_speed": 2000,
    "mouse_acceleration": 4000,
    "mouse_jitter": 1500,
    "cursor_distance": 6000,
    "scroll_velocity": 30,
    "movement_entropy": 10,
    "mouse_idle_ratio": 1,
    "click_rate": 10,

    # Browser

    "productivity_ratio": 100,
    "education_ratio": 100,
    "coding_ratio": 100,
    "social_media_ratio": 100,
    "entertainment_ratio": 100,
    "shopping_ratio": 100,
    "career_ratio": 100,
    "search_ratio": 100,
    "late_night_ratio": 1,

    # Emotion

    "sentiment_score": 1,
    "emotion_confidence": 1,

    # Behaviour

    "focus_score": 100
}


def normalize_feature_dict(feature_dict: dict):
    """
    Normalize features to [0,1] using the limits above.
    Used ONLY during model training and prediction.
    """

    normalized = {}

    for feature in FEATURE_COLUMNS:

        value = float(feature_dict.get(feature, 0))

        limit = FEATURE_LIMITS.get(feature, 1)

        value = value / limit

        normalized[feature] = max(0.0, min(value, 1.0))

    return normalized


def empty_feature_record():
    """
    Creates a zero-filled feature dictionary.
    Useful if one tracker temporarily stops.
    """

    return {feature: 0.0 for feature in FEATURE_COLUMNS}