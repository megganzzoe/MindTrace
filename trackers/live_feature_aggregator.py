from __future__ import annotations

"""
=========================================================
MindTrace V2 — Live Feature Aggregator
=========================================================

Merges keyboard, mouse, browser and sentiment trackers
every 3 seconds into ONE live feature stream.

Outputs:
    data/live_features.csv

Compatible with:
    feature_schema.py
    live_predict.py
=========================================================
"""

import threading
import time
from pathlib import Path

import pandas as pd

try:
    from .stream_utils import append_rolling_csv, latest_csv
    from .feature_schema import FEATURE_COLUMNS, empty_feature_record
except ImportError:
    from stream_utils import append_rolling_csv, latest_csv
    from feature_schema import FEATURE_COLUMNS, empty_feature_record


# -----------------------------------------------------
# PATHS
# -----------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

OUTPUT_COLUMNS = ["timestamp"] + FEATURE_COLUMNS + ["distraction_score"]

# Keeps previous values if a tracker pauses for a few seconds.
LAST_VALUES = empty_feature_record()


# -----------------------------------------------------
# HELPERS
# -----------------------------------------------------

def safe_float(value, default=0.0):
    """Safely convert CSV values into floats."""

    try:
        if value is None:
            return default

        if value == "":
            return default

        if pd.isna(value):
            return default

        return float(value)

    except Exception:
        return default


def load_tracker(filename):
    """
    Reads the latest row from a tracker CSV.
    Returns {} if the file doesn't exist or is empty.
    """

    try:
        row = latest_csv(filename)

        if row is None:
            return {}

        return dict(row)

    except Exception:
        return {}


# -----------------------------------------------------
# FOCUS / DISTRACTION ENGINE
# -----------------------------------------------------

def calculate_focus(browser, keyboard, mouse):
    """
    Behaviour-derived focus score.
    """

    focus = 50

    # Positive behaviour
    focus += safe_float(browser.get("coding_ratio")) * 0.30
    focus += safe_float(browser.get("productivity_ratio")) * 0.25
    focus += safe_float(browser.get("education_ratio")) * 0.20

    focus += safe_float(keyboard.get("typing_consistency")) * 15
    focus += safe_float(keyboard.get("typing_speed")) * 0.10

    # Negative behaviour
    focus -= safe_float(browser.get("social_media_ratio")) * 0.35
    focus -= safe_float(browser.get("entertainment_ratio")) * 0.25
    focus -= safe_float(browser.get("shopping_ratio")) * 0.15

    focus -= safe_float(mouse.get("mouse_idle_ratio")) * 25
    focus -= safe_float(keyboard.get("keyboard_idle_ratio")) * 20

    return round(max(0, min(focus, 100)), 2)


def calculate_distraction(browser, mouse):
    """
    Opposite of focus.
    """

    score = (
        safe_float(browser.get("social_media_ratio")) * 0.45
        + safe_float(browser.get("entertainment_ratio")) * 0.25
        + safe_float(browser.get("shopping_ratio")) * 0.15
        + safe_float(mouse.get("mouse_idle_ratio")) * 20
    )

    return round(max(0, min(score, 100)), 2)


# -----------------------------------------------------
# MAIN FEATURE MERGER
# -----------------------------------------------------

def build_live_record():
    keyboard = load_tracker("keyboard_metrics.csv")
    mouse = load_tracker("mouse_metrics.csv")
    browser = load_tracker("browser_summary.csv")
    sentiment = load_tracker("text_metrics.csv")

    record = {}

    for feature in FEATURE_COLUMNS:

        value = None

        if feature in keyboard:
            value = keyboard[feature]

        elif feature in mouse:
            value = mouse[feature]

        elif feature in browser:
            value = browser[feature]

        elif feature in sentiment:
            value = sentiment[feature]

        # Preserve previous valid value if tracker is idle.
        if value is None or value == "":
            value = LAST_VALUES.get(feature, 0)

        value = safe_float(value)

        record[feature] = value
        LAST_VALUES[feature] = value

    # -------------------------------------------------
    # Sentiment fallback
    # -------------------------------------------------

    if "sentiment_score" not in sentiment:
        record["sentiment_score"] = LAST_VALUES.get("sentiment_score", 0)

    if "emotion_confidence" not in sentiment:
        record["emotion_confidence"] = LAST_VALUES.get("emotion_confidence", 0)

    # -------------------------------------------------
    # Behaviour Scores
    # -------------------------------------------------

    focus = calculate_focus(browser, keyboard, mouse)

    record["focus_score"] = focus

    distraction = calculate_distraction(browser, mouse)

    record["distraction_score"] = distraction

    # Timestamp
    record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    return record


# -----------------------------------------------------
# STREAM LOOP
# -----------------------------------------------------

def run(stop_event=None, interval=3):

    if stop_event is None:
        stop_event = threading.Event()

    print("Live Feature Aggregator Running...")

    while not stop_event.wait(interval):

        try:
            record = build_live_record()

            append_rolling_csv(
                "live_features.csv",
                record,
                OUTPUT_COLUMNS,
            )

        except Exception as e:
            print("Aggregator Error:", e)


# -----------------------------------------------------

if __name__ == "__main__":
    run()