from __future__ import annotations

import threading
from pathlib import Path

import pandas as pd

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

KEYBOARD_FILE = DATA / "keyboard_metrics.csv"
MOUSE_FILE = DATA / "mouse_metrics.csv"
BROWSER_FILE = DATA / "browser_summary.csv"

LIVE_COLUMNS = [
    "timestamp",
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
    "distraction_score",
]


previous_keyboard = {}
previous_mouse = {}
previous_browser = {}


def latest_row(path):
    if not path.exists():
        return {}

    try:
        df = pd.read_csv(path)

        if df.empty:
            return {}

        return df.iloc[-1].to_dict()

    except Exception:
        return {}


def merge(previous, current):
    merged = previous.copy()

    for k, v in current.items():
        if pd.isna(v):
            continue

        merged[k] = v

    return merged


def build_record():

    global previous_keyboard
    global previous_mouse
    global previous_browser

    keyboard = merge(previous_keyboard, latest_row(KEYBOARD_FILE))
    mouse = merge(previous_mouse, latest_row(MOUSE_FILE))
    browser = merge(previous_browser, latest_row(BROWSER_FILE))

    previous_keyboard = keyboard
    previous_mouse = mouse
    previous_browser = browser

    coding = float(browser.get("coding_ratio", 0))
    productivity = float(browser.get("productivity_ratio", 0))
    education = float(browser.get("education_ratio", 0))

    social = float(browser.get("social_media_ratio", 0))
    entertainment = float(browser.get("entertainment_ratio", 0))
    shopping = float(browser.get("shopping_ratio", 0))

    focus = round(
        coding * 0.45 +
        productivity * 0.35 +
        education * 0.20,
        2
    )

    distraction = round(
        social * 0.55 +
        entertainment * 0.30 +
        shopping * 0.15,
        2
    )

    record = {
        "timestamp": keyboard.get(
            "timestamp",
            mouse.get(
                "timestamp",
                browser.get("timestamp")
            )
        ),

        # Keyboard (10)
        "typing_speed": float(keyboard.get("typing_speed", 0)),
        "instant_wpm": float(keyboard.get("instant_wpm", 0)),
        "keys_per_second": float(keyboard.get("keys_per_second", 0)),
        "typing_acceleration": float(keyboard.get("typing_acceleration", 0)),
        "pause_frequency": float(keyboard.get("pause_frequency", 0)),
        "typing_fatigue": float(keyboard.get("typing_fatigue", 0)),
        "keyboard_idle_ratio": float(keyboard.get("keyboard_idle_ratio", 0)),
        "typing_consistency": float(keyboard.get("typing_consistency", 0)),
        "burst_intensity": float(keyboard.get("burst_intensity", 0)),

        # Mouse (8)
        "mouse_speed": float(mouse.get("mouse_speed", 0)),
        "mouse_acceleration": float(mouse.get("mouse_acceleration", 0)),
        "mouse_jitter": float(mouse.get("mouse_jitter", 0)),
        "cursor_distance": float(mouse.get("cursor_distance", 0)),
        "scroll_velocity": float(mouse.get("scroll_velocity", 0)),
        "movement_entropy": float(mouse.get("movement_entropy", 0)),
        "mouse_idle_ratio": float(mouse.get("mouse_idle_ratio", 0)),
        "click_rate": float(mouse.get("click_rate", 0)),

        # Browser (9)
        "productivity_ratio": float(browser.get("productivity_ratio", 0)),
        "education_ratio": float(browser.get("education_ratio", 0)),
        "coding_ratio": float(browser.get("coding_ratio", 0)),
        "social_media_ratio": float(browser.get("social_media_ratio", 0)),
        "entertainment_ratio": float(browser.get("entertainment_ratio", 0)),
        "shopping_ratio": float(browser.get("shopping_ratio", 0)),
        "career_ratio": float(browser.get("career_ratio", 0)),
        "search_ratio": float(browser.get("search_ratio", 0)),
        "late_night_ratio": float(browser.get("late_night_ratio", 0)),

        # NLP placeholders
        "sentiment_score": 0.42,
        "emotion_confidence": 0.80,

        # Derived scores
        "focus_score": focus,
        "distraction_score": distraction,
    }

    return record


def run(stop_event=None, interval=3):

    if stop_event is None:
        stop_event = threading.Event()

    print("Live Feature Aggregator Running...")

    while not stop_event.wait(interval):

        try:
            record = build_record()

            append_rolling_csv(
                "live_features.csv",
                record,
                LIVE_COLUMNS
            )

        except Exception as e:
            print("Aggregator Error:", e)


if __name__ == "__main__":
    run()