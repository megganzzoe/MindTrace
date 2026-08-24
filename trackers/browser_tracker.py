from __future__ import annotations

import threading
import time
from datetime import datetime

import psutil
import win32gui

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv

# ---------------------------------------------------------
# MindTrace Real-Time Active Window Tracker
# ---------------------------------------------------------

INTERVAL_SECONDS = 1

BROWSER_COLUMNS = [
    "timestamp",
    "active_app",
    "window_title",
    "active_category",
    "tab_duration",
    "tab_switches",
    "productivity_ratio",
    "education_ratio",
    "coding_ratio",
    "social_media_ratio",
    "entertainment_ratio",
    "shopping_ratio",
    "career_ratio",
    "search_ratio",
    "late_night_ratio",
    "active_screen_minutes",
]

CATEGORY_KEYWORDS = {
    "Coding": [
        "leetcode", "github", "stackoverflow", "visual studio code",
        "vscode", "pycharm", "jupyter", "terminal", "colab", "kaggle"
    ],
    "Education": [
        "coursera", "udemy", "nptel", "khan academy",
        "wikipedia", "karunya", "classroom"
    ],
    "Productivity": [
        "chatgpt", "word", "excel", "powerpoint",
        "docs", "notion", "figma", "gmail", "calendar",
        "zoom", "teams"
    ],
    "Social Media": [
        "instagram", "facebook", "reddit", "twitter",
        "discord", "telegram", "snapchat", "whatsapp"
    ],
    "Entertainment": [
        "youtube", "spotify", "netflix", "prime video",
        "hotstar", "twitch"
    ],
    "Shopping": [
        "amazon", "flipkart", "myntra", "ajio", "nykaa"
    ],
    "Career": [
        "linkedin", "internshala", "indeed", "glassdoor", "naukri"
    ],
    "Search": [
        "google", "bing", "edge", "firefox", "chrome"
    ]
}


# ---------------------------------------------------------
# Get Active Window
# ---------------------------------------------------------

def get_active_window():
    hwnd = win32gui.GetForegroundWindow()

    title = win32gui.GetWindowText(hwnd)

    try:
        _, pid = win32gui.GetWindowThreadProcessId(hwnd)
        process = psutil.Process(pid).name().lower()
    except Exception:
        process = "unknown"

    return process, title.lower()


# ---------------------------------------------------------
# Categorize Window
# ---------------------------------------------------------

def classify(title, process):
    combined = f"{process} {title}"

    for category, words in CATEGORY_KEYWORDS.items():
        if any(word in combined for word in words):
            return category

    return "Other"


# ---------------------------------------------------------
# Build Browser Behaviour Record
# ---------------------------------------------------------

def build_browser_record(history, active_since, started, switches):
    process, title = get_active_window()
    category = classify(title, process)

    now = datetime.now()

    history.append((now, category))

    # Keep only last 5 minutes
    history[:] = [
        item for item in history
        if (now - item[0]).total_seconds() <= 300
    ]

    counts = {}

    for _, cat in history:
        counts[cat] = counts.get(cat, 0) + 1

    total = max(len(history), 1)

    active_minutes = round(
        (time.time() - started) / 60,
        2
    )

    return {
        "timestamp": now.isoformat(timespec="seconds"),
        "active_app": process,
        "window_title": title,
        "active_category": category,
        "tab_duration": round(time.time() - active_since, 2),
        "tab_switches": switches,

        "productivity_ratio": round(counts.get("Productivity", 0) / total * 100, 2),
        "education_ratio": round(counts.get("Education", 0) / total * 100, 2),
        "coding_ratio": round(counts.get("Coding", 0) / total * 100, 2),
        "social_media_ratio": round(counts.get("Social Media", 0) / total * 100, 2),
        "entertainment_ratio": round(counts.get("Entertainment", 0) / total * 100, 2),
        "shopping_ratio": round(counts.get("Shopping", 0) / total * 100, 2),
        "career_ratio": round(counts.get("Career", 0) / total * 100, 2),
        "search_ratio": round(counts.get("Search", 0) / total * 100, 2),

        "late_night_ratio": 100 if (now.hour >= 22 or now.hour <= 4) else 0,

        "active_screen_minutes": active_minutes,
    }


# ---------------------------------------------------------
# Run Live Tracker
# ---------------------------------------------------------

def run(stop_event=None):
    if stop_event is None:
        stop_event = threading.Event()

    print("Browser Tracker Running...")

    history = []

    started = time.time()
    active_since = time.time()

    last_window = ""
    switches = 0

    while not stop_event.wait(INTERVAL_SECONDS):

        process, title = get_active_window()
        current_window = f"{process}:{title}"

        if current_window != last_window:
            switches += 1
            last_window = current_window
            active_since = time.time()

        record = build_browser_record(
            history,
            active_since,
            started,
            switches
        )

        append_rolling_csv(
            "browser_summary.csv",
            record,
            BROWSER_COLUMNS
        )


# ---------------------------------------------------------

if __name__ == "__main__":
    run()