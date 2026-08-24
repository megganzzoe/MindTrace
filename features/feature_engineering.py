import pandas as pd
import os
from datetime import datetime

DATA_PATH = "data"
MASTER_FILE = os.path.join(DATA_PATH, "mindtrace_dataset.csv")

def load_latest(filename):
    df = pd.read_csv(os.path.join(DATA_PATH, filename))
    return df.iloc[-1]

# Load latest tracker outputs
keyboard = load_latest("keyboard_metrics.csv")
mouse = load_latest("mouse_metrics.csv")
browser = load_latest("browser_summary.csv")
text = load_latest("text_metrics.csv")

now = datetime.now()

row = {
    "session_id": now.strftime("%Y%m%d%H%M%S"),
    "date": now.strftime("%Y-%m-%d"),
    "time": now.strftime("%H:%M:%S"),
    "day_of_week": now.strftime("%A"),

    # Keyboard
    "typing_speed": keyboard["typing_speed"],
    "total_keys": keyboard["total_keys"],
    "backspace_count": keyboard["backspace_count"],
    "average_pause": keyboard["average_pause"],
    "average_key_hold": keyboard["average_key_hold"],
    "keyboard_idle_ratio": keyboard["idle_ratio"],

    # Mouse
    "cursor_distance": mouse["cursor_distance"],
    "mouse_speed": mouse["mouse_speed"],
    "click_count": mouse["click_count"],
    "scroll_count": mouse["scroll_count"],
    "scroll_velocity": mouse["scroll_velocity"],
    "mouse_idle_ratio": mouse["idle_mouse_ratio"],
    "movement_entropy": mouse["movement_entropy"],

    # Browser
    "coding_ratio": browser["coding_ratio"],
    "education_ratio": browser["education_ratio"],
    "productivity_ratio": browser["productivity_ratio"],
    "social_media_ratio": browser["social_media_ratio"],
    "entertainment_ratio": browser["entertainment_ratio"],
    "career_ratio": browser["career_ratio"],
    "shopping_ratio": browser["shopping_ratio"],
    "news_ratio": browser["news_ratio"],
    "late_night_ratio": browser["late_night_ratio"],

    # NLP
    "sentiment_label": text["sentiment_label"],
    "sentiment_score": text["sentiment_score"],
    "word_count": text["word_count"],
    "avg_sentence_length": text["avg_sentence_length"],
    "caps_ratio": text["caps_ratio"],
    "exclamation_count": text["exclamation_count"],
    "question_count": text["question_count"],
    "lexical_diversity": text["lexical_diversity"],

    # Prediction (empty for now)
    "stress_level": "",
    "stress_probability": "",
    "burnout_risk_index": ""
}

new_session = pd.DataFrame([row])

# ✅ Correct save logic
if os.path.exists(MASTER_FILE):
    existing = pd.read_csv(MASTER_FILE)
    final_df = pd.concat([existing, new_session], ignore_index=True)
else:
    final_df = new_session

final_df.to_csv(MASTER_FILE, index=False)

print("\nMindTrace dataset updated successfully!\n")
print(final_df.tail())