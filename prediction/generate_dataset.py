import pandas as pd
import numpy as np
import random
import os

# ======================================================
# MindTrace Synthetic Training Dataset Generator
# Creates 1000 behavioral samples for TabNet training
# ======================================================

os.makedirs("data", exist_ok=True)

np.random.seed(42)
random.seed(42)

rows = []

for i in range(1000):

    # Random stress category
    stress = random.choice(["Low", "Moderate", "High"])

    if stress == "Low":

        typing_speed = np.random.normal(65, 5)
        backspace = np.random.randint(2, 8)
        mouse_speed = np.random.normal(450, 50)
        scroll_velocity = np.random.randint(60, 140)
        idle_ratio = np.random.uniform(0.01, 0.10)
        sentiment_score = np.random.uniform(0.15, 0.45)
        social_ratio = np.random.uniform(5, 20)
        coding_ratio = np.random.uniform(25, 45)
        productivity_ratio = np.random.uniform(20, 40)
        late_night = np.random.uniform(0, 8)

    elif stress == "Moderate":

        typing_speed = np.random.normal(52, 6)
        backspace = np.random.randint(6, 13)
        mouse_speed = np.random.normal(580, 60)
        scroll_velocity = np.random.randint(120, 200)
        idle_ratio = np.random.uniform(0.08, 0.18)
        sentiment_score = np.random.uniform(0.45, 0.75)
        social_ratio = np.random.uniform(15, 35)
        coding_ratio = np.random.uniform(15, 30)
        productivity_ratio = np.random.uniform(15, 30)
        late_night = np.random.uniform(8, 18)

    else:   # High Stress

        typing_speed = np.random.normal(40, 6)
        backspace = np.random.randint(12, 20)
        mouse_speed = np.random.normal(720, 80)
        scroll_velocity = np.random.randint(180, 300)
        idle_ratio = np.random.uniform(0.15, 0.35)
        sentiment_score = np.random.uniform(0.75, 0.99)
        social_ratio = np.random.uniform(30, 60)
        coding_ratio = np.random.uniform(5, 20)
        productivity_ratio = np.random.uniform(5, 20)
        late_night = np.random.uniform(18, 35)

    row = {

        # Keyboard
        "typing_speed": round(typing_speed,2),
        "total_keys": np.random.randint(120,400),
        "backspace_count": backspace,
        "average_pause": round(np.random.uniform(0.15,1.2),3),
        "average_key_hold": round(np.random.uniform(0.08,0.25),3),
        "keyboard_idle_ratio": round(idle_ratio,3),

        # Mouse
        "cursor_distance": round(np.random.uniform(12000,45000),2),
        "mouse_speed": round(mouse_speed,2),
        "click_count": np.random.randint(20,120),
        "scroll_count": np.random.randint(50,250),
        "scroll_velocity": scroll_velocity,
        "mouse_idle_ratio": round(np.random.uniform(0.02,0.25),3),
        "movement_entropy": round(np.random.uniform(0.55,0.98),3),

        # Browser
        "coding_ratio": round(coding_ratio,2),
        "education_ratio": round(np.random.uniform(5,30),2),
        "productivity_ratio": round(productivity_ratio,2),
        "social_media_ratio": round(social_ratio,2),
        "entertainment_ratio": round(np.random.uniform(5,35),2),
        "career_ratio": round(np.random.uniform(2,20),2),
        "shopping_ratio": round(np.random.uniform(1,15),2),
        "news_ratio": round(np.random.uniform(0,10),2),
        "late_night_ratio": round(late_night,2),

        # NLP
        "sentiment_score": round(sentiment_score,3),
        "word_count": np.random.randint(20,180),
        "avg_sentence_length": round(np.random.uniform(5,22),2),
        "caps_ratio": round(np.random.uniform(0,0.25),3),
        "exclamation_count": np.random.randint(0,6),
        "question_count": np.random.randint(0,5),
        "lexical_diversity": round(np.random.uniform(0.45,0.95),3),

        # Label
        "stress_level": stress
    }

    rows.append(row)

dataset = pd.DataFrame(rows)

dataset.to_csv("data/training_dataset.csv", index=False)

print("="*60)
print("MindTrace Training Dataset Generated Successfully!")
print("="*60)
print(dataset.head())

print(f"\nShape : {dataset.shape}")
print("\nSaved as data/training_dataset.csv")