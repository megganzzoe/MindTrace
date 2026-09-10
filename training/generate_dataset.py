from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "stress_dataset.csv"

np.random.seed(42)

SAMPLES_PER_CLASS = 1700      # Total ≈ 5100 samples

FEATURE_COLUMNS = [
    "typing_speed","instant_wpm","keys_per_second","typing_acceleration",
    "pause_frequency","typing_fatigue","keyboard_idle_ratio",
    "typing_consistency","burst_intensity","mouse_speed",
    "mouse_acceleration","mouse_jitter","cursor_distance",
    "scroll_velocity","movement_entropy","mouse_idle_ratio",
    "click_rate","productivity_ratio","education_ratio","coding_ratio",
    "social_media_ratio","entertainment_ratio","shopping_ratio",
    "career_ratio","search_ratio","late_night_ratio",
    "sentiment_score","emotion_confidence","focus_score"
]

# -------------------------------------------------------
# Helper functions
# -------------------------------------------------------

def clip(v, low, high):
    return float(np.clip(v, low, high))

def random_between(low, high):
    return np.random.uniform(low, high)

# -------------------------------------------------------
# Generate one sample
# -------------------------------------------------------

def generate_sample(label):

    if label == "Low":

        productivity = random_between(55,85)
        coding = random_between(35,75)
        education = random_between(15,45)
        social = random_between(0,20)
        entertainment = random_between(0,15)
        shopping = random_between(0,8)
        career = random_between(10,30)
        search = random_between(5,20)

        typing_speed = random_between(45,80)
        instant_wpm = typing_speed + np.random.normal(0,5)
        keys = random_between(5,9)

        pause = random_between(0,2)
        fatigue = random_between(5,25)
        idle_keyboard = random_between(0.02,0.15)

        consistency = random_between(0.75,1.0)
        burst = random_between(6,15)

        mouse_speed = random_between(250,900)
        mouse_acc = random_between(150,700)
        jitter = random_between(2,10)
        distance = random_between(800,3500)

        scroll = random_between(0,8)
        entropy = random_between(1.6,2.5)
        idle_mouse = random_between(0.02,0.18)

        clicks = random_between(2,7)

        sentiment = random_between(0.55,1.0)
        emotion = random_between(0.75,1.0)
        late = random_between(0,0.15)

        focus = random_between(75,98)
        stress_probability = random_between(5,30)

    elif label == "Moderate":

        productivity = random_between(30,60)
        coding = random_between(20,55)
        education = random_between(10,30)
        social = random_between(15,35)
        entertainment = random_between(10,25)
        shopping = random_between(5,15)
        career = random_between(5,20)
        search = random_between(15,35)

        typing_speed = random_between(28,55)
        instant_wpm = typing_speed + np.random.normal(0,6)
        keys = random_between(3,6)

        pause = random_between(2,5)
        fatigue = random_between(20,55)
        idle_keyboard = random_between(0.12,0.35)

        consistency = random_between(0.45,0.75)
        burst = random_between(3,10)

        mouse_speed = random_between(350,1200)
        mouse_acc = random_between(300,1000)
        jitter = random_between(6,20)
        distance = random_between(600,2500)

        scroll = random_between(3,12)
        entropy = random_between(1.2,2.1)
        idle_mouse = random_between(0.15,0.40)

        clicks = random_between(3,8)

        sentiment = random_between(0.25,0.60)
        emotion = random_between(0.55,0.85)
        late = random_between(0.10,0.40)

        focus = random_between(45,75)
        stress_probability = random_between(35,69)

    else:       # HIGH STRESS

        productivity = random_between(5,30)
        coding = random_between(0,25)
        education = random_between(0,15)
        social = random_between(30,60)
        entertainment = random_between(20,45)
        shopping = random_between(10,30)
        career = random_between(0,10)
        search = random_between(20,45)

        typing_speed = random_between(8,35)
        instant_wpm = typing_speed + np.random.normal(0,7)
        keys = random_between(0.8,4)

        pause = random_between(4,8)
        fatigue = random_between(55,95)
        idle_keyboard = random_between(0.30,0.70)

        consistency = random_between(0.10,0.50)
        burst = random_between(0,6)

        mouse_speed = random_between(150,1800)
        mouse_acc = random_between(600,1800)
        jitter = random_between(18,45)
        distance = random_between(250,1800)

        scroll = random_between(6,20)
        entropy = random_between(0.5,1.5)
        idle_mouse = random_between(0.35,0.80)

        clicks = random_between(0,4)

        sentiment = random_between(0.0,0.35)
        emotion = random_between(0.35,0.70)
        late = random_between(0.40,1.00)

        focus = random_between(5,45)
        stress_probability = random_between(70,98)

    typing_acceleration = np.random.normal(0,1.5)

    row = {
        "typing_speed": clip(typing_speed,0,80),
        "instant_wpm": clip(instant_wpm,0,90),
        "keys_per_second": clip(keys,0,10),
        "typing_acceleration": clip(typing_acceleration,-6,6),
        "pause_frequency": clip(pause,0,8),
        "typing_fatigue": clip(fatigue,0,100),
        "keyboard_idle_ratio": clip(idle_keyboard,0,1),
        "typing_consistency": clip(consistency,0,1),
        "burst_intensity": clip(burst,0,20),
        "mouse_speed": clip(mouse_speed,0,2000),
        "mouse_acceleration": clip(mouse_acc,0,2500),
        "mouse_jitter": clip(jitter,0,50),
        "cursor_distance": clip(distance,0,5000),
        "scroll_velocity": clip(scroll,0,25),
        "movement_entropy": clip(entropy,0,3),
        "mouse_idle_ratio": clip(idle_mouse,0,1),
        "click_rate": clip(clicks,0,12),
        "productivity_ratio": clip(productivity,0,100),
        "education_ratio": clip(education,0,100),
        "coding_ratio": clip(coding,0,100),
        "social_media_ratio": clip(social,0,100),
        "entertainment_ratio": clip(entertainment,0,100),
        "shopping_ratio": clip(shopping,0,100),
        "career_ratio": clip(career,0,100),
        "search_ratio": clip(search,0,100),
        "late_night_ratio": clip(late,0,1),
        "sentiment_score": clip(sentiment,0,1),
        "emotion_confidence": clip(emotion,0,1),
        "focus_score": clip(focus,0,100),
        "stress_probability": clip(stress_probability,0,100),
        "stress_level": label
    }

    return row

# -------------------------------------------------------
# Build dataset
# -------------------------------------------------------

rows = []

for label in ["Low","Moderate","High"]:
    for _ in range(SAMPLES_PER_CLASS):
        rows.append(generate_sample(label))

dataset = pd.DataFrame(rows)

dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

dataset.to_csv(DATA_PATH,index=False)

print("\n===============================")
print("MindTrace Dataset Generated")
print("===============================")
print("Shape:", dataset.shape)
print("\nLabel Distribution:")
print(dataset["stress_level"].value_counts())
print("\nSaved to:", DATA_PATH)