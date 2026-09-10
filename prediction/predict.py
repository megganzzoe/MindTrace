import pandas as pd
import numpy as np
from datetime import datetime
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.preprocessing import LabelEncoder

# ==========================================================
# MindTrace Prediction Module (FINAL FIX)
# ==========================================================

print("=" * 60)
print("        MINDTRACE STRESS PREDICTION")
print("=" * 60)

# -----------------------------
# Load trained model
# -----------------------------
model = TabNetClassifier()
model.load_model("models/mindtrace_tabnet.zip")

# -----------------------------
# Load datasets
# -----------------------------
dataset = pd.read_csv("data/mindtrace_dataset.csv")
training_data = pd.read_csv("data/training_dataset.csv")
# Make prediction columns the correct datatype
dataset["stress_level"] = dataset.get("stress_level", "").astype("object")
dataset["stress_probability"] = pd.to_numeric(
    dataset.get("stress_probability", pd.Series(0, index=dataset.index)), errors="coerce"
).fillna(0.0).astype(float)
dataset["burnout_risk_index"] = pd.to_numeric(
    dataset.get("burnout_risk_index", pd.Series(0, index=dataset.index)), errors="coerce"
).fillna(0.0).astype(float)

# -----------------------------
# Add missing session columns
# -----------------------------
now = datetime.now()

defaults = {
    "session_id": now.strftime("%Y%m%d%H%M%S"),
    "date": now.strftime("%Y-%m-%d"),
    "time": now.strftime("%H:%M:%S"),
    "day_of_week": now.strftime("%A"),
    "stress_level": "",
    "stress_probability": 0.0,
    "burnout_risk_index": 0.0,
}

for col, value in defaults.items():
    if col not in dataset.columns:
        dataset[col] = value

# -----------------------------
# Latest session
# -----------------------------
latest = dataset.iloc[-1:].copy()

# -----------------------------
# IMPORTANT: Use SAME FEATURES as training dataset
# -----------------------------
feature_columns = training_data.drop(columns=["stress_level"]).columns.tolist()

# Add missing columns if needed
for col in feature_columns:
    if col not in latest.columns:
        latest[col] = 0

# Keep only training columns and convert to numeric
X = latest[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0)

print("\nFeatures used for prediction:", X.shape)

# -----------------------------
# Predict
# -----------------------------
prediction = model.predict(X.values)
probabilities = model.predict_proba(X.values)

encoder = LabelEncoder()
encoder.fit(["High", "Low", "Moderate"])

stress_level = encoder.inverse_transform(prediction)[0]
confidence = float(np.max(probabilities))

# -----------------------------
# Burnout Risk Index
# -----------------------------
burnout_score = (
    0.30 * float(latest["late_night_ratio"].iloc[0]) +
    0.25 * float(latest["social_media_ratio"].iloc[0]) +
    0.20 * float(latest["sentiment_score"].iloc[0]) * 100 +
    0.15 * float(latest["keyboard_idle_ratio"].iloc[0]) * 100 +
    0.10 * float(latest["mouse_idle_ratio"].iloc[0]) * 100
)

burnout_score = round(min(burnout_score, 100), 2)

# -----------------------------
# Save back into dataset
# -----------------------------
idx = dataset.index[-1]

dataset.loc[idx, "stress_level"] = stress_level
dataset.loc[idx, "stress_probability"] = round(confidence * 100, 2)
dataset.loc[idx, "burnout_risk_index"] = burnout_score

dataset.to_csv("data/mindtrace_dataset.csv", index=False)

# -----------------------------
# Output
# -----------------------------
print("\nPrediction Complete!")
print("-" * 30)
print(f"Stress Level       : {stress_level}")
print(f"Confidence         : {confidence*100:.2f}%")
print(f"Burnout Risk Index : {burnout_score}/100")

print("\nSaved to data/mindtrace_dataset.csv")