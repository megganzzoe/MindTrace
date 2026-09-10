from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

live = pd.read_csv(ROOT / "data" / "live_features.csv")
stress = pd.read_csv(ROOT / "data" / "live_stress.csv")

dataset = live.copy()
dataset["stress_probability"] = stress["stress_probability"]

# Create labels from probabilities
low_threshold = dataset["stress_probability"].quantile(0.33)
high_threshold = dataset["stress_probability"].quantile(0.66)

def assign_label(prob):
    if prob <= low_threshold:
        return "Low"
    elif prob <= high_threshold:
        return "Moderate"
    else:
        return "High"

dataset["stress_level"] = dataset["stress_probability"].apply(assign_label)

# -------- Balance all three classes --------
target_size = 100

balanced = []

for label in ["Low", "Moderate", "High"]:
    group = dataset[dataset["stress_level"] == label]

    if len(group) >= target_size:
        group = group.sample(target_size, random_state=42)
    else:
        group = group.sample(target_size, replace=True, random_state=42)

    balanced.append(group)

balanced_dataset = (
    pd.concat(balanced)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

balanced_dataset.to_csv(ROOT / "data" / "stress_dataset.csv", index=False)

print("\nBalanced dataset created successfully!")
print(balanced_dataset["stress_level"].value_counts())
print("Shape:", balanced_dataset.shape)