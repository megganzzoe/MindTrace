import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pytorch_tabnet.tab_model import TabNetClassifier

# ======================================================
# MindTraceNet - TabNet Stress Prediction Model
# ======================================================

os.makedirs("models", exist_ok=True)

print("="*60)
print("        TRAINING MINDTRACENET (TABNET)")
print("="*60)

# ------------------------------------------------------
# Load Dataset
# ------------------------------------------------------
dataset = pd.read_csv("data/training_dataset.csv")

print(f"\nDataset Loaded : {dataset.shape}")

# ------------------------------------------------------
# Features and Labels
# ------------------------------------------------------
X = dataset.drop(columns=["stress_level"])

y = dataset["stress_level"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Save label mapping
label_mapping = dict(zip(encoder.classes_,
                         encoder.transform(encoder.classes_)))

print("\nLabel Mapping")
print(label_mapping)

# ------------------------------------------------------
# Train Test Split
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X.values,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ------------------------------------------------------
# Initialize TabNet
# ------------------------------------------------------
model = TabNetClassifier(
    seed=42,
    verbose=10
)

# ------------------------------------------------------
# Train Model
# ------------------------------------------------------
model.fit(
    X_train,
    y_train,

    eval_set=[(X_test, y_test)],

    eval_name=["Validation"],

    eval_metric=["accuracy"],

    max_epochs=50,

    patience=10,

    batch_size=256,

    virtual_batch_size=128
)

# ------------------------------------------------------
# Predictions
# ------------------------------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n" + "="*60)
print("FINAL MODEL RESULTS")
print("="*60)

print(f"\nAccuracy : {accuracy*100:.2f}%")

# ------------------------------------------------------
# Classification Report
# ------------------------------------------------------
report = classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_
)

print("\nClassification Report\n")
print(report)

# ------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------
cm = confusion_matrix(y_test, predictions)

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

print("\nConfusion Matrix\n")
print(cm_df)

# Save confusion matrix
cm_df.to_csv("models/confusion_matrix.csv")

# ------------------------------------------------------
# Feature Importance
# ------------------------------------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nTop 10 Important Features\n")
print(importance.head(10))

# ------------------------------------------------------
# Save Model
# ------------------------------------------------------
model.save_model("models/mindtrace_tabnet")

print("\nModel Saved Successfully!")
print("Location : models/mindtrace_tabnet.zip")