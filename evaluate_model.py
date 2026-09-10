from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    roc_auc_score,
    log_loss,
)

from pytorch_tabnet.tab_model import TabNetClassifier

# =====================================================
# PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

DATASET_PATH = ROOT / "data" / "stress_dataset.csv"
MODEL_PATH = ROOT / "models" / "mindtrace_tabnet.zip"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
ENCODER_PATH = ROOT / "models" / "label_encoder.pkl"
MODELS_DIR = ROOT / "models"

# =====================================================
# LOAD FEATURE SCHEMA
# =====================================================

from trackers.feature_schema import FEATURE_COLUMNS

print(f"[schema] Loaded {len(FEATURE_COLUMNS)} features.")

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(DATASET_PATH)

print(f"[data] Loaded {len(df)} labeled rows from stress_dataset.csv.")

TARGET_COLUMN = "stress_level"

X = df[FEATURE_COLUMNS].copy()
y_labels = df[TARGET_COLUMN]

# =====================================================
# LOAD LABEL ENCODER
# =====================================================

label_encoder = joblib.load(ENCODER_PATH)
y = label_encoder.transform(y_labels)

print("[encoder] Loaded label encoder.")

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    stratify=y,
    random_state=42,
)

print(f"[split] Test samples: {len(X_test)}")

# =====================================================
# LOAD SCALER
# =====================================================

scaler = joblib.load(SCALER_PATH)

X_test_scaled = scaler.transform(X_test)

print("[scaler] Loaded saved scaler.")

# =====================================================
# LOAD TABNET
# =====================================================

model = TabNetClassifier()
model.load_model(str(MODEL_PATH))

print("[model] Loaded trained TabNet model.")

# =====================================================
# PREDICTION
# =====================================================

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)

print(f"[predict] Generated predictions for {len(y_pred)} samples.")

true_labels = label_encoder.inverse_transform(y_test)
pred_labels = label_encoder.inverse_transform(y_pred)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(true_labels, pred_labels)

precision, recall, f1, _ = precision_recall_fscore_support(
    true_labels,
    pred_labels,
    average="macro",
    zero_division=0,
)

balanced_acc = balanced_accuracy_score(true_labels, pred_labels)
mcc = matthews_corrcoef(true_labels, pred_labels)
kappa = cohen_kappa_score(true_labels, pred_labels)

try:
    roc_auc = roc_auc_score(
        y_test,
        y_prob,
        multi_class="ovr",
    )
except Exception:
    roc_auc = np.nan

try:
    loss = log_loss(y_test, y_prob)
except Exception:
    loss = np.nan

# =====================================================
# SAVE REPORTS
# =====================================================

cm = pd.DataFrame(
    confusion_matrix(
        true_labels,
        pred_labels,
        labels=label_encoder.classes_,
    ),
    index=label_encoder.classes_,
    columns=label_encoder.classes_,
)

cm.to_csv(MODELS_DIR / "confusion_matrix.csv")

report = classification_report(
    true_labels,
    pred_labels,
    labels=label_encoder.classes_,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0,
)

pd.DataFrame(report).transpose().to_csv(
    MODELS_DIR / "classification_report.csv"
)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

try:
    importance = model.feature_importances_
except Exception:
    explain_matrix, _ = model.explain(X_test_scaled)
    importance = explain_matrix.mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Importance": importance
})

importance_df.sort_values(
    "Importance",
    ascending=False
).to_csv(
    MODELS_DIR / "feature_importance.csv",
    index=False,
)

# =====================================================
# LATENCY BENCHMARK
# =====================================================

runs = 100

start = time.perf_counter()

for _ in range(runs):
    model.predict(X_test_scaled[:1])

latency = (time.perf_counter() - start) / runs * 1000

batch_start = time.perf_counter()
model.predict(X_test_scaled)
batch_time = (time.perf_counter() - batch_start) * 1000

throughput = len(X_test_scaled) / (batch_time / 1000)

model_size = MODEL_PATH.stat().st_size / (1024 * 1024)

# =====================================================
# SAVE SUMMARY
# =====================================================

summary = f"""
MindTrace TabNet Evaluation

Dataset Size : {len(df)}
Test Size    : {len(X_test)}

Accuracy     : {accuracy*100:.2f}%
Precision    : {precision*100:.2f}%
Recall       : {recall*100:.2f}%
F1 Score     : {f1*100:.2f}%
ROC-AUC      : {roc_auc:.3f}
Balanced Acc : {balanced_acc*100:.2f}%
MCC          : {mcc:.3f}
Kappa        : {kappa:.3f}
Log Loss     : {loss:.4f}

Latency      : {latency:.3f} ms
Batch Time   : {batch_time:.2f} ms
Throughput   : {throughput:.1f} predictions/sec
Model Size   : {model_size:.3f} MB
"""

(ROOT / "reports").mkdir(exist_ok=True)

with open(ROOT / "reports" / "evaluation_summary.txt", "w") as f:
    f.write(summary)

# =====================================================
# PRINT RESULTS
# =====================================================

print("\n" + "=" * 60)
print(" MindTrace — TabNet Evaluation ")
print("=" * 60)

print(f"Accuracy           : {accuracy*100:.2f}%")
print(f"Precision (Macro)  : {precision*100:.2f}%")
print(f"Recall (Macro)     : {recall*100:.2f}%")
print(f"F1 Score (Macro)   : {f1*100:.2f}%")
print(f"ROC-AUC            : {roc_auc:.3f}")
print(f"Balanced Accuracy  : {balanced_acc*100:.2f}%")
print(f"MCC                : {mcc:.3f}")
print(f"Cohen Kappa        : {kappa:.3f}")
print(f"Log Loss           : {loss:.4f}")

print("\nLatency            : %.3f ms/sample" % latency)
print("Throughput         : %.1f predictions/sec" % throughput)
print("Model Size         : %.3f MB" % model_size)

print("\nClassification Report\n")
print(
    classification_report(
        true_labels,
        pred_labels,
        labels=label_encoder.classes_,
        target_names=label_encoder.classes_,
        zero_division=0,
    )
)

print("Reports saved in /models and /reports.")