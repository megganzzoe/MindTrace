"""
train_baseline_models.py
=========================
MindTrace — Baseline Model Comparison Script (standalone version)

Purpose
-------
Trains and evaluates several standard classifiers (Logistic Regression,
Decision Tree, Random Forest, SVM, MLP, and XGBoost if installed) on
your real stress_dataset.csv, using the same 29-feature schema and the
same 85/15 stratified split convention as the rest of the MindTrace
pipeline, so the resulting comparison table is measured on real data
rather than invented.

This version is fully standalone — it does NOT import anything from
evaluate_model.py, so it will run correctly regardless of how that
script is written or organized on your machine. It looks for a saved
scaler/label encoder if you have one, and falls back to fitting its
own if not, clearly stating which it used either way.

Output
------
models/baseline_comparison.csv — one row per model with accuracy,
precision_macro, recall_macro, f1_macro, roc_auc_macro_ovr.

If models/model_metrics.csv exists (written by evaluate_model.py), its
TabNet row is folded into the same comparison table.

Run with:
    python train_baseline_models.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

try:
    import joblib
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
TRACKERS_DIR = PROJECT_ROOT / "trackers"

DATASET_PATH = DATA_DIR / "stress_dataset.csv"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
TABNET_METRICS_PATH = MODELS_DIR / "model_metrics.csv"
OUTPUT_PATH = MODELS_DIR / "baseline_comparison.csv"

TARGET_COLUMN = "stress_level"
NON_FEATURE_COLUMNS = {"timestamp", "Timestamp", TARGET_COLUMN,
                        "index", "Unnamed: 0"}
CLASS_NAMES = ["Low", "Moderate", "High"]

RANDOM_STATE = 42
TEST_SIZE = 0.15

FALLBACK_FEATURE_COLUMNS = [
    "typing_speed", "instant_wpm", "keys_per_second", "typing_acceleration",
    "pause_frequency", "typing_fatigue", "keyboard_idle_ratio",
    "typing_consistency", "burst_intensity",
    "mouse_speed", "mouse_acceleration", "mouse_jitter", "cursor_distance",
    "scroll_velocity", "movement_entropy", "mouse_idle_ratio", "click_rate",
    "productivity_ratio", "education_ratio", "coding_ratio",
    "social_media_ratio", "entertainment_ratio", "shopping_ratio",
    "career_ratio", "search_ratio", "late_night_ratio",
    "sentiment_score", "emotion_confidence", "focus_score",
]


def load_feature_columns(df: pd.DataFrame) -> list[str]:
    schema_columns = None
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from trackers import feature_schema  # type: ignore
        for attr in ("FEATURE_COLUMNS", "FEATURES", "FEATURE_ORDER",
                     "feature_columns", "FEATURE_LIST"):
            if hasattr(feature_schema, attr):
                candidate = getattr(feature_schema, attr)
                if isinstance(candidate, (list, tuple)) and len(candidate) > 0:
                    schema_columns = list(candidate)
                    print(f"[schema] Loaded {len(schema_columns)} feature "
                          f"columns from trackers/feature_schema.py "
                          f"({attr}).")
                    break
    except Exception as exc:
        print(f"[schema] Could not import trackers/feature_schema.py "
              f"({exc.__class__.__name__}: {exc}); using built-in schema.")

    if schema_columns is None:
        schema_columns = FALLBACK_FEATURE_COLUMNS
        print("[schema] Using built-in 29-feature fallback schema.")

    resolved = [c for c in schema_columns
                if c in df.columns and c not in NON_FEATURE_COLUMNS]
    missing = [c for c in schema_columns if c not in resolved]
    if missing:
        print(f"[schema] {len(missing)} schema column(s) not found in the "
              f"dataset and were skipped: {missing}")
    if not resolved:
        raise ValueError(
            "No feature columns from the schema were found in "
            f"{DATASET_PATH.name}."
        )
    return resolved


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}.")
    df = pd.read_csv(DATASET_PATH)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in "
            f"{DATASET_PATH.name}. Columns present: {list(df.columns)}"
        )
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    print(f"[data] Loaded {len(df)} labeled rows from {DATASET_PATH.name}.")
    return df


def encode_labels(y_raw: pd.Series) -> np.ndarray:
    """
    Handles both already-numeric labels (0/1/2) and string labels
    (Low/Moderate/High), using the saved label_encoder.pkl if present so
    the class-to-index mapping matches what the TabNet model was trained
    on. Falls back to a fixed Low/Moderate/High -> 0/1/2 mapping if no
    saved encoder is found and the labels are strings.
    """
    if pd.api.types.is_numeric_dtype(y_raw):
        return y_raw.astype(int).to_numpy()

    if LABEL_ENCODER_PATH.exists() and _HAS_JOBLIB:
        encoder = joblib.load(LABEL_ENCODER_PATH)
        print(f"[labels] Loaded saved label encoder from "
              f"{LABEL_ENCODER_PATH.name}.")
        return encoder.transform(y_raw.astype(str))

    print("[labels] No saved label encoder found; mapping string labels "
          "Low/Moderate/High -> 0/1/2 directly.")
    mapping = {"Low": 0, "Moderate": 1, "High": 2}
    return y_raw.astype(str).map(mapping).to_numpy()


def get_split(df: pd.DataFrame, feature_cols: list[str]):
    X = df[feature_cols].copy()
    y = encode_labels(df[TARGET_COLUMN])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[split] Train: {len(X_train)} | Test: {len(X_test)} "
          f"(stratified {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}, "
          f"random_state={RANDOM_STATE})")
    return X_train, X_test, y_train, y_test


def get_scaler(X_train: pd.DataFrame):
    if SCALER_PATH.exists() and _HAS_JOBLIB:
        scaler = joblib.load(SCALER_PATH)
        print(f"[scaler] Loaded saved scaler from {SCALER_PATH.name}.")
        return scaler, True
    print("[scaler] No saved scaler found; fitting a new StandardScaler "
          "on the training split as a fallback.")
    scaler = StandardScaler()
    scaler.fit(X_train.values)
    return scaler, False


def evaluate_one(name, model, X_train, y_train, X_test, y_test) -> dict:
    print(f"[train] Fitting {name} ...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    if y_proba is not None:
        try:
            result["roc_auc_macro_ovr"] = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average="macro",
                labels=list(range(len(CLASS_NAMES))),
            )
        except ValueError as exc:
            print(f"[warn] ROC-AUC could not be computed for {name}: {exc}")
            result["roc_auc_macro_ovr"] = float("nan")
    else:
        result["roc_auc_macro_ovr"] = float("nan")

    print(f"[done] {name}: accuracy={result['accuracy']*100:.2f}%  "
          f"f1_macro={result['f1_macro']*100:.2f}%")
    return result


def main():
    df = load_dataset()
    feature_cols = load_feature_columns(df)
    X_train_raw, X_test_raw, y_train, y_test = get_split(df, feature_cols)
    scaler, used_saved_scaler = get_scaler(X_train_raw)
    X_train = scaler.transform(X_train_raw.values)
    X_test = scaler.transform(X_test_raw.values)
    print(f"[scaler] Source: "
          f"{'saved models/scaler.pkl' if used_saved_scaler else 'fitted fallback'}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, eval_metric="mlogloss", random_state=RANDOM_STATE
        )
    else:
        print("[skip] xgboost not installed — run `pip install xgboost` "
              "to include it in the comparison.")

    results = []
    for name, model in models.items():
        try:
            results.append(evaluate_one(name, model, X_train, y_train, X_test, y_test))
        except Exception as exc:
            print(f"[error] {name} failed and was skipped: {exc}")

    if TABNET_METRICS_PATH.exists():
        tabnet_row = pd.read_csv(TABNET_METRICS_PATH).iloc[0]
        results.append({
            "model": "TabNet (MindTrace)",
            "accuracy": tabnet_row["accuracy"],
            "precision_macro": tabnet_row["precision_macro"],
            "recall_macro": tabnet_row["recall_macro"],
            "f1_macro": tabnet_row["f1_macro"],
            "roc_auc_macro_ovr": tabnet_row.get("roc_auc_macro_ovr", float("nan")),
        })
        print("[merge] TabNet row loaded from models/model_metrics.csv.")
    else:
        print(f"[warn] {TABNET_METRICS_PATH} not found — the comparison "
              "table will not include a TabNet row. Run evaluate_model.py "
              "first (and make sure it writes model_metrics.csv) if you "
              "want it included automatically.")

    result_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    result_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 70)
    print("MindTrace — Baseline Model Comparison (measured on real data)")
    print("=" * 70)
    for _, row in result_df.iterrows():
        roc_display = (f"{row['roc_auc_macro_ovr']:.3f}"
                        if pd.notna(row["roc_auc_macro_ovr"]) else "N/A")
        print(f"{row['model']:<22} acc={row['accuracy']*100:6.2f}%  "
              f"prec={row['precision_macro']*100:6.2f}%  "
              f"rec={row['recall_macro']*100:6.2f}%  "
              f"f1={row['f1_macro']*100:6.2f}%  roc_auc={roc_display}")
    print("=" * 70)
    print(f"\n[output] Comparison table written to {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[FATAL] Baseline comparison failed:\n", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)