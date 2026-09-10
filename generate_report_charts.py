"""
generate_report_charts.py
==========================
MindTrace — Paper Figure Generator

Purpose
-------
Reads the REAL output files produced by evaluate_model.py and (if you
ran it) train_baseline_models.py, and renders them into the actual
matplotlib figures the paper needs. Nothing in this script invents a
number — every chart is drawn directly from a CSV your project already
wrote to disk. If a required CSV is missing, that chart is skipped with
a clear message instead of being filled in with placeholder data.

Inputs read (only the ones that exist are used):
    models/confusion_matrix.csv
    models/classification_report.csv
    models/feature_importance.csv
    models/baseline_comparison.csv   (from train_baseline_models.py)

Outputs written to paper_figures/:
    fig_confusion_matrix.png
    fig_precision_recall_by_class.png
    fig_feature_importance.png
    fig_model_comparison.png

Run with:
    python generate_report_charts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "paper_figures"

CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.csv"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.csv"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
BASELINE_COMPARISON_PATH = MODELS_DIR / "baseline_comparison.csv"

plt.rcParams["font.family"] = "DejaVu Sans"


def find_column(df: pd.DataFrame, candidates: list[str], kind: str = "numeric") -> str | None:
    """
    Finds the best-matching column in df for a given concept, tolerating
    real-world naming differences between projects (e.g. "importance" vs
    "Importance" vs "attention_weight"). Matching order:
      1. Exact (case-insensitive) match against `candidates`.
      2. A column whose name *contains* one of the candidate substrings.
      3. If kind="numeric" and nothing matched, the first numeric column.
      4. If kind="text" and nothing matched, the first non-numeric column.
    Returns None if nothing suitable is found.
    """
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        for cand in candidates:
            if cand.lower() in col.lower():
                return col
    if kind == "numeric":
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        return numeric_cols[0] if numeric_cols else None
    else:
        text_cols = df.select_dtypes(exclude="number").columns.tolist()
        return text_cols[0] if text_cols else None


def plot_confusion_matrix():
    if not CONFUSION_MATRIX_PATH.exists():
        print(f"[skip] {CONFUSION_MATRIX_PATH} not found — run "
              "evaluate_model.py first. Skipping confusion matrix figure.")
        return

    cm_df = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)
    # Keep only numeric columns in case the file has stray text columns.
    cm_df = cm_df.select_dtypes(include="number")
    if cm_df.empty:
        print(f"[skip] No numeric columns found in "
              f"{CONFUSION_MATRIX_PATH.name}; skipping confusion matrix figure.")
        return
    if cm_df.shape[0] != cm_df.shape[1]:
        print(f"[skip] Confusion matrix is not square in "
              f"{CONFUSION_MATRIX_PATH.name}; skipping figure.")
        return
    cm = cm_df.values
    n = cm.shape[0]
    labels = [str(c).replace("Actual_", "").replace("actual_", "")
              for c in cm_df.index]
    column_labels = [str(c).replace("Predicted_", "")
                     .replace("predicted_", "") for c in cm_df.columns]
    if labels != column_labels:
        print(f"[warn] Row and column labels differ in "
              f"{CONFUSION_MATRIX_PATH.name}; using row labels for both axes.")

    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=8.5)
    ax.set_ylabel("Actual", fontsize=8.5)
    vmax = cm.max()
    for i in range(n):
        for j in range(n):
            color = "white" if cm[i, j] > vmax / 2 else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                     fontsize=8.5, color=color)
    ax.set_title("Confusion Matrix — MindTrace TabNet", fontsize=8.5)
    plt.tight_layout()
    out_path = OUT_DIR / "fig_confusion_matrix.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote {out_path} from real data in {CONFUSION_MATRIX_PATH.name}")


def plot_precision_recall_by_class():
    if not CLASSIFICATION_REPORT_PATH.exists():
        print(f"[skip] {CLASSIFICATION_REPORT_PATH} not found — run "
              "evaluate_model.py first. Skipping precision/recall figure.")
        return

    report_df = pd.read_csv(CLASSIFICATION_REPORT_PATH, index_col=0)
    aggregate_rows = {"accuracy", "macro avg", "weighted avg", "micro avg"}
    class_rows = report_df.loc[
        ~report_df.index.astype(str).str.lower().isin(aggregate_rows)
    ]
    if class_rows.empty:
        print("[skip] classification_report.csv did not contain class rows "
              "for a precision/recall figure.")
        return
    class_rows = class_rows.dropna(how="all")

    precision_col = find_column(class_rows, ["precision"], kind="numeric")
    recall_col = find_column(class_rows, ["recall"], kind="numeric")
    if precision_col is None or recall_col is None:
        print(f"[skip] Could not find precision/recall columns in "
              f"{CLASSIFICATION_REPORT_PATH.name} (columns found: "
              f"{list(class_rows.columns)}). Skipping this figure.")
        return

    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    x = np.arange(len(class_rows))
    w = 0.32
    ax.bar(x - w/2, class_rows[precision_col], w, label="Precision",
           color="#4472C4", edgecolor="#2b3a55")
    ax.bar(x + w/2, class_rows[recall_col], w, label="Recall",
           color="#ED7D31", edgecolor="#2b3a55")
    ax.set_xticks(x); ax.set_xticklabels(class_rows.index, fontsize=8.5)
    ax.set_ylabel("Score", fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision and Recall by Stress Class", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.tick_params(labelsize=8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    out_path = OUT_DIR / "fig_precision_recall_by_class.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote {out_path} from real data in {CLASSIFICATION_REPORT_PATH.name}")


def plot_feature_importance(top_n: int = 10):
    if not FEATURE_IMPORTANCE_PATH.exists():
        print(f"[skip] {FEATURE_IMPORTANCE_PATH} not found — run "
              "evaluate_model.py first. Skipping feature importance figure.")
        return

    fi_df = pd.read_csv(FEATURE_IMPORTANCE_PATH)

    name_col = find_column(fi_df, ["feature", "feature_name", "name"], kind="text")
    value_col = find_column(
        fi_df, ["importance", "attention", "weight", "score", "value"],
        kind="numeric",
    )
    if name_col is None or value_col is None:
        print(f"[skip] Could not identify feature-name/importance columns "
              f"in {FEATURE_IMPORTANCE_PATH.name} (columns found: "
              f"{list(fi_df.columns)}). Skipping feature importance figure.")
        return
    print(f"[info] Using '{name_col}' as feature name and '{value_col}' "
          f"as importance value.")

    fi_df = fi_df.sort_values(value_col, ascending=False).head(top_n)
    fi_df = fi_df.iloc[::-1]   # reverse so the top feature plots at the top

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.barh(fi_df[name_col], fi_df[value_col], color="#4472C4",
            edgecolor="#2b3a55")
    ax.set_xlabel("Feature importance", fontsize=8.5)
    ax.set_title(f"Top {top_n} Behavioral Predictors (TabNet)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    out_path = OUT_DIR / "fig_feature_importance.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote {out_path} from real data in {FEATURE_IMPORTANCE_PATH.name}")


def plot_model_comparison():
    if not BASELINE_COMPARISON_PATH.exists():
        print(f"[skip] {BASELINE_COMPARISON_PATH} not found — run "
              "train_baseline_models.py first. Skipping model comparison "
              "figure.")
        return

    comp_df = pd.read_csv(BASELINE_COMPARISON_PATH)
    tabnet_mask = comp_df.iloc[:, 0].astype(str).str.contains("tabnet", case=False)
    if tabnet_mask.any() and CLASSIFICATION_REPORT_PATH.exists() and CONFUSION_MATRIX_PATH.exists():
        evaluation_report = pd.read_csv(CLASSIFICATION_REPORT_PATH, index_col=0)
        evaluation_cm = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)
        evaluation_cm = evaluation_cm.select_dtypes(include="number")
        macro_rows = evaluation_report.loc[
            evaluation_report.index.astype(str).str.lower() == "macro avg"
        ]
        if not macro_rows.empty and not evaluation_cm.empty and evaluation_cm.shape[0] == evaluation_cm.shape[1]:
            macro_row = macro_rows.iloc[0]
            current_accuracy = np.trace(evaluation_cm.values) / evaluation_cm.values.sum()
            current_metrics = {
                "accuracy": current_accuracy,
                "precision_macro": macro_row.get("precision"),
                "recall_macro": macro_row.get("recall"),
                "f1_macro": macro_row.get("f1-score"),
            }
            for metric, value in current_metrics.items():
                if metric in comp_df.columns and pd.notna(value):
                    comp_df.loc[tabnet_mask, metric] = float(value)
            print("[info] Refreshed the TabNet comparison row from the current "
                  "classification report and confusion matrix.")
    name_col = find_column(comp_df, ["model", "model_name", "classifier"], kind="text")
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_columns = {
        metric: find_column(comp_df, [metric], kind="numeric")
        for metric in metric_names
    }
    metric_columns = {metric: column for metric, column in metric_columns.items()
                      if column is not None}
    if name_col is None or not metric_columns:
        print(f"[skip] Could not find model-name/accuracy columns in "
              f"{BASELINE_COMPARISON_PATH.name} (columns found: "
              f"{list(comp_df.columns)}). Skipping this figure.")
        return

    accuracy_column = metric_columns.get("accuracy")
    comp_df = comp_df.sort_values(accuracy_column, ascending=True) if accuracy_column else comp_df
    metric_labels = {
        "accuracy": "Accuracy",
        "precision_macro": "Precision (macro)",
        "recall_macro": "Recall (macro)",
        "f1_macro": "F1 (macro)",
    }

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(comp_df))
    bar_height = 0.8 / len(metric_columns)
    for metric_index, (metric, column) in enumerate(metric_columns.items()):
        values = comp_df[column].astype(float)
        if values.max() <= 1.0:
            values = values * 100
        offset = (metric_index - (len(metric_columns) - 1) / 2) * bar_height
        ax.barh(y + offset, values, bar_height, label=metric_labels[metric])
    ax.set_yticks(y); ax.set_yticklabels(comp_df[name_col], fontsize=8)
    ax.set_xlabel("Score (%)", fontsize=8.5)
    ax.set_title("Model Comparison — Measured Test Scores", fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.legend(fontsize=7, loc="lower right")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    out_path = OUT_DIR / "fig_model_comparison.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote {out_path} from real data in {BASELINE_COMPARISON_PATH.name}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[info] Figures will be written to {OUT_DIR}\n")
    plot_confusion_matrix()
    plot_precision_recall_by_class()
    plot_feature_importance()
    plot_model_comparison()
    print("\n[done] Figure generation complete. Only figures backed by an "
          "existing CSV were generated; re-run the corresponding script "
          "(evaluate_model.py or train_baseline_models.py) for any that "
          "were skipped.")


if __name__ == "__main__":
    main()
