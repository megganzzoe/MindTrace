"""Generate PNG charts from the live MindTrace prediction stream."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "paper_figures" / "live"
CLASS_NAMES = ["High", "Moderate", "Low"]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titleweight"] = "bold"


def save_line(frame, columns, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for column, color in columns:
        if column in frame:
            ax.plot(frame["timestamp"], frame[column], label=column.replace("_", " ").title(), color=color, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def save_unavailable(message, filename):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=15)
    ax.set_title("Live accuracy evaluation")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    live = pd.read_csv(DATA_DIR / "live_stress.csv")
    live["timestamp"] = pd.to_datetime(live["timestamp"], errors="coerce")
    live = live.dropna(subset=["timestamp"]).copy()
    live = live.tail(300)

    for column in [
        "stress_probability", "burnout_risk", "burnout_risk_index", "focus_score",
        "prediction_confidence", "typing_fatigue", "mouse_speed",
        "keyboard_idle_ratio", "mouse_idle_ratio", "pause_frequency",
    ]:
        if column in live:
            live[column] = pd.to_numeric(live[column], errors="coerce")

    save_line(
        live,
        [("stress_probability", "#D94F70"), ("burnout_risk", "#E8A23A"), ("focus_score", "#3A8DDE")],
        "Live Stress, Burnout, and Focus",
        "Score",
        "live_stress_burnout_focus.png",
    )
    save_line(
        live,
        [("prediction_confidence", "#16A085")],
        "Live Prediction Confidence",
        "Confidence (%)",
        "live_prediction_confidence.png",
    )
    save_line(
        live,
        [("typing_fatigue", "#9B59B6"), ("pause_frequency", "#E67E22"), ("keyboard_idle_ratio", "#3498DB"), ("mouse_idle_ratio", "#2C3E50")],
        "Live Behavioural Signals",
        "Signal value",
        "live_behavioural_signals.png",
    )

    class_counts = live["stress_level"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    class_counts.plot.bar(ax=ax, color=["#D94F70", "#E8A23A", "#16A085"])
    ax.set_title("Live Predicted Stress Class Distribution")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Prediction count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "live_stress_class_distribution.png", dpi=180)
    plt.close(fig)

    predictions = live[["timestamp", "stress_level"]].copy()
    truth_path = DATA_DIR / "live_ground_truth.csv"
    truth = pd.read_csv(truth_path) if truth_path.exists() else pd.DataFrame()
    if not truth.empty:
        truth["timestamp"] = pd.to_datetime(truth["timestamp"], errors="coerce")
    evaluated = predictions.merge(truth, on="timestamp", how="inner") if not truth.empty else pd.DataFrame()
    if evaluated.empty:
        save_unavailable(
            "Accuracy and confusion matrix unavailable.\n\n"
            "No live predictions currently have matching independent ground-truth labels.\n"
            "Label current predictions with evaluate_realtime.py, then rerun this script.",
            "live_accuracy_unavailable.png",
        )
        print("Accuracy graphs skipped: no timestamp-matched ground truth labels.")
    else:
        evaluated = evaluated.rename(columns={"stress_level": "Predicted", "ground_truth_stress_level": "Actual"})
        accuracy = accuracy_score(evaluated["Actual"], evaluated["Predicted"]) * 100
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(["Live accuracy"], [accuracy], color="#16A085")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Live Prediction Accuracy ({len(evaluated)} labeled samples)")
        ax.text(0, accuracy + 3, f"{accuracy:.1f}%", ha="center", fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "live_accuracy.png", dpi=180)
        plt.close(fig)

        matrix = confusion_matrix(evaluated["Actual"], evaluated["Predicted"], labels=CLASS_NAMES)
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(ax=ax, cmap="GnBu", colorbar=False)
        ax.set_title("Live Prediction Confusion Matrix")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "live_confusion_matrix.png", dpi=180)
        plt.close(fig)
        print(f"Accuracy: {accuracy:.2f}% from {len(evaluated)} labeled samples.")

    print(f"Wrote live charts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()