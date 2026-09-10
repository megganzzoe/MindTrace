"""Evaluate live predictions against independently recorded stress labels.

Usage:
    python evaluate_realtime.py label Moderate
    python evaluate_realtime.py label High --timestamp 2026-08-28T21:00:07
    python evaluate_realtime.py report

The label must come from an independent source, such as the user's
self-reported stress level at the time of the prediction. Model confidence
is not used as ground truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PREDICTIONS_PATH = DATA_DIR / "live_stress.csv"
GROUND_TRUTH_PATH = DATA_DIR / "live_ground_truth.csv"
CLASS_NAMES = ["High", "Low", "Moderate"]


def read_predictions() -> pd.DataFrame:
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"No live predictions found at {PREDICTIONS_PATH}. "
            "Start the live prediction engine first."
        )
    predictions = pd.read_csv(PREDICTIONS_PATH)
    required = {"timestamp", "stress_level"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"live_stress.csv is missing columns: {sorted(missing)}")
    return predictions.dropna(subset=["timestamp", "stress_level"])


def read_ground_truth() -> pd.DataFrame:
    if not GROUND_TRUTH_PATH.exists():
        return pd.DataFrame(columns=["timestamp", "ground_truth_stress_level"])
    return pd.read_csv(GROUND_TRUTH_PATH).drop_duplicates("timestamp", keep="last")


def label_prediction(label: str, timestamp: str | None) -> None:
    if label not in CLASS_NAMES:
        raise ValueError(f"Label must be one of: {', '.join(CLASS_NAMES)}")

    predictions = read_predictions()
    selected_timestamp = timestamp or str(predictions.iloc[-1]["timestamp"])
    matches = predictions[predictions["timestamp"].astype(str) == selected_timestamp]
    if matches.empty:
        raise ValueError(f"No live prediction found for timestamp {selected_timestamp}")

    truth = read_ground_truth()
    truth = truth[truth["timestamp"].astype(str) != selected_timestamp]
    truth = pd.concat(
        [
            truth,
            pd.DataFrame(
                [{
                    "timestamp": selected_timestamp,
                    "ground_truth_stress_level": label,
                }]
            ),
        ],
        ignore_index=True,
    )
    truth.to_csv(GROUND_TRUTH_PATH, index=False)
    prediction = str(matches.iloc[-1]["stress_level"])
    print(f"Recorded {selected_timestamp}: predicted={prediction}, "
          f"ground_truth={label}")


def report() -> None:
    predictions = read_predictions()
    truth = read_ground_truth()
    evaluated = predictions.merge(truth, on="timestamp", how="inner")
    if evaluated.empty:
        print("No labeled live predictions yet.")
        print("Run: python evaluate_realtime.py label Low|Moderate|High")
        return

    actual = evaluated["ground_truth_stress_level"]
    predicted = evaluated["stress_level"]
    accuracy = accuracy_score(actual, predicted)
    print(f"Labeled live predictions: {len(evaluated)}")
    print(f"Real-time accuracy: {accuracy * 100:.2f}%")
    print("\nConfusion matrix (rows=actual, columns=predicted)")
    print(pd.DataFrame(
        confusion_matrix(actual, predicted, labels=CLASS_NAMES),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ))
    print("\nClassification report")
    print(classification_report(
        actual,
        predicted,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        zero_division=0,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    label_parser = subparsers.add_parser("label", help="Label a live prediction")
    label_parser.add_argument("stress_level", choices=CLASS_NAMES)
    label_parser.add_argument("--timestamp", help="Prediction timestamp to label")
    subparsers.add_parser("report", help="Calculate accuracy from recorded labels")

    args = parser.parse_args()
    if args.command == "label":
        label_prediction(args.stress_level, args.timestamp)
    else:
        report()


if __name__ == "__main__":
    main()