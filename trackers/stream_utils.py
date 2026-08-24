from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pandas as pd

# -----------------------------
# MindTrace CSV Utility
# -----------------------------

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

MAX_ROWS = 300

# Separate lock for each CSV
FILE_LOCKS = {}


def get_lock(filename):
    if filename not in FILE_LOCKS:
        FILE_LOCKS[filename] = threading.Lock()
    return FILE_LOCKS[filename]


def latest_csv(filename):
    """
    Safely returns the latest row from a CSV as a dictionary.
    Returns {} if the file doesn't exist or is empty.
    """

    path = DATA_DIR / filename

    if not path.exists():
        return {}

    lock = get_lock(filename)

    with lock:
        try:
            df = pd.read_csv(path)

            if df.empty:
                return {}

            return df.iloc[-1].fillna(0).to_dict()

        except Exception:
            return {}


def append_rolling_csv(filename, row, columns):
    """
    Thread-safe CSV writer.
    Keeps latest MAX_ROWS rows and retries if Windows locks the file.
    """

    path = DATA_DIR / filename
    temp_path = DATA_DIR / (path.stem + "_tmp.csv")

    lock = get_lock(filename)

    with lock:

        for _ in range(5):
            try:
                if path.exists():
                    df = pd.read_csv(path)
                else:
                    df = pd.DataFrame(columns=columns)

                new_row = pd.DataFrame([row])

                df = pd.concat([df, new_row], ignore_index=True)

                if "timestamp" in df.columns:
                    df = (
                        df.sort_values("timestamp")
                        .drop_duplicates("timestamp", keep="last")
                    )

                df = df.tail(MAX_ROWS)

                df.to_csv(temp_path, index=False)

                os.replace(temp_path, path)

                return

            except PermissionError:
                time.sleep(0.1)

            except pd.errors.EmptyDataError:
                pd.DataFrame(columns=columns).to_csv(path, index=False)

            except Exception as e:
                print(f"CSV Error ({filename}): {e}")
                return