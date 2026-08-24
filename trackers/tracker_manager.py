from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKERS = Path(__file__).resolve().parent

if str(TRACKERS) not in sys.path:
    sys.path.insert(0, str(TRACKERS))

if str(ROOT / "prediction") not in sys.path:
    sys.path.insert(0, str(ROOT / "prediction"))

import keyboard_tracker
import mouse_tracker
import browser_tracker
from live_feature_aggregator import run as aggregator_run
from live_predict import run as prediction_run


class TrackerManager:
    def __init__(self):
        self.stop_event = threading.Event()
        self.threads = {}

    def launch(self, name, target):
        """Start a tracker and restart it if it crashes."""
        def runner():
            while not self.stop_event.is_set():
                try:
                    print(f"✅ {name} started")
                    target(self.stop_event)
                except TypeError:
                    target()
                except Exception as e:
                    print(f"⚠ {name} crashed:", e)
                    time.sleep(2)

        thread = threading.Thread(
            target=runner,
            daemon=True,
            name=name
        )

        thread.start()
        self.threads[name] = thread

    def start_all(self):
        self.launch("Keyboard Tracker", keyboard_tracker.run)
        self.launch("Mouse Tracker", mouse_tracker.run)
        self.launch("Browser Tracker", browser_tracker.run)
        self.launch("Live Feature Aggregator", aggregator_run)
        self.launch("Live Prediction Engine", prediction_run)

        print("\n==============================")
        print(" MindTrace Live Monitoring ON ")
        print("==============================")
        print("Tracking keyboard globally...")
        print("Tracking mouse globally...")
        print("Tracking active applications...")
        print("Generating live features...")
        print("Running TabNet predictions every 3 seconds...")
        print("\nPress CTRL+C to stop.\n")

    def wait(self):
        try:
            while not self.stop_event.wait(1):
                pass
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        print("\nStopping MindTrace...")
        self.stop_event.set()

        for thread in self.threads.values():
            thread.join(timeout=2)

        print("All trackers stopped.")


if __name__ == "__main__":
    manager = TrackerManager()
    manager.start_all()
    manager.wait()