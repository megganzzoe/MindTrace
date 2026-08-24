from __future__ import annotations

from collections import deque
import math
import threading
import time

from pynput import keyboard

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv


WINDOW_SECONDS = 5

KEYBOARD_COLUMNS = [
    "timestamp",
    "typing_speed",
    "instant_wpm",
    "keys_per_second",
    "key_press_count",
    "backspace_count",
    "delete_count",
    "enter_count",
    "average_pause",
    "max_pause",
    "average_key_hold",
    "typing_burst",
    "burst_intensity",
    "typing_acceleration",
    "pause_frequency",
    "keyboard_idle_ratio",
    "typing_consistency",
    "typing_fatigue",
    "total_keys",
    "idle_ratio",
    "session_duration_sec",
]


class KeyboardTracker:
    def __init__(self, interval=1):
        self.interval = interval
        self.start_time = time.time()

        self.events = deque()
        self.press_times = {}
        self.last_press_time = None

        self.previous_keys_per_second = 0.0

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def on_press(self, key):
        now = time.time()

        with self.lock:
            pause = (
                now - self.last_press_time
                if self.last_press_time is not None
                else 0
            )

            self.last_press_time = now
            self.press_times[key] = now
            self.events.append((now, "press", pause, key))

            self._trim(now)

    def on_release(self, key):
        now = time.time()

        with self.lock:
            pressed_at = self.press_times.pop(key, None)

            if pressed_at is not None:
                hold = now - pressed_at
                self.events.append((now, "release", hold, key))

            self._trim(now)

        if key == keyboard.Key.esc:
            self.stop_event.set()
            return False

    def _trim(self, now):
        cutoff = now - WINDOW_SECONDS

        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def calculate_metrics(self):
        now = time.time()

        with self.lock:
            self._trim(now)
            events = list(self.events)

        press_events = [e for e in events if e[1] == "press"]
        release_events = [e for e in events if e[1] == "release"]

        pauses = [e[2] for e in press_events if e[2] > 0]
        holds = [e[2] for e in release_events]

        count = len(press_events)

        elapsed = max(
            now - (press_events[0][0] if press_events else now),
            1,
        )

        backspaces = sum(e[3] == keyboard.Key.backspace for e in press_events)
        deletes = sum(e[3] == keyboard.Key.delete for e in press_events)
        enters = sum(e[3] == keyboard.Key.enter for e in press_events)

        keys_per_second = count / elapsed
        typing_speed = keys_per_second * 12
        instant_wpm = keys_per_second * 60 / 5

        average_pause = sum(pauses) / len(pauses) if pauses else 0
        max_pause = max(pauses) if pauses else 0

        average_hold = sum(holds) / len(holds) if holds else 0

        typing_burst = count / max(elapsed / 2, 1)
        burst_intensity = min(100, typing_burst * 8)

        typing_acceleration = (
            keys_per_second - self.previous_keys_per_second
        )
        self.previous_keys_per_second = keys_per_second

        pause_frequency = sum(p > 0.8 for p in pauses)

        idle_ratio = (
            sum(p > 1.5 for p in pauses) / len(pauses)
            if pauses
            else 0
        )

        variance = (
            sum((p - average_pause) ** 2 for p in pauses) / len(pauses)
            if pauses
            else 0
        )

        typing_consistency = 1 / (1 + math.sqrt(variance))

        fatigue = min(
            100,
            idle_ratio * 55
            + average_pause * 18
            + backspaces * 0.4
            + max_pause * 2,
        )

        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "typing_speed": round(typing_speed, 2),
            "instant_wpm": round(instant_wpm, 2),
            "keys_per_second": round(keys_per_second, 2),
            "key_press_count": count,
            "backspace_count": backspaces,
            "delete_count": deletes,
            "enter_count": enters,
            "average_pause": round(average_pause, 3),
            "max_pause": round(max_pause, 3),
            "average_key_hold": round(average_hold, 3),
            "typing_burst": round(typing_burst, 2),
            "burst_intensity": round(burst_intensity, 2),
            "typing_acceleration": round(typing_acceleration, 2),
            "pause_frequency": pause_frequency,
            "keyboard_idle_ratio": round(idle_ratio, 3),
            "typing_consistency": round(typing_consistency, 3),
            "typing_fatigue": round(fatigue, 2),
            "total_keys": count,
            "idle_ratio": round(idle_ratio, 3),
            "session_duration_sec": round(now - self.start_time, 2),
        }

    def stream(self):
        while not self.stop_event.wait(self.interval):
            metrics = self.calculate_metrics()
            append_rolling_csv(
                "keyboard_metrics.csv",
                metrics,
                KEYBOARD_COLUMNS,
            )


def run(stop_event=None):
    tracker = KeyboardTracker(interval=1)

    if stop_event is not None:
        tracker.stop_event = stop_event

    worker = threading.Thread(target=tracker.stream, daemon=True)
    worker.start()

    print("Keyboard Tracker Running... Press ESC to stop.")

    listener = keyboard.Listener(
        on_press=tracker.on_press,
        on_release=tracker.on_release,
    )

    listener.start()

    try:
        while not tracker.stop_event.wait(1):
            pass
    finally:
        listener.stop()
        listener.join(timeout=2)


if __name__ == "__main__":
    run()