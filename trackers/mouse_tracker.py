from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from pynput import mouse

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv


# =========================================================
# MindTrace V2 - Real-Time Mouse Behaviour Tracker
# =========================================================

WINDOW_SECONDS = 3

MOUSE_COLUMNS = [
    "timestamp",
    "mouse_speed",
    "mouse_acceleration",
    "mouse_jitter",
    "cursor_distance",
    "scroll_velocity",
    "movement_entropy",
    "mouse_idle_ratio",
    "click_rate",
    "left_clicks",
    "right_clicks",
    "movement_bursts",
    "micro_movements",
    "session_duration_sec"
]


class MouseTracker:

    def __init__(self, interval=1):
        self.interval = interval

        self.events = deque()

        self.lock = threading.Lock()

        self.stop_event = threading.Event()

        self.start_time = time.time()

        self.last_position = None
        self.last_move_time = None
        self.last_speed = 0

        self.left_clicks = 0
        self.right_clicks = 0

        self.scroll_events = []

    # -----------------------------------------------------

    def trim_events(self, now):
        cutoff = now - WINDOW_SECONDS

        while self.events and self.events[0]["time"] < cutoff:
            self.events.popleft()

        self.scroll_events = [
            s for s in self.scroll_events if s["time"] >= cutoff
        ]

    # -----------------------------------------------------

    def on_move(self, x, y):

        now = time.time()

        with self.lock:

            if self.last_position is None:
                self.last_position = (x, y)
                self.last_move_time = now
                return

            dx = x - self.last_position[0]
            dy = y - self.last_position[1]

            distance = math.sqrt(dx ** 2 + dy ** 2)

            delta = max(now - self.last_move_time, 0.02)   # Ignore unrealistically tiny intervals

            speed = distance / delta

# Clamp acceleration to realistic human mouse movement
            raw_acceleration = (speed - self.last_speed) / delta
            acceleration = max(min(raw_acceleration, 4000), -4000)

            self.events.append({
                "time": now,
                "distance": distance,
                "speed": speed,
                "acceleration": acceleration,
                "dx": dx,
                "dy": dy
            })

            self.last_speed = speed
            self.last_position = (x, y)
            self.last_move_time = now

            self.trim_events(now)

    # -----------------------------------------------------

    def on_click(self, x, y, button, pressed):

        if not pressed:
            return

        with self.lock:
            if button == mouse.Button.left:
                self.left_clicks += 1
            else:
                self.right_clicks += 1

    # -----------------------------------------------------

    def on_scroll(self, x, y, dx, dy):

        now = time.time()

        with self.lock:

            self.scroll_events.append({
                "time": now,
                "velocity": abs(dy),
                "direction": np.sign(dy)
            })

            self.trim_events(now)

    # -----------------------------------------------------

    def calculate_entropy(self, speeds):

        if len(speeds) < 2:
            return 0

        hist, _ = np.histogram(speeds, bins=8)

        probabilities = hist / hist.sum()

        entropy = 0

        for p in probabilities:
            if p > 0:
                entropy -= p * math.log2(p)

        return entropy

    # -----------------------------------------------------

    def calculate_metrics(self):

        with self.lock:

            now = time.time()

            self.trim_events(now)

            moves = list(self.events)

            elapsed = max(
                WINDOW_SECONDS,
                now - self.start_time
            )

            if len(moves) == 0:

                return {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "mouse_speed": 0,
                    "mouse_acceleration": 0,
                    "mouse_jitter": 0,
                    "cursor_distance": 0,
                    "scroll_velocity": 0,
                    "movement_entropy": 0,
                    "mouse_idle_ratio": 1,
                    "click_rate": 0,
                    "left_clicks": self.left_clicks,
                    "right_clicks": self.right_clicks,
                    "movement_bursts": 0,
                    "micro_movements": 0,
                    "session_duration_sec": round(
                        now - self.start_time,
                        2
                    )
                }

            speeds = [m["speed"] for m in moves]

            accelerations = [m["acceleration"] for m in moves]

            distances = [m["distance"] for m in moves]

            mouse_speed = min(np.mean(speeds), 2000)

            mouse_acceleration = np.clip(np.mean(accelerations), -4000, 4000)

            cursor_distance = np.sum(distances)

            mouse_jitter = np.std(distances)

            movement_entropy = self.calculate_entropy(speeds)

            micro_movements = sum(
                1 for d in distances if d < 5
            )

            movement_bursts = sum(
                1 for s in speeds if s > 1200
            )

            idle_time = 0

            timestamps = [m["time"] for m in moves]

            for i in range(1, len(timestamps)):
                pause = timestamps[i] - timestamps[i - 1]

                if pause > 0.4:
                    idle_time += pause

            mouse_idle_ratio = min(
                idle_time / WINDOW_SECONDS,
                1
            )

            scroll_velocity = (
                np.mean(
                    [s["velocity"] for s in self.scroll_events]
                )
                if self.scroll_events
                else 0
            )

            click_rate = (
                (self.left_clicks + self.right_clicks)
                / WINDOW_SECONDS
            )

            return {

                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),

                "mouse_speed": round(mouse_speed, 2),

                "mouse_acceleration": round(
                    mouse_acceleration,
                    2
                ),

                "mouse_jitter": round(mouse_jitter, 2),

                "cursor_distance": round(cursor_distance, 2),

                "scroll_velocity": round(scroll_velocity, 2),

                "movement_entropy": round(
                    movement_entropy,
                    3
                ),

                "mouse_idle_ratio": round(
                    mouse_idle_ratio,
                    3
                ),

                "click_rate": round(click_rate, 2),

                "left_clicks": self.left_clicks,

                "right_clicks": self.right_clicks,

                "movement_bursts": movement_bursts,

                "micro_movements": micro_movements,

                "session_duration_sec": round(
                    now - self.start_time,
                    2
                )
            }

    # -----------------------------------------------------

    def stream(self):

        while not self.stop_event.wait(self.interval):

            append_rolling_csv(
                "mouse_metrics.csv",
                self.calculate_metrics(),
                MOUSE_COLUMNS
            )


# =========================================================

def run(stop_event=None):

    tracker = MouseTracker()

    if stop_event is not None:
        tracker.stop_event = stop_event

    threading.Thread(
        target=tracker.stream,
        daemon=True
    ).start()

    listener = mouse.Listener(
        on_move=tracker.on_move,
        on_click=tracker.on_click,
        on_scroll=tracker.on_scroll
    )

    listener.start()

    print("Mouse Tracker Running...")

    try:
        while not tracker.stop_event.wait(1):
            pass

    finally:
        listener.stop()
        listener.join(timeout=2)


if __name__ == "__main__":
    run()