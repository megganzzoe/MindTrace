from __future__ import annotations

import math
import threading
import time
from collections import deque

from pynput import mouse

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv


WINDOW_SECONDS = 3

MOUSE_COLUMNS = [
    "timestamp",
    "mouse_speed",
    "cursor_distance",
    "scroll_velocity",
    "scroll_direction_changes",
    "left_clicks",
    "right_clicks",
    "middle_clicks",
    "click_rate",
    "movement_acceleration",
    "micro_movements",
    "mouse_jitter",
    "movement_bursts",
    "mouse_idle_ratio",
    "active_time",
    "idle_time",
    "session_duration_sec",
]


class MouseTracker:

    def __init__(self, interval=1):
        self.interval = interval

        self.stop_event = threading.Event()

        self.events = deque()

        self.lock = threading.Lock()

        self.last_position = None
        self.last_move_time = time.time()

        self.last_scroll_direction = 0
        self.direction_changes = 0

        self.left = 0
        self.right = 0
        self.middle = 0

        self.start_time = time.time()

        self.previous_speed = 0

    def trim(self):
        cutoff = time.time() - WINDOW_SECONDS
        while self.events and self.events[0]["time"] < cutoff:
            self.events.popleft()

    def on_move(self, x, y):
        now = time.time()

        with self.lock:

            if self.last_position is not None:
                px, py = self.last_position
                distance = math.hypot(x - px, y - py)
                dt = max(now - self.last_move_time, 0.001)

                self.events.append({
                    "time": now,
                    "type": "move",
                    "distance": distance,
                    "speed": distance / dt
                })

            self.last_position = (x, y)
            self.last_move_time = now
            self.trim()

    def on_click(self, x, y, button, pressed):

        if not pressed:
            return

        now = time.time()

        with self.lock:

            self.events.append({
                "time": now,
                "type": "click"
            })

            if button == mouse.Button.left:
                self.left += 1

            elif button == mouse.Button.right:
                self.right += 1

            elif button == mouse.Button.middle:
                self.middle += 1

            self.trim()

    def on_scroll(self, x, y, dx, dy):

        now = time.time()

        direction = 1 if dy > 0 else -1

        with self.lock:

            if (
                self.last_scroll_direction != 0
                and direction != self.last_scroll_direction
            ):
                self.direction_changes += 1

            self.last_scroll_direction = direction

            self.events.append({
                "time": now,
                "type": "scroll",
                "velocity": abs(dy)
            })

            self.trim()

    def calculate_metrics(self):

        with self.lock:

            now = time.time()

            self.trim()

            moves = [e for e in self.events if e["type"] == "move"]
            scrolls = [e for e in self.events if e["type"] == "scroll"]
            clicks = [e for e in self.events if e["type"] == "click"]

            elapsed = WINDOW_SECONDS

            distance = sum(e["distance"] for e in moves)

            speed = distance / elapsed

            acceleration = speed - self.previous_speed
            self.previous_speed = speed

            micro = sum(e["distance"] < 5 for e in moves)

            jitter = (
                sum(abs(e["speed"] - speed) for e in moves)
                / max(len(moves), 1)
            )

            bursts = sum(e["speed"] > speed * 1.5 for e in moves)

            idle = 1 if len(moves) == 0 else 0

            scroll_velocity = sum(e["velocity"] for e in scrolls)

            return {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),

                "mouse_speed": round(speed, 2),
                "cursor_distance": round(distance, 2),

                "scroll_velocity": round(scroll_velocity, 2),
                "scroll_direction_changes": self.direction_changes,

                "left_clicks": self.left,
                "right_clicks": self.right,
                "middle_clicks": self.middle,

                "click_rate": round(len(clicks) / elapsed, 2),

                "movement_acceleration": round(acceleration, 2),

                "micro_movements": micro,

                "mouse_jitter": round(jitter, 2),

                "movement_bursts": bursts,

                "mouse_idle_ratio": idle,

                "active_time": round(elapsed * (1 - idle), 2),

                "idle_time": round(elapsed * idle, 2),

                "session_duration_sec": round(now - self.start_time, 2),
            }

    def stream(self):

        while not self.stop_event.wait(self.interval):

            append_rolling_csv(
                "mouse_metrics.csv",
                self.calculate_metrics(),
                MOUSE_COLUMNS
            )


def run(stop_event=None):

    tracker = MouseTracker()

    if stop_event:
        tracker.stop_event = stop_event

    worker = threading.Thread(target=tracker.stream, daemon=True)
    worker.start()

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