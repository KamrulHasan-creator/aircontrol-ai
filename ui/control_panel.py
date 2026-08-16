"""
ui/control_panel.py
====================
A lightweight Tkinter control panel that runs in its own thread. It shows
live status (camera/hand/gesture/action/FPS/control state) and exposes
sliders for the main tunable settings, plus Start / Pause / Stop buttons.

Communication with the main OpenCV loop happens through a small thread-safe
`SharedState` object rather than direct references, so either side can be
read/written from any thread.
"""

from __future__ import annotations

import logging
import threading
import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

logger = logging.getLogger(__name__)

GESTURE_LEGEND = [
    ("Move Mouse", "Index finger only"),
    ("Left Click", "Thumb + Index pinch (tap)"),
    ("Drag", "Thumb + Index pinch (hold)"),
    ("Right Click", "Thumb + Middle pinch"),
    ("Double Click", "Index + Middle held still"),
    ("Scroll", "Index + Middle, move up/down"),
    ("Pause / Resume", "Open palm or Fist"),
    ("Volume Up", "Thumb up"),
    ("Volume Down", "Thumb down"),
    ("Alt+Tab", "Three fingers (index/middle/ring)"),
    ("Win+D", "Four fingers (no thumb)"),
]


class SharedState:
    """Thread-safe bag of values shared between the UI thread and the main
    processing loop."""

    def __init__(self):
        self._lock = threading.Lock()
        self.running = True
        self.paused = False
        self.stop_requested = False

        # live status (written by main loop, read by UI)
        self.camera_on = False
        self.hand_detected = False
        self.gesture = "NONE"
        self.action = "None"
        self.fps = 0.0
        self.control_state = "ACTIVE"

        # tunable settings (written by UI, read by main loop)
        self.mouse_sensitivity = 1.0
        self.scroll_sensitivity = 4.0
        self.pinch_threshold = 0.06
        self.gesture_confidence = 0.6
        self.smoothing_factor = 0.35
        self.action_cooldown = 0.35
        self.camera_index = 0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "paused": self.paused,
                "stop_requested": self.stop_requested,
                "camera_on": self.camera_on,
                "hand_detected": self.hand_detected,
                "gesture": self.gesture,
                "action": self.action,
                "fps": self.fps,
                "control_state": self.control_state,
                "mouse_sensitivity": self.mouse_sensitivity,
                "scroll_sensitivity": self.scroll_sensitivity,
                "pinch_threshold": self.pinch_threshold,
                "gesture_confidence": self.gesture_confidence,
                "smoothing_factor": self.smoothing_factor,
                "action_cooldown": self.action_cooldown,
                "camera_index": self.camera_index,
            }

    def update_status(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def set_paused(self, value: bool) -> None:
        with self._lock:
            self.paused = value

    def toggle_paused(self) -> None:
        with self._lock:
            self.paused = not self.paused

    def request_stop(self) -> None:
        with self._lock:
            self.stop_requested = True
            self.running = False


class ControlPanel:
    """Tkinter UI. Run `start()` to launch it on its own daemon thread."""

    def __init__(self, shared_state: SharedState):
        self.state = shared_state
        self._thread: Optional[threading.Thread] = None
        self._root: Optional[tk.Tk] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------
    def _run(self) -> None:
        self._root = tk.Tk()
        self._root.title("AirControl AI")
        self._root.geometry("360x640")
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        pad = {"padx": 10, "pady": 4}

        title = tk.Label(self._root, text="AirControl AI", font=("Segoe UI", 16, "bold"))
        title.pack(pady=(10, 0))
        subtitle = tk.Label(self._root, text="Hand-gesture laptop control", font=("Segoe UI", 9))
        subtitle.pack(pady=(0, 10))

        # ---- Status panel ----
        status_frame = ttk.LabelFrame(self._root, text="Status")
        status_frame.pack(fill="x", **pad)

        self._status_labels = {}
        for key, text in [
            ("camera_on", "Camera"),
            ("hand_detected", "Hand detected"),
            ("gesture", "Gesture"),
            ("action", "Action"),
            ("fps", "FPS"),
            ("control_state", "Control"),
        ]:
            row = tk.Frame(status_frame)
            row.pack(fill="x", padx=6, pady=2)
            tk.Label(row, text=f"{text}:", width=14, anchor="w").pack(side="left")
            val = tk.Label(row, text="-", anchor="w", fg="#2a7")
            val.pack(side="left")
            self._status_labels[key] = val

        # ---- Buttons ----
        btn_frame = tk.Frame(self._root)
        btn_frame.pack(fill="x", **pad)
        tk.Button(btn_frame, text="START", bg="#2ecc71", command=self._on_start).pack(
            side="left", expand=True, fill="x", padx=2
        )
        tk.Button(btn_frame, text="PAUSE", bg="#f1c40f", command=self._on_pause).pack(
            side="left", expand=True, fill="x", padx=2
        )
        tk.Button(btn_frame, text="STOP", bg="#e74c3c", fg="white", command=self._on_stop).pack(
            side="left", expand=True, fill="x", padx=2
        )

        # ---- Settings ----
        settings_frame = ttk.LabelFrame(self._root, text="Settings")
        settings_frame.pack(fill="x", **pad)

        self._sliders = {}
        self._add_slider(settings_frame, "mouse_sensitivity", "Mouse sensitivity", 0.2, 3.0)
        self._add_slider(settings_frame, "scroll_sensitivity", "Scroll sensitivity", 1.0, 10.0)
        self._add_slider(settings_frame, "pinch_threshold", "Pinch threshold", 0.02, 0.12)
        self._add_slider(settings_frame, "gesture_confidence", "Gesture confidence", 0.3, 0.9)
        self._add_slider(settings_frame, "smoothing_factor", "Smoothing", 0.0, 0.9)
        self._add_slider(settings_frame, "action_cooldown", "Cooldown (s)", 0.1, 1.0)

        # ---- Legend ----
        legend_frame = ttk.LabelFrame(self._root, text="Gesture legend")
        legend_frame.pack(fill="both", expand=True, **pad)
        legend_text = tk.Text(legend_frame, height=10, wrap="word", font=("Segoe UI", 8))
        legend_text.pack(fill="both", expand=True, padx=4, pady=4)
        for name, desc in GESTURE_LEGEND:
            legend_text.insert("end", f"{name}: {desc}\n")
        legend_text.config(state="disabled")

        self._poll_status()
        self._root.mainloop()

    # ------------------------------------------------------------
    def _add_slider(self, parent, key: str, label: str, lo: float, hi: float) -> None:
        row = tk.Frame(parent)
        row.pack(fill="x", padx=6, pady=3)
        tk.Label(row, text=label, width=16, anchor="w").pack(side="left")
        var = tk.DoubleVar(value=getattr(self.state, key))

        def on_change(_evt=None, key=key, var=var):
            self.state.update_status(**{key: var.get()})

        scale = tk.Scale(
            row, from_=lo, to=hi, resolution=(hi - lo) / 100, orient="horizontal",
            variable=var, command=lambda v, key=key, var=var: on_change(),
            length=150, showvalue=True,
        )
        scale.pack(side="left")
        self._sliders[key] = var

    def _poll_status(self) -> None:
        if self._root is None:
            return
        snap = self.state.snapshot()
        self._status_labels["camera_on"]["text"] = "ON" if snap["camera_on"] else "OFF"
        self._status_labels["hand_detected"]["text"] = "YES" if snap["hand_detected"] else "NO"
        self._status_labels["gesture"]["text"] = snap["gesture"]
        self._status_labels["action"]["text"] = snap["action"]
        self._status_labels["fps"]["text"] = f"{snap['fps']:.1f}"
        self._status_labels["control_state"]["text"] = "PAUSED" if snap["paused"] else snap["control_state"]

        if snap["stop_requested"]:
            self._root.destroy()
            return

        self._root.after(200, self._poll_status)

    # ------------------------------------------------------------
    def _on_start(self) -> None:
        self.state.set_paused(False)

    def _on_pause(self) -> None:
        self.state.toggle_paused()

    def _on_stop(self) -> None:
        self.state.request_stop()

    def _on_close(self) -> None:
        self.state.request_stop()
