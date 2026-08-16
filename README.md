# AirControl AI

Real-time, CPU-only hand-gesture control for Windows laptops. Point your
webcam at your hand and control the mouse, clicks, drag, scroll, volume,
and a couple of keyboard shortcuts — no GPU, no cloud, no training.

---

## 1. Features

- Real-time single-hand tracking using the **current MediaPipe Tasks API**
  (`mediapipe.tasks.python.vision.HandLandmarker`) — not the legacy
  `mp.solutions.hands` API.
- Cursor movement, left/right click, double-click, drag-and-drop, scroll,
  volume up/down, Alt+Tab, Win+D.
- Jitter-free cursor via exponential smoothing + dead-zone filtering.
- Debounced, cooldown-protected gesture triggers — no accidental repeated
  clicks.
- Pause/resume safety gestures (open palm, fist) plus an ESC emergency
  stop and a `P` pause hotkey.
- Lightweight Tkinter control panel with live status, sliders, and a
  gesture legend.
- `TEST_MODE` for safely tuning gestures without moving the real mouse.
- Modular architecture designed for future features (two-hand gestures,
  per-app profiles, custom gesture recording, etc.).

## 2. Architecture

```
aircontrol-ai/
├── main.py                  # application entry point / main loop
├── config.py                 # all tunable settings in one place
├── requirements.txt
├── README.md
│
├── assets/
│   └── hand_landmarker.task   # <- you provide this (see Model setup)
│
├── core/
│   ├── camera.py              # OpenCV VideoCapture wrapper + fallback index
│   ├── hand_tracker.py        # MediaPipe Tasks HandLandmarker wrapper
│   ├── gesture_detector.py    # per-frame landmark -> raw gesture classification
│   ├── gesture_state.py       # stabilization, debounce, cooldown, drag/scroll logic
│   ├── mouse_controller.py    # screen mapping, smoothing, PyAutoGUI mouse calls
│   ├── keyboard_controller.py # PyAutoGUI keyboard/media calls
│   └── action_manager.py      # single dispatch point: gesture -> real action
│
├── ui/
│   └── control_panel.py       # Tkinter status panel + settings sliders
│
└── utils/
    ├── geometry.py             # distance/angle/mapping helpers
    └── smoothing.py            # exponential smoother + rolling history buffer
```

**Why split like this:** detection code (`gesture_detector.py`,
`gesture_state.py`) never imports PyAutoGUI. It only produces gesture
names and events. `action_manager.py` is the single choke point that
turns those events into real mouse/keyboard actions (or, in `TEST_MODE`,
just logs them). This keeps the system easy to extend and safe to test.

## 3. Requirements

- Windows 10 / 11 (primary target; the code is otherwise cross-platform)
- Python 3.9–3.12
- A working webcam
- No GPU required

## 4. Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 5. Model setup (required)

AirControl AI needs Google's official **Hand Landmarker** task-bundle
model file, `hand_landmarker.task`. It is not bundled with this project
(binary model files shouldn't be blindly downloaded/committed).

1. Download it from the official MediaPipe model page:
   `https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models`
   (choose the "float16" or "full" hand landmarker `.task` model).
2. Place the downloaded file at:
   `aircontrol-ai/assets/hand_landmarker.task`

If the file is missing, the app will fail fast on startup with a clear
message:

```
Hand Landmarker model not found.
Expected file at: ...\assets\hand_landmarker.task
```

## 6. Running

```powershell
python main.py
```

- A camera preview window opens with hand landmarks and a status overlay.
- A separate Tkinter control panel window shows live status and settings.
- Press **ESC** in the camera window to quit immediately (emergency stop).
- Press **P** to pause/resume gesture control (or use the panel buttons).

## 7. Gesture table

| Gesture | Hand pose | Action |
|---|---|---|
| Move mouse | Index finger extended only | Moves cursor |
| Left click | Thumb + index pinch, released quickly | Single left click |
| Drag | Thumb + index pinch, held | Mouse-down, moves, mouse-up on release |
| Right click | Thumb + middle pinch | Single right click |
| Double click | Index + middle extended, held still | Double click |
| Scroll | Index + middle extended, moved up/down | Scroll up/down |
| Pause/Resume | Open palm (all 5 fingers) or Fist (all closed) | Pauses control |
| Volume up | Only thumb extended, pointing up | Volume up |
| Volume down | Only thumb extended, pointing down | Volume down |
| Alt+Tab | Index + middle + ring extended | Switch window |
| Win+D | Index + middle + ring + pinky extended (no thumb) | Show desktop |

> **Note on gesture overlap:** the spec's "double click" and "scroll"
> gestures share the same finger pose (index + middle extended). This is
> resolved by *movement*: hold the pose still to double-click; move your
> hand up/down to scroll. Likewise, "left click" and "drag" share the
> thumb+index pinch — a quick pinch clicks, a held pinch drags. See
> `core/gesture_state.py` for the exact state machine.

## 8. Configuration

Everything tunable lives in `config.py`, including:

- `PINCH_THRESHOLD`, `SMOOTHING_FACTOR`, `MOUSE_SENSITIVITY`, `DEAD_ZONE`
- `GESTURE_STABLE_FRAMES`, `ACTION_COOLDOWN`, `PINCH_HOLD_FOR_DRAG`
- `SCROLL_SENSITIVITY`, `CAMERA_INDEX`, `TEST_MODE`
- `GESTURE_ACTIONS` — remap any gesture name to any `ActionManager` method
  name without touching detection code.

Most of these (sensitivity, thresholds, smoothing, cooldown) can also be
adjusted live from the control panel sliders while the app is running.

## 9. Test mode

Set `TEST_MODE = True` in `config.py` to safely try out gestures:

- Camera, landmarks, and gesture detection all run normally.
- No real mouse/keyboard action is executed.
- The overlay and log show `Detected: <gesture> / Would execute: <action>`.

Use this whenever you change thresholds or add a new gesture, before
trusting it with real mouse control.

## 10. Troubleshooting

- **"Hand Landmarker model not found"** — see section 5; the `.task` file
  must be placed at `assets/hand_landmarker.task`.
- **Camera won't open** — another app may be using it, or try changing
  `CAMERA_INDEX` in `config.py` (the app also auto-tries index 1 if index
  0 fails).
- **Cursor is jittery** — increase `SMOOTHING_FACTOR` or `DEAD_ZONE`.
- **Clicks fire repeatedly** — increase `ACTION_COOLDOWN` or
  `GESTURE_STABLE_FRAMES`.
- **Drag triggers instead of click (or vice-versa)** — adjust
  `PINCH_HOLD_FOR_DRAG`.
- **MediaPipe import errors** — make sure you installed from
  `requirements.txt` inside the virtual environment; old tutorials using
  `mediapipe.solutions.hands` are not compatible with this project.

## 11. Performance tips

- Keep resolution at 640x480 (default) — no need for 1080p.
- Close other camera-using apps.
- `TEST_MODE` and the debug overlay have negligible CPU cost; the main
  cost is MediaPipe inference, which already targets CPU efficiently.
- FPS is shown in both the camera overlay and the control panel.

## 12. Safety

- **ESC** instantly stops the application.
- **P** toggles gesture control on/off without closing the app.
- PyAutoGUI's corner fail-safe stays enabled (`config.PYAUTOGUI_FAILSAFE`)
  — slam the cursor into a screen corner to abort an action.
- If the hand disappears from view, cursor movement stops and any active
  drag is safely released.
- Actions only execute above `MIN_HAND_PRESENCE_TO_ACT` confidence.
- Every action is debounced — a single gesture never repeats an action
  every frame.

## 13. Future improvements

The architecture leaves room for (not implemented yet):

- Two-hand gestures
- Custom gesture recording / calibration
- Per-application profiles (Chrome, VS Code, media player, presentations)
- Virtual keyboard, voice commands
- A gesture-customization UI (beyond editing `config.py`)
- Left-handed mode, sensitivity profiles

## 14. Example usage

1. Install dependencies and place the model file (sections 4–5).
2. `python main.py`
3. Hold up your index finger to move the cursor around the screen.
4. Pinch thumb + index quickly to click; hold the pinch to drag a window
   or select text.
5. Show an open palm to pause control before putting your hand down.
