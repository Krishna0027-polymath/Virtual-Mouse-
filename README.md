# 🖱️ Virtual Mouse Controller

Control your computer's mouse cursor entirely through hand gestures detected by your webcam — no physical mouse needed.

---

## ✋ Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Move cursor |
| ✌️ Index + Middle fingers up | Left click |
| 🤟 Index + Middle + Ring fingers up | Right click |
| 🖐️ All fingers up — hold 1.5s | Screenshot (Win + PrtSc) |
| 🖐️ Open palm moving up/down | Scroll up / Scroll down |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- A working webcam
- Windows OS

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/virtual-mouse.git
   cd virtual-mouse
   ```

2. **Install dependencies**
   ```bash
   pip install opencv-python mediapipe pyautogui numpy
   ```

3. **Run**
   ```bash
   python virtual_mouse.py
   ```

> The MediaPipe hand landmark model (`hand_landmarker.task`) downloads automatically on first run (~25 MB).

---

## ⚙️ How It Works

1. **Hand Detection** — MediaPipe Hand Landmarker tracks 21 landmarks on your hand in real time via webcam.
2. **Gesture Recognition** — Finger tip vs. knuckle (MCP) Y-positions determine which fingers are raised, mapping to specific gestures.
3. **Screen Mapping** — The index fingertip's normalised webcam coordinates are mapped to full screen resolution with a small edge margin (`MARGIN_FRAC = 0.05`) so the cursor can reach every pixel.
4. **Adaptive Smoothing** — Cursor movement uses speed-aware smoothing: fast movements get `alpha = 0.7` (snappy), slow precision movements get `alpha = 0.35` (stable), eliminating jitter without adding lag.
5. **Mouse Control** — `pyautogui` executes the actual OS-level mouse moves and clicks.

---

## 🔧 Tunable Constants

Found at the top of `virtual_mouse.py`:

| Constant | Default | Effect |
|---|---|---|
| `SMOOTHING` | `2` | Base smoothing factor — lower is more responsive |
| `MARGIN_FRAC` | `0.05` | Edge dead-zone fraction — lower gives more screen reach |
| `CLICK_COOLDOWN` | `0.35` | Minimum seconds between clicks |
| `PINCH_THRESHOLD` | `0.045` | Pinch detection sensitivity |

---

## 📁 Project Structure

```
virtual-mouse/
├── virtual_mouse.py        # Main application
├── hand_landmarker.task    # MediaPipe model (auto-downloaded on first run)
└── README.md
```

Screenshots are saved automatically to `~/VirtualMouse_Screenshots/`.

---

## 🪟 Platform

**Windows only** — relies on `winsound` for audio feedback and `Win + PrtSc` for screenshots.

---

## 📄 License

MIT License — free to use, modify, and distribute.
