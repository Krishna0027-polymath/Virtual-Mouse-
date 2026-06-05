"""
Virtual Mouse Controller
Control your mouse using hand gestures via webcam.

Gestures:
  - Index finger up          -> Move mouse cursor
  - Index + Middle up        -> Left click
  - Index + Middle + Ring up -> Right click
  - All fingers up (palm)    -> Screenshot
  - Palm swipe right         -> Pause/Resume tracking
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time
import os
from datetime import datetime
import urllib.request
import winsound
import zipfile
import subprocess

# Safety 
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # Remove default pause for responsiveness

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(SCRIPT_DIR, "hand_landmarker.task")


def is_valid_task_model(path):
    """MediaPipe's native loader expects a zip archive starting at byte 0."""
    if not os.path.exists(path) or os.path.getsize(path) < 1024 * 1024:
        return False

    with open(path, "rb") as model_file:
        if model_file.read(2) != b"PK":
            return False

    return zipfile.is_zipfile(path)


def repair_task_model_header(path):
    if not os.path.exists(path):
        return

    with open(path, "rb") as model_file:
        model_data = model_file.read()

    zip_header = model_data.find(b"PK\x03\x04", 0, 32)
    if zip_header > 0:
        with open(path, "wb") as model_file:
            model_file.write(model_data[zip_header:])


def repack_task_model(path):
    tmp_path = path + ".repacked"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    with zipfile.ZipFile(path, "r") as source_zip:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as clean_zip:
            for item in source_zip.infolist():
                clean_zip.writestr(item.filename, source_zip.read(item.filename))

    if not is_valid_task_model(tmp_path):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError("Repacked hand_landmarker.task is not a valid MediaPipe model.")

    os.replace(tmp_path, path)


def ensure_hand_landmarker_model(path):
    repair_task_model_header(path)
    if is_valid_task_model(path):
        return

    print("Downloading hand_landmarker.task model...")
    tmp_path = path + ".download"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    repair_task_model_header(tmp_path)
    repack_task_model(tmp_path)
    if not is_valid_task_model(tmp_path):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError("Downloaded hand_landmarker.task is not a valid MediaPipe model.")

    os.replace(tmp_path, path)
    print("Model downloaded successfully.")


ensure_hand_landmarker_model(model_path)


def play_camera_sound():
    """Play a camera shutter sound using Windows system sound."""
    sound_paths = [
        r"C:\Windows\Media\Camera shutter.wav",
        r"C:\Windows\Media\Notification.wav",
        r"C:\Windows\Media\ding.wav"
    ]
    
    for sound_path in sound_paths:
        if os.path.exists(sound_path):
            try:
                winsound.PlaySound(sound_path, winsound.SND_FILENAME)
                return
            except:
                continue
    
    # Fallback to loud beeps if no sound file found
    winsound.Beep(1000, 300)
    time.sleep(0.1)
    winsound.Beep(1500, 300)


def create_hand_detector():
    last_error = None
    for attempt in range(2):
        try:
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.75,
                min_hand_presence_confidence=0.75,
                min_tracking_confidence=0.75
            )
            return vision.HandLandmarker.create_from_options(options)
        except RuntimeError as error:
            last_error = error
            if attempt == 0 and "zip archive" in str(error):
                print("Rebuilding hand_landmarker.task archive for MediaPipe...")
                repack_task_model(model_path)
                continue
            break

    raise RuntimeError(f"MediaPipe HandLandmarker could not be created: {last_error}")


def detect_hands(rgb_frame):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return hand_detector.detect(mp_image)


hand_detector = create_hand_detector()

# Screen dimensions
SCREEN_W, SCREEN_H = pyautogui.size()

#Landmark indices 
WRIST        = 0
THUMB_TIP    = 4
INDEX_TIP    = 8
INDEX_MCP    = 5
MIDDLE_TIP   = 12
MIDDLE_MCP   = 9
RING_TIP     = 16
RING_MCP     = 13
PINKY_TIP    = 20
PINKY_MCP    = 17

#  Tunable constants 
SMOOTHING          = 2          # Exponential smoothing frames (higher = smoother)
PINCH_THRESHOLD    = 0.045      # Fraction of hand width
CLICK_COOLDOWN     = 0.35       # Seconds between clicks
DOUBLE_PINCH_GAP   = 0.40       # Max seconds between two pinches for right-click
FIST_OPEN_TIMEOUT  = 1.2        # Max seconds between close and open for screenshot
MARGIN_FRAC        = 0.02       # Crop margin to improve mapping accuracy

#State
prev_x, prev_y     = 0, 0
smooth_x, smooth_y = 0, 0

last_click_time    = 0.0

prev_fingers_y     = 0.0
last_scroll_time   = 0.0

palm_open_time     = 0.0
palm_was_open      = False
screenshot_pending = False

# Helpers
def dist(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)

def lm(detection_result, idx):
    """Get landmark from detection result."""
    if not detection_result.hand_landmarks or len(detection_result.hand_landmarks) == 0:
        return None
    return detection_result.hand_landmarks[0][idx]

def finger_up(detection_result, tip, mcp):
    """Check if finger is raised."""
    tip_lm = lm(detection_result, tip)
    mcp_lm = lm(detection_result, mcp)
    if tip_lm is None or mcp_lm is None:
        return False
    return tip_lm.y < mcp_lm.y

def all_fingers_down(detection_result):
    """True when all four fingers are curled (fist)."""
    for tip, mcp in [(INDEX_TIP, INDEX_MCP), (MIDDLE_TIP, MIDDLE_MCP),
                     (RING_TIP, RING_MCP), (PINKY_TIP, PINKY_MCP)]:
        if finger_up(detection_result, tip, mcp):
            return False
    return True

def only_index_up(detection_result):
    """Check if only index finger is raised."""
    index = finger_up(detection_result, INDEX_TIP, INDEX_MCP)
    middle = finger_up(detection_result, MIDDLE_TIP, MIDDLE_MCP)
    ring   = finger_up(detection_result, RING_TIP, RING_MCP)
    pinky  = finger_up(detection_result, PINKY_TIP, PINKY_MCP)
    return index and not middle and not ring and not pinky

def index_and_middle_up(detection_result):
    """Check if index and middle fingers are up, others down."""
    index  = finger_up(detection_result, INDEX_TIP, INDEX_MCP)
    middle = finger_up(detection_result, MIDDLE_TIP, MIDDLE_MCP)
    ring   = finger_up(detection_result, RING_TIP, RING_MCP)
    pinky  = finger_up(detection_result, PINKY_TIP, PINKY_MCP)
    return index and middle and not ring and not pinky

def index_middle_and_ring_up(detection_result):
    """Check if index, middle, and ring fingers are up, pinky down."""
    index  = finger_up(detection_result, INDEX_TIP, INDEX_MCP)
    middle = finger_up(detection_result, MIDDLE_TIP, MIDDLE_MCP)
    ring   = finger_up(detection_result, RING_TIP, RING_MCP)
    pinky  = finger_up(detection_result, PINKY_TIP, PINKY_MCP)
    return index and middle and ring and not pinky

def all_fingers_up(detection_result):
    """Check if all fingers are raised (palm open)."""
    index  = finger_up(detection_result, INDEX_TIP, INDEX_MCP)
    middle = finger_up(detection_result, MIDDLE_TIP, MIDDLE_MCP)
    ring   = finger_up(detection_result, RING_TIP, RING_MCP)
    pinky  = finger_up(detection_result, PINKY_TIP, PINKY_MCP)
    thumb  = finger_up(detection_result, THUMB_TIP, WRIST)
    return index and middle and ring and pinky and thumb

def get_fingers_center_y(detection_result):
    """Get the average Y position of all fingertips."""
    tips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP, THUMB_TIP]
    y_coords = []
    for tip in tips:
        lm_point = lm(detection_result, tip)
        if lm_point is not None:
            y_coords.append(lm_point.y)
    return np.mean(y_coords) if y_coords else 0.5

def detect_scroll_down(detection_result, prev_y, now, last_scroll_time):
    """Check if all fingers are moving down for scroll."""
    if not all_fingers_up(detection_result):
        return False
    curr_y = get_fingers_center_y(detection_result)
    # Fingers moving down (Y increasing) and enough time has passed
    return curr_y > prev_y + 0.05 and (now - last_scroll_time) > 0.2

def detect_scroll_up(detection_result, prev_y, now, last_scroll_time):
    """Check if all fingers are moving up for scroll."""
    if not all_fingers_up(detection_result):
        return False
    curr_y = get_fingers_center_y(detection_result)
    # Fingers moving up (Y decreasing) and enough time has passed
    return curr_y < prev_y - 0.05 and (now - last_scroll_time) > 0.2

def palm_center_x(detection_result):
    """Normalised X of the palm centroid."""
    pts = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    coords = []
    for p in pts:
        lm_point = lm(detection_result, p)
        if lm_point is not None:
            coords.append(lm_point.x)
    return np.mean(coords) if coords else 0.5

def map_to_screen(nx, ny, margin=MARGIN_FRAC):
    """Map normalised [0, 1] to full screen."""
    # Clamp to valid range without aggressive margin clipping
    cx = np.clip(nx, 0, 1)
    cy = np.clip(ny, 0, 1)
    return int(cx * SCREEN_W), int(cy * SCREEN_H)

def draw_hud(frame, status, gesture, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (w, 64), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    color = (80, 220, 120)
    state_txt = "TRACKING"
    cv2.putText(frame, state_txt, (12, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Gesture: {gesture}", (200, 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    fps_txt = f"FPS {fps:.0f}"
    cv2.putText(frame, fps_txt, (w - 110, 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (150, 150, 150), 1, cv2.LINE_AA)

    return frame


def start_menu():
    """Display start menu and return True if user wants to start."""
    print("\n" + "="*50)
    print("   VIRTUAL MOUSE CONTROLLER")
    print("="*50)
    print("\nGestures:")
    print("   1. Index finger up          -> Move cursor")
    print("   2. Index + Middle up        -> Left click")
    print("   3. Index + Middle + Ring up -> Right click")
    print("   4. All fingers up (palm)    -> Screenshot")
    print("\nControls:")
    print("   Press Q to quit program")
    print("="*50)
    
    while True:
        choice = input("\nStart Virtual Mouse? (y/n): ").strip().lower()
        if choice == 'y':
            return True
        elif choice == 'n':
            print("Program exited.")
            return False
        else:
            print("Invalid choice. Please enter 'y' or 'n'.")

def main():
    global smooth_x, smooth_y
    global last_click_time
    global palm_was_open, palm_open_time, screenshot_pending
    global prev_fingers_y, last_scroll_time

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)

    if not cap.isOpened():
        print(" Cannot open webcam. Check camera permissions.")
        return

    print("\n  Virtual Mouse started. Press Q to quit.\n")

    alpha   = 1 / SMOOTHING
    prev_t  = time.time()
    gesture = "—"

    # Screenshots folder
    ss_dir = os.path.join(os.path.expanduser("~"), "VirtualMouse_Screenshots")
    os.makedirs(ss_dir, exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        fps = 1.0 / max(now - prev_t, 1e-5)
        prev_t = now

        frame = cv2.flip(frame, 1)  # Mirror for natural feel
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        detection_result = detect_hands(rgb)

        gesture = "-"

        if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            # Draw landmarks manually
            hand_landmarks = detection_result.hand_landmarks[0]
            for landmark_idx, landmark in enumerate(hand_landmarks):
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                
                # Draw connections (simple finger bones)
                if landmark_idx in [1, 5, 9, 13, 17]:
                    if landmark_idx > 0:
                        prev_lm = hand_landmarks[landmark_idx - 1]
                        prev_x = int(prev_lm.x * frame.shape[1])
                        prev_y = int(prev_lm.y * frame.shape[0])
                        cv2.line(frame, (prev_x, prev_y), (x, y), (0, 255, 0), 1)

            # ── Scroll: All fingers moving up or down ────────────────
            fingers_center_y = get_fingers_center_y(detection_result)
            
            if detect_scroll_down(detection_result, prev_fingers_y, now, last_scroll_time):
                pyautogui.scroll(-5)
                gesture = "SCROLL DOWN"
                print("     Scroll down")
                last_scroll_time = now
                prev_fingers_y = fingers_center_y
            
            elif detect_scroll_up(detection_result, prev_fingers_y, now, last_scroll_time):
                pyautogui.scroll(5)
                gesture = "SCROLL UP"
                print("     Scroll up")
                last_scroll_time = now
                prev_fingers_y = fingers_center_y
            
            else:
                prev_fingers_y = fingers_center_y
            
            # ── Screenshot: Palm open (all fingers up) ────────────────
            palm_open = all_fingers_up(detection_result)

            if palm_open and not palm_was_open:
                palm_was_open  = True
                palm_open_time = now
                gesture = "PALM OPEN"

            elif palm_open and palm_was_open:
                # Take screenshot if palm held open for 0.5 seconds
                if (now - palm_open_time) >= 0.5 and not screenshot_pending:
                    pyautogui.hotkey('win', 'prtsc')
                    play_camera_sound()
                    print(f"     Screenshot triggered (Windows+PrintScreen)")
                    gesture = "SCREENSHOT"
                    screenshot_pending = True

            elif not palm_open and palm_was_open:
                palm_was_open      = False
                screenshot_pending = False

            # ── Right click: Index + Middle + Ring up ────────────────
            if index_middle_and_ring_up(detection_result) and (now - last_click_time) > CLICK_COOLDOWN:
                pyautogui.rightClick()
                gesture = "RIGHT CLICK"
                print("     Right click")
                last_click_time = now

            # ── Left click: Index + Middle up ──────────────────────
            elif index_and_middle_up(detection_result) and (now - last_click_time) > CLICK_COOLDOWN:
                pyautogui.click()
                gesture = "LEFT CLICK"
                print("     Left click")
                last_click_time = now

            # ── Cursor movement with index finger ──────────────────
            elif only_index_up(detection_result):
                index_lm = lm(detection_result, INDEX_TIP)
                if index_lm is not None:
                    ix = index_lm.x
                    iy = index_lm.y

                    tx, ty = map_to_screen(ix, iy)

                    # Adaptive smoothing
                    delta = np.hypot(tx - smooth_x, ty - smooth_y)
                    adaptive_alpha = 0.7 if delta > 80 else 0.35
                    smooth_x = adaptive_alpha * tx + (1 - adaptive_alpha) * smooth_x
                    smooth_y = adaptive_alpha * ty + (1 - adaptive_alpha) * smooth_y

                    pyautogui.moveTo(int(smooth_x), int(smooth_y))
                    gesture = "MOVE"

                    # Draw fingertip circle
                    fx = int(ix * frame.shape[1])
                    fy = int(iy * frame.shape[0])
                    cv2.circle(frame, (fx, fy), 12, (0, 255, 180), -1)
                    cv2.circle(frame, (fx, fy), 16, (255, 255, 255), 2)

        draw_hud(frame, "ACTIVE", gesture, fps)

        cv2.imshow("Virtual Mouse  [Q to quit]", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break

    cap.release()
    if hasattr(hand_detector, "close"):
        hand_detector.close()
    cv2.destroyAllWindows()
    print("\n  Virtual Mouse stopped.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  Interrupted by user. Closing...")
    except Exception as e:
        print(f"\n  Error: {e}")
    finally:
        cv2.destroyAllWindows()
        print("  Program closed.")
