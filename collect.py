"""
collect.py - Webcam interface for collecting labelled gesture samples.

Keys:
    1-9    select gesture label (one key per gesture in config.GESTURES)
    SPACE  capture one sample (hold to capture continuously, with a short cooldown)
    Q/ESC  quit

Samples are APPENDED to data/dataset.csv, so existing data is never deleted.
"""

import csv
import time
from datetime import datetime

import cv2
import numpy as np

import config
from dataset_utils import DatasetError, class_counts, load_dataset
from hand_utils import CameraError, HandDetector, draw_landmarks, draw_text, extract_features, open_camera

WINDOW_NAME = "SARA - Dataset Collection (Q to quit)"


def _feature_key(features):
    """Rounded tuple used to detect exact/near-exact duplicate samples."""
    return tuple(np.round(features, config.DUPLICATE_DECIMALS).tolist())


def _load_existing():
    """Return (counts per label, set of duplicate keys) from the current dataset."""
    counts = {label: 0 for label in config.GESTURE_LABELS}
    seen = set()
    if not config.DATASET_PATH.exists():
        return counts, seen
    df, invalid = load_dataset()          # raises DatasetError on bad header
    if invalid:
        print(f"[!] Note: {len(invalid)} invalid record(s) in the existing dataset will be ignored.")
    counts = class_counts(df)
    for row in df[config.FEATURE_COLUMNS].to_numpy(dtype=np.float32):
        seen.add(_feature_key(row))
    return counts, seen


def _append_sample(label, session_id, features):
    """Append one row to dataset.csv, writing the header if the file is new."""
    is_new = not config.DATASET_PATH.exists() or config.DATASET_PATH.stat().st_size == 0
    with open(config.DATASET_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(config.CSV_COLUMNS)
        timestamp = datetime.now().isoformat(timespec="seconds")
        writer.writerow([label, session_id, timestamp] + [f"{v:.6f}" for v in features])


def _draw_ui(frame, selected_label, counts, message, msg_color, hand_found):
    h, w = frame.shape[:2]
    y = 30
    sel = next(g for g in config.GESTURES if g["label"] == selected_label)
    y += draw_text(frame, f"Selected: [{sel['key']}] {sel['name']} -> {sel['output']}",
                   (10, y), 0.8, (0, 255, 255))

    # Gesture list with sample counts
    for g in config.GESTURES:
        n = counts[g["label"]]
        color = (0, 255, 0) if n >= config.RECOMMENDED_SAMPLES_PER_CLASS else (255, 255, 255)
        marker = ">" if g["label"] == selected_label else " "
        y += draw_text(frame, f"{marker}[{g['key']}] {g['name']:<12} {n:>4}/{config.RECOMMENDED_SAMPLES_PER_CLASS}",
                       (10, y), 0.6, color)

    status = "Hand detected" if hand_found else "No hand detected"
    draw_text(frame, status, (w - 230, 30), 0.6,
              (0, 255, 0) if hand_found else (0, 0, 255))

    if message:
        draw_text(frame, message, (10, h - 50), 0.7, msg_color)
    last_key = config.GESTURES[-1]["key"]
    draw_text(frame, f"1-{last_key}: select   SPACE: capture (hold = repeat)   Q: quit",
              (10, h - 15), 0.6, (200, 200, 200))


def run_collection(session_id=None):
    """Open the webcam and collect samples until the user presses Q."""
    config.ensure_directories()

    if not session_id:
        session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")

    try:
        counts, seen = _load_existing()
    except DatasetError as e:
        print(f"\n[!] {e}")
        return

    try:
        cap = open_camera()
    except CameraError as e:
        print(f"\n[!] {e}")
        return

    print(f"\nCollecting with session id: {session_id}")
    print("A webcam window has opened. Click it so it receives key presses.")

    selected = config.GESTURE_LABELS[0]
    message, msg_color, msg_until = "", (255, 255, 255), 0.0
    last_capture = 0.0
    saved_this_run = 0

    try:
        with HandDetector() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[!] Lost connection to the webcam.")
                    break
                if config.MIRROR_PREVIEW:
                    frame = cv2.flip(frame, 1)

                hand = detector.detect(frame)
                if hand is not None:
                    draw_landmarks(frame, hand)

                if time.time() > msg_until:
                    message = ""
                _draw_ui(frame, selected, counts, message, msg_color, hand is not None)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                # window closed with the mouse?
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == 255:            # no key pressed
                    continue
                ch = chr(key).lower() if key < 128 else ""

                if ch == "q" or key == 27:
                    break
                elif ch in config.KEY_TO_LABEL:
                    selected = config.KEY_TO_LABEL[ch]
                    message, msg_color = f"Selected {config.LABEL_TO_NAME[selected]}", (0, 255, 255)
                    msg_until = time.time() + 1.5
                elif key == 32:           # SPACE
                    now = time.time()
                    if now - last_capture < config.CAPTURE_COOLDOWN_SEC:
                        continue
                    last_capture = now
                    features = extract_features(hand)
                    if features is None:
                        message, msg_color = "No hand detected - sample NOT saved", (0, 0, 255)
                    else:
                        fkey = _feature_key(features)
                        if fkey in seen:
                            message, msg_color = "Duplicate sample - skipped", (0, 165, 255)
                        else:
                            _append_sample(selected, session_id, features)
                            seen.add(fkey)
                            counts[selected] += 1
                            saved_this_run += 1
                            message = f"Saved {config.LABEL_TO_NAME[selected]} #{counts[selected]}"
                            msg_color = (0, 255, 0)
                    msg_until = time.time() + 1.0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    print(f"\nSaved {saved_this_run} new sample(s) to {config.DATASET_PATH}")
    for g in config.GESTURES:
        print(f"  {g['name']:<13} {counts[g['label']]:>5}")


if __name__ == "__main__":
    run_collection()
