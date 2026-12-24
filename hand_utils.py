"""
hand_utils.py - Reusable hand detection and feature extraction helpers.

Uses the MediaPipe "Hands" solution (legacy solutions API, mediapipe==0.10.21)
which ships its own model inside the package, so no download is needed.
"""

import cv2
import mediapipe as mp
import numpy as np

import config

_mp_hands = mp.solutions.hands
_mp_drawing = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


def open_camera(index=config.CAMERA_INDEX):
    """Open the webcam and return a cv2.VideoCapture, or raise CameraError."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise CameraError(
            f"Could not open webcam (index {index}).\n"
            "  - Is another app (Zoom, Teams, browser) using the camera?\n"
            "  - On macOS, allow camera access for your terminal in\n"
            "    System Settings > Privacy & Security > Camera.\n"
            "  - Try a different CAMERA_INDEX in config.py."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    # Some cameras open but return no frames - check one frame now.
    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise CameraError(f"Webcam (index {index}) opened but returned no image.")
    return cap


class HandDetector:
    """Thin wrapper around MediaPipe Hands for one hand at a time."""

    def __init__(self, static_image_mode=False):
        self.hands = _mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=config.MAX_NUM_HANDS,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def detect(self, frame_bgr):
        """
        Detect a hand in a BGR frame.

        Returns the landmarks of the first hand (MediaPipe NormalizedLandmarkList)
        or None if no hand was found.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False           # small speed-up for MediaPipe
        result = self.hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        return result.multi_hand_landmarks[0]

    def close(self):
        self.hands.close()

    # Allow "with HandDetector() as detector:"
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def landmarks_to_array(hand_landmarks):
    """Convert MediaPipe landmarks to a (21, 3) NumPy array of x, y, z."""
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)


def normalize_landmarks(points):
    """
    Make landmarks independent of hand position and distance to the camera.

    1. Translation: subtract the wrist (landmark 0) so the wrist is at (0,0,0).
    2. Scale: divide by the largest wrist-to-landmark distance, so a hand
       close to the camera and a hand far away give similar numbers.

    Returns a flat array of 63 features, or None if the hand is degenerate.
    """
    points = np.asarray(points, dtype=np.float32).reshape(config.NUM_LANDMARKS, 3)
    relative = points - points[0]
    scale = np.max(np.linalg.norm(relative, axis=1))
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    features = (relative / scale).flatten()
    if not np.all(np.isfinite(features)):
        return None
    return features


def extract_features(hand_landmarks):
    """MediaPipe landmarks -> 63 normalized features (or None)."""
    if hand_landmarks is None:
        return None
    return normalize_landmarks(landmarks_to_array(hand_landmarks))


def draw_landmarks(frame_bgr, hand_landmarks):
    """Draw the 21 points and their connections on the frame (in place)."""
    _mp_drawing.draw_landmarks(
        frame_bgr,
        hand_landmarks,
        _mp_hands.HAND_CONNECTIONS,
        _mp_styles.get_default_hand_landmarks_style(),
        _mp_styles.get_default_hand_connections_style(),
    )


def draw_text(frame, text, pos, scale=0.7, color=(255, 255, 255), bg=(0, 0, 0), thickness=2):
    """Draw readable text with a filled background box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - 4, y - h - 6), (x + w + 4, y + baseline + 2), bg, -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return h + baseline + 10    # line height, handy for stacking lines
