"""
predict.py - Live gesture recognition from the webcam.

Keys:
    Q/ESC  quit

The confidence threshold is only a BASIC rejection mechanism: the model can
still give a confident (wrong) answer for hand poses it was never trained on.
"""

import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

import config
from hand_utils import CameraError, HandDetector, draw_landmarks, draw_text, extract_features, open_camera

WINDOW_NAME = "SARA - Live Gesture Recognition (Q to quit)"


class ModelLoadError(RuntimeError):
    pass


def load_model(path=config.MODEL_PATH):
    """Load the model bundle saved by train.py. Returns (model, metadata)."""
    if not path.exists():
        raise ModelLoadError(f"Trained model not found: {path}\nTrain the model first (menu option 2).")
    try:
        bundle = joblib.load(path)
        model, metadata = bundle["model"], bundle["metadata"]
    except Exception as e:  # corrupted file, version mismatch, wrong format...
        raise ModelLoadError(f"Could not load model from {path}: {e}\nRetrain the model (menu option 2).")
    if metadata.get("feature_count") != config.NUM_FEATURES:
        raise ModelLoadError(
            f"Model expects {metadata.get('feature_count')} features but the app produces "
            f"{config.NUM_FEATURES}. Retrain the model."
        )
    return model, metadata


def predict_features(model, features):
    """Return (label, confidence) for one 63-feature vector."""
    proba = model.predict_proba(features.reshape(1, -1))[0]
    best = int(np.argmax(proba))
    return model.classes_[best], float(proba[best])


class PredictionSmoother:
    """
    Majority vote over the last N frames to stop the label from flickering.

    Each frame contributes its label, or UNKNOWN if confidence < threshold.
    The displayed label is the most common one in the window, but only if it
    holds at least MIN_VOTE_RATIO of the window; otherwise UNKNOWN.
    """

    def __init__(self, window=config.SMOOTHING_WINDOW, threshold=config.CONFIDENCE_THRESHOLD,
                 min_ratio=config.MIN_VOTE_RATIO):
        self.history = deque(maxlen=window)
        self.threshold = threshold
        self.min_ratio = min_ratio

    def update(self, label, confidence):
        vote = label if confidence >= self.threshold else config.UNKNOWN_TEXT
        self.history.append((vote, confidence))
        return self.current()

    def current(self):
        """Return (smoothed_label, mean_confidence_of_that_label)."""
        if not self.history:
            return config.UNKNOWN_TEXT, 0.0
        votes = Counter(v for v, _ in self.history)
        label, n = votes.most_common(1)[0]
        if n / self.history.maxlen < self.min_ratio:
            return config.UNKNOWN_TEXT, 0.0
        conf = float(np.mean([c for v, c in self.history if v == label]))
        return label, conf

    def reset(self):
        self.history.clear()


def run_prediction():
    """Open the webcam and show live predictions until Q is pressed."""
    try:
        model, metadata = load_model()
    except ModelLoadError as e:
        print(f"\n[!] {e}")
        return

    print(f"\nLoaded model trained {metadata.get('trained_at')} on {metadata.get('n_samples')} samples.")
    print(f"Confidence threshold: {config.CONFIDENCE_THRESHOLD:.0%}   Smoothing window: {config.SMOOTHING_WINDOW} frames")

    try:
        cap = open_camera()
    except CameraError as e:
        print(f"\n[!] {e}")
        return

    label_to_output = metadata.get("label_to_output", config.LABEL_TO_OUTPUT)
    smoother = PredictionSmoother()
    fps, prev = 0.0, time.time()

    try:
        with HandDetector() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[!] Lost connection to the webcam.")
                    break
                if config.MIRROR_PREVIEW:
                    frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                hand = detector.detect(frame)
                features = extract_features(hand)

                if features is None:
                    smoother.reset()
                    draw_text(frame, "No hand detected", (10, 40), 1.0, (0, 0, 255))
                else:
                    draw_landmarks(frame, hand)
                    raw_label, raw_conf = predict_features(model, features)
                    label, conf = smoother.update(raw_label, raw_conf)

                    if label == config.UNKNOWN_TEXT:
                        text, color = config.UNKNOWN_TEXT, (0, 165, 255)
                    else:
                        text, color = label_to_output.get(label, label), (0, 255, 0)
                    draw_text(frame, text, (10, 55), 1.8, color, thickness=4)
                    draw_text(frame, f"Confidence: {conf:.0%}" if conf else "Confidence: -",
                              (10, 105), 0.8)
                    draw_text(frame, f"Raw: {config.LABEL_TO_NAME.get(raw_label, raw_label)} {raw_conf:.0%}",
                              (10, 140), 0.6, (200, 200, 200))

                # FPS (smoothed so the number is readable)
                now = time.time()
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
                prev = now
                draw_text(frame, f"FPS: {fps:.1f}", (w - 140, 30), 0.7, (255, 255, 0))
                draw_text(frame, f"Threshold {config.CONFIDENCE_THRESHOLD:.0%}   Q: quit",
                          (10, h - 15), 0.6, (200, 200, 200))

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    run_prediction()
