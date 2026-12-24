"""
web_app.py - Local web interface for the SARA POC.

Run:   python web_app.py      then open http://127.0.0.1:5050

How it works
------------
The browser shows the webcam and sends small JPEG frames to this local Flask
server. The server runs exactly the same MediaPipe + feature + Random Forest
code as the terminal app (hand_utils / collect / train / predict), so data
collected in the browser and in the terminal app is fully compatible.

Nothing leaves your computer: the server only listens on 127.0.0.1.
"""

import contextlib
import io
import os
import tempfile
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

import config
import collect
import dataset_utils
import predict
import speech
import train
from hand_utils import HandDetector, extract_features

app = Flask(__name__, static_folder=None)
WEB_DIR = config.BASE_DIR / "web"
PORT = 5050      # 5000 is used by AirPlay on macOS

# One colour per gesture (finger colours of the landmark skeleton), used by the UI.
GESTURE_COLORS = ["#E4572E", "#E9A23B", "#3E9B5B", "#2E7DAF", "#8E4A9E", "#4A6FA5", "#B5533C", "#5B8C85", "#7A6C5D"]


class AppState:
    """Everything the server keeps in memory. A lock makes MediaPipe calls one at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.detector = None
        self.model = None
        self.metadata = None
        self.model_mtime = None
        self.smoother = predict.PredictionSmoother()
        self.counts = {label: 0 for label in config.GESTURE_LABELS}
        self.seen = set()
        self.last_capture = 0.0
        self.dataset_error = None

    def get_detector(self):
        if self.detector is None:
            self.detector = HandDetector()
        return self.detector

    def refresh_dataset(self):
        try:
            self.counts, self.seen = collect._load_existing()
            self.dataset_error = None
        except dataset_utils.DatasetError as e:
            self.dataset_error = str(e)

    def get_model(self):
        """Load the model, and reload it automatically after retraining."""
        if not config.MODEL_PATH.exists():
            self.model, self.metadata, self.model_mtime = None, None, None
            raise predict.ModelLoadError("No trained model yet. Collect samples, then train the model.")
        mtime = config.MODEL_PATH.stat().st_mtime
        if self.model is None or mtime != self.model_mtime:
            self.model, self.metadata = predict.load_model()
            self.model_mtime = mtime
            self.smoother.reset()
        return self.model, self.metadata


state = AppState()


def _model_summary():
    try:
        _, meta = state.get_model()
    except predict.ModelLoadError as e:
        return {"available": False, "message": str(e).splitlines()[0]}
    ev = meta.get("evaluation", {})
    return {
        "available": True,
        "trained_at": meta.get("trained_at"),
        "n_samples": meta.get("n_samples"),
        "accuracy": ev.get("accuracy"),
        "sessions": meta.get("sessions", []),
    }


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.get("/")
def landing():
    return send_from_directory(WEB_DIR, "landing.html")


@app.get("/app")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(WEB_DIR, name)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/state")
def api_state():
    with state.lock:
        state.refresh_dataset()
        model = _model_summary()
    trained = set((state.metadata or {}).get("labels", []))
    gestures = [dict(g, color=GESTURE_COLORS[i % len(GESTURE_COLORS)], trained=g["label"] in trained)
                for i, g in enumerate(config.GESTURES)]
    return jsonify({
        "gestures": gestures,
        "max_gestures": config.MAX_GESTURES,
        "counts": state.counts,
        "dataset_error": state.dataset_error,
        "recommended": config.RECOMMENDED_SAMPLES_PER_CLASS,
        "minimum": config.MIN_SAMPLES_PER_CLASS,
        "threshold": config.CONFIDENCE_THRESHOLD,
        "window": config.SMOOTHING_WINDOW,
        "model": model,
    })


@app.post("/api/frame")
def api_frame():
    """
    Process one webcam frame.
    Form fields: frame (JPEG file), mode = recognize | collect,
                 capture = "1" to save a sample (collect mode), label, session,
                 threshold (recognize mode, 0..1)
    """
    file = request.files.get("frame")
    if file is None:
        return jsonify({"error": "No frame received."}), 400
    data = np.frombuffer(file.read(), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode the image."}), 400
    if config.MIRROR_PREVIEW:
        frame = cv2.flip(frame, 1)      # same orientation as the terminal app

    mode = request.form.get("mode", "recognize")
    t0 = time.perf_counter()
    with state.lock:
        hand = state.get_detector().detect(frame)
        features = extract_features(hand)
        out = {"hand": features is not None, "landmarks": None}
        if hand is not None:
            out["landmarks"] = [[round(lm.x, 4), round(lm.y, 4)] for lm in hand.landmark]

        if mode == "collect" and request.form.get("capture") == "1":
            out["capture"] = _capture(features, request.form.get("label"), request.form.get("session"))
            out["counts"] = state.counts
        elif mode == "recognize":
            out["prediction"] = _predict(features, request.form.get("threshold"))
    out["server_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify(out)


def _capture(features, label, session):
    if state.dataset_error:
        return {"saved": False, "message": state.dataset_error.splitlines()[0]}
    if label not in config.GESTURE_LABELS:
        return {"saved": False, "message": "Choose a gesture first."}
    now = time.time()
    if now - state.last_capture < config.CAPTURE_COOLDOWN_SEC:
        return {"saved": False, "skipped": True}
    if features is None:
        return {"saved": False, "message": "No hand in view, so nothing was saved."}
    key = collect._feature_key(features)
    if key in state.seen:
        return {"saved": False, "message": "Duplicate sample skipped."}
    session = "".join(c for c in (session or "") if c.isalnum() or c in "-_") or "web_session"
    config.ensure_directories()
    collect._append_sample(label, session, features)
    state.seen.add(key)
    state.counts[label] += 1
    state.last_capture = now
    return {"saved": True, "label": label, "count": state.counts[label]}


def _predict(features, threshold):
    try:
        model, meta = state.get_model()
    except predict.ModelLoadError as e:
        return {"error": str(e).splitlines()[0]}
    try:
        state.smoother.threshold = min(max(float(threshold), 0.0), 1.0)
    except (TypeError, ValueError):
        pass
    if features is None:
        state.smoother.reset()
        return {"label": None}
    proba = model.predict_proba(features.reshape(1, -1))[0]
    best = int(np.argmax(proba))
    raw_label, raw_conf = model.classes_[best], float(proba[best])
    label, conf = state.smoother.update(raw_label, raw_conf)
    outputs = meta.get("label_to_output", config.LABEL_TO_OUTPUT)
    return {
        "label": label,
        "output": outputs.get(label, label) if label != config.UNKNOWN_TEXT else config.UNKNOWN_TEXT,
        "confidence": conf,
        "raw_label": raw_label,
        "raw_confidence": raw_conf,
        "probabilities": {c: float(p) for c, p in zip(model.classes_, proba)},
    }


@app.post("/api/train")
def api_train():
    buffer = io.StringIO()
    with state.lock, contextlib.redirect_stdout(buffer):
        try:
            metadata = train.train_model()
        except Exception as e:      # unexpected failure: report it instead of crashing
            print(f"[!] Training failed: {type(e).__name__}: {e}")
            metadata = None
    log = buffer.getvalue()
    if metadata is None:
        problems = [l.strip(" -[]!") for l in log.splitlines() if l.strip().startswith(("-", "[!]"))]
        return jsonify({"ok": False, "problems": problems or ["Training failed."], "log": log})
    state.model = None              # force reload of the new model
    return jsonify({"ok": True, "metadata": metadata, "log": log})


@app.get("/api/model")
def api_model():
    with state.lock:
        try:
            _, meta = state.get_model()
        except predict.ModelLoadError as e:
            return jsonify({"available": False, "message": str(e).splitlines()[0]})
    return jsonify({"available": True, "metadata": meta})


@app.get("/api/dataset")
def api_dataset():
    try:
        df, invalid = dataset_utils.load_dataset()
    except dataset_utils.DatasetError as e:
        return jsonify({"available": False, "message": str(e).splitlines()[0],
                        "backups": len(dataset_utils.list_backups())})
    sessions = {}
    if len(df):
        for (session, label), n in df.groupby(["session_id", "label"]).size().items():
            sessions.setdefault(session, {l: 0 for l in config.GESTURE_LABELS})[label] = int(n)
    return jsonify({
        "available": True,
        "total": int(len(df)),
        "counts": dataset_utils.class_counts(df),
        "invalid_count": len(invalid),
        "invalid": [{"line": ln, "reason": r} for ln, r in invalid[:20]],
        "sessions": sessions,
        "problems": dataset_utils.check_classes(df),
        "backups": len(dataset_utils.list_backups()),
    })


@app.post("/api/dataset/clear")
def api_dataset_clear():
    """JSON: {scope: all|label|session, value: label or session_id, delete_model: bool}"""
    body = request.get_json(silent=True) or {}
    with state.lock:
        try:
            result = dataset_utils.clear_dataset(body.get("scope", "all"), body.get("value"),
                                                 bool(body.get("delete_model")))
        except dataset_utils.DatasetError as e:
            return jsonify({"ok": False, "message": str(e)}), 400
        state.refresh_dataset()               # update counts + duplicate check
        if result["model_removed"]:
            state.model = None
    return jsonify({"ok": True, **result, "can_undo": bool(dataset_utils.list_backups())})


@app.post("/api/dataset/undo")
def api_dataset_undo():
    with state.lock:
        try:
            n = dataset_utils.restore_latest_backup()
        except dataset_utils.DatasetError as e:
            return jsonify({"ok": False, "message": str(e)}), 400
        state.refresh_dataset()
    return jsonify({"ok": True, "total": n})


# ---------------------------------------------------------------------------
# Editable sign list
# ---------------------------------------------------------------------------
class SignError(ValueError):
    pass


def _slug(name):
    """'Thank You!' -> 'thank_you'. Used once, as the sign's permanent label."""
    out = "".join(c.lower() if c.isascii() and c.isalnum() else "_" for c in name)
    out = "_".join(part for part in out.split("_") if part)
    return out or "sign"


def _clean_sign(body, editing=None):
    """Validate the add/edit form. Returns {name, output, words}."""
    name = " ".join(str(body.get("name", "")).split())
    output = " ".join(str(body.get("output", "")).split()).upper()
    words = body.get("words", [])
    if isinstance(words, str):
        words = words.replace("\n", ",").split(",")
    words = [" ".join(str(w).split()).lower() for w in words]
    words = list(dict.fromkeys(w for w in words if w))       # drop blanks and repeats

    if not name:
        raise SignError("Give the sign a name.")
    if len(name) > 40:
        raise SignError("Keep the name under 40 characters.")
    if not output:
        raise SignError("Enter the word SARA should say for this sign.")
    if len(output) > 40:
        raise SignError("Keep the spoken word under 40 characters.")
    if len(words) > 20 or any(len(w) > 40 for w in words):
        raise SignError("Use at most 20 trigger words, each under 40 characters.")

    others = [g for g in config.GESTURES if g["label"] != editing]
    if any(g["name"].lower() == name.lower() for g in others):
        raise SignError(f"There is already a sign called {name}.")
    for g in others:
        clash = sorted(set(words) & {w.lower() for w in g["words"]})
        if clash:
            raise SignError(f"“{clash[0]}” already shows the {g['name']} sign. Use a different word.")
    return {"name": name, "output": output, "words": words}


def _signs_changed():
    state.refresh_dataset()
    speech.rebuild_vocabulary()


@app.post("/api/gestures")
def api_gesture_add():
    """JSON: {name, output, words: [..] or "a, b"}"""
    body = request.get_json(silent=True) or {}
    with state.lock:
        try:
            if len(config.GESTURES) >= config.MAX_GESTURES:
                raise SignError(f"SARA holds up to {config.MAX_GESTURES} signs. Delete one first.")
            sign = _clean_sign(body)
        except SignError as e:
            return jsonify({"ok": False, "message": str(e)}), 400
        taken = set(config.GESTURE_LABELS) | {config.UNKNOWN_TEXT.lower()}
        label = base = _slug(sign["name"])
        n = 2
        while label in taken:
            label, n = f"{base}_{n}", n + 1
        config.save_gestures(config.GESTURES + [dict(sign, label=label)])
        _signs_changed()
    return jsonify({"ok": True, "label": label})


@app.put("/api/gestures/<label>")
def api_gesture_edit(label):
    body = request.get_json(silent=True) or {}
    with state.lock:
        if label not in config.GESTURE_LABELS:
            return jsonify({"ok": False, "message": "That sign no longer exists."}), 404
        try:
            sign = _clean_sign(body, editing=label)
        except SignError as e:
            return jsonify({"ok": False, "message": str(e)}), 400
        config.save_gestures([dict(g, **sign) if g["label"] == label else g for g in config.GESTURES])
        _signs_changed()
    return jsonify({"ok": True, "label": label})


@app.delete("/api/gestures/<label>")
def api_gesture_delete(label):
    """Removes the sign and its samples. The samples are backed up first."""
    with state.lock:
        if label not in config.GESTURE_LABELS:
            return jsonify({"ok": False, "message": "That sign no longer exists."}), 404
        if len(config.GESTURES) <= 1:
            return jsonify({"ok": False, "message": "Keep at least one sign."}), 400
        try:
            result = dataset_utils.clear_dataset("label", label)
        except dataset_utils.DatasetError as e:
            return jsonify({"ok": False, "message": str(e)}), 400
        config.save_gestures([g for g in config.GESTURES if g["label"] != label])
        _signs_changed()
        in_model = label in (state.metadata or {}).get("labels", [])
    return jsonify({"ok": True, "removed": result["removed"], "backup": result["backup"],
                    "needs_retrain": in_model})


# ---------------------------------------------------------------------------
# Speech → sign
# ---------------------------------------------------------------------------
@app.get("/api/speech/info")
def api_speech_info():
    vocab = [{"label": label, "output": config.LABEL_TO_OUTPUT[label],
              "name": config.LABEL_TO_NAME[label], "words": words}
             for label, words in config.SPEECH_WORDS.items() if words]
    return jsonify({"status": speech.model_status(), "languages": config.SPEECH_LANGUAGES,
                    "vocabulary": vocab, "shapes": speech.sign_shapes()})


@app.post("/api/speech/load")
def api_speech_load():
    try:
        speech.load_model()
    except speech.SpeechError as e:
        return jsonify({"ok": False, "message": str(e)}), 500
    return jsonify({"ok": True, "status": speech.model_status()})


@app.post("/api/speech")
def api_speech():
    """Form fields: audio (recorded clip, e.g. webm/ogg/wav), language (auto|en|ml)."""
    file = request.files.get("audio")
    if file is None:
        return jsonify({"error": "No audio received."}), 400
    language = request.form.get("language", "auto")
    if language not in config.SPEECH_LANGUAGES:
        language = "auto"
    suffix = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav"}.get(
        (file.mimetype or "").split(";")[0], ".webm")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        file.save(tmp.name)
        if os.path.getsize(tmp.name) < 1000:
            return jsonify({"error": "The recording was empty. Hold the button a little longer."}), 400
        t0 = time.perf_counter()
        try:
            text, lang, prob = speech.transcribe(tmp.name, language)
        except speech.SpeechError as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({
        "text": text,
        "language": lang,
        "language_probability": round(prob, 2),
        "tokens": speech.text_to_signs(text),
        "seconds": round(time.perf_counter() - t0, 2),
    })


@app.post("/api/text_to_sign")
def api_text_to_sign():
    text = (request.get_json(silent=True) or {}).get("text", "")
    return jsonify({"text": text, "tokens": speech.text_to_signs(text)})


@app.post("/api/reset")
def api_reset():
    state.smoother.reset()
    return jsonify({"ok": True})


if __name__ == "__main__":
    config.ensure_directories()
    print(f"\n  SARA running at  http://127.0.0.1:{PORT}  (app: http://127.0.0.1:{PORT}/app)\n  Press Ctrl-C to stop.\n")
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
