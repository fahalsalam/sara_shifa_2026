"""
speech.py - Speech → text → sign, fully offline.

1. transcribe(): turns recorded audio into text with faster-whisper (local).
2. text_to_signs(): splits the text into words and looks each one up in
   config.SPEECH_WORDS. Words without a sign are returned as "no sign" (or,
   for English words, as letters for future finger-spelling).
3. sign_shapes(): builds a hand pose for every gesture from YOUR recorded
   dataset (the average landmarks of each class), so the UI can draw the sign.

NOTE: the 5 signs are demonstration poses, not verified ISL. Real ISL needs a
proper sign dictionary and ISL grammar; word-by-word lookup is a simplification.
"""

import threading

import numpy as np

import config
import dataset_utils

_model = None
_model_lock = threading.Lock()
_status = {"state": "not_loaded", "message": ""}

# Punctuation to strip from word edges (ASCII + Indian danda + typographic).
_PUNCT = ".,!?;:\"'()[]{}<>«»“”‘’…-–—।॥"

def _clean(word):
    """Lower-case a word and strip punctuation from its edges."""
    return word.strip(_PUNCT).lower()


# phrase (tuple of cleaned words) -> label, built from config.SPEECH_WORDS.
# Single words are just 1-word phrases.
_PHRASE_TO_LABEL = {}
_MAX_PHRASE_WORDS = 1


def rebuild_vocabulary():
    """Rebuild the phrase lookup. Call after the sign list changes."""
    global _MAX_PHRASE_WORDS
    _PHRASE_TO_LABEL.clear()
    for label, entries in config.SPEECH_WORDS.items():
        for entry in entries:
            key = tuple(w for w in (_clean(x) for x in entry.split()) if w)
            if key and key not in _PHRASE_TO_LABEL:
                _PHRASE_TO_LABEL[key] = label
    _MAX_PHRASE_WORDS = max((len(k) for k in _PHRASE_TO_LABEL), default=1)


rebuild_vocabulary()


class SpeechError(RuntimeError):
    pass


def model_status():
    return dict(_status, model=config.WHISPER_MODEL)


def load_model():
    """Load (and on first use, download) the Whisper model. Safe to call repeatedly."""
    global _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            _status.update(state="error", message="faster-whisper is not installed. Run: pip install -r requirements.txt")
            raise SpeechError(_status["message"])
        _status.update(state="loading", message="Loading the speech model (first time: downloading ~480 MB)…")
        try:
            _model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                                  compute_type=config.WHISPER_COMPUTE_TYPE)
        except Exception as e:
            _status.update(state="error", message=f"Could not load the speech model: {e}")
            raise SpeechError(_status["message"])
        _status.update(state="ready", message="")
        return _model


def transcribe(audio_path, language="auto"):
    """Return (text, detected_language, language_probability)."""
    model = load_model()
    lang = None if language in (None, "", "auto") else language
    try:
        segments, info = model.transcribe(
            str(audio_path),
            language=lang,
            beam_size=5,
            vad_filter=True,          # ignore silence before/after speech
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
    except Exception as e:
        raise SpeechError(f"Could not understand the recording: {e}")
    return text, info.language, float(info.language_probability)


def text_to_signs(text):
    """
    Split text into words and map each to a sign.
    Returns a list of {"word", "type": "sign"|"spell"|"none", "label"?, "output"?, "letters"?}
    """
    words = [w.strip(_PUNCT) for w in (text or "").split()]
    words = [w for w in words if w]
    tokens = []
    i = 0
    while i < len(words):
        # Longest match first: try "good morning" before "good".
        match = None
        for n in range(min(_MAX_PHRASE_WORDS, len(words) - i), 0, -1):
            key = tuple(w.lower() for w in words[i:i + n])
            if key in _PHRASE_TO_LABEL:
                match = (n, _PHRASE_TO_LABEL[key])
                break
        if match:
            n, label = match
            tokens.append({"word": " ".join(words[i:i + n]), "type": "sign", "label": label,
                           "output": config.LABEL_TO_OUTPUT[label]})
            i += n
            continue
        word = words[i]
        i += 1
        if word.isascii() and word.isalpha():
            # No sign in our vocabulary: show the letters (finger-spelling placeholder)
            tokens.append({"word": word, "type": "spell", "letters": list(word.upper())})
        else:
            tokens.append({"word": word, "type": "none"})
    return tokens


def sign_shapes(samples_per_class=6):
    """
    Hand poses for drawing each sign, taken from the recorded dataset.
    For every gesture: the most typical real sample plus a few similar ones (used for a
    subtle "alive" animation). Points are wrist-relative and scale-normalized
    (the same 63 features the model uses), returned as [[x, y], ...] x 21.
    """
    try:
        df, _ = dataset_utils.load_dataset()
    except dataset_utils.DatasetError:
        return {}
    shapes = {}
    rng = np.random.default_rng(0)
    for label in config.GESTURE_LABELS:
        rows = df[df["label"] == label][config.FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        if len(rows) == 0:
            continue
        pts = rows.reshape(len(rows), config.NUM_LANDMARKS, 3)[:, :, :2]   # keep x, y
        # Use the MEDOID (the real sample closest to all others), not the average:
        # averaging left- and right-facing hands cancels the sideways spread and
        # produces a thin, unrealistic hand.
        flat = pts.reshape(len(pts), -1)
        dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2)
        medoid = pts[int(np.argmin(dists.sum(axis=1)))]
        # samples closest to the medoid drive the subtle "alive" animation
        order = np.argsort(np.linalg.norm(pts - medoid, axis=(1, 2)))
        pick = order[: max(1, min(samples_per_class, len(order)))]
        rng.shuffle(pick)
        shapes[label] = {
            "mean": np.round(medoid, 4).tolist(),      # key kept as "mean" for the UI
            "samples": [np.round(pts[i], 4).tolist() for i in pick],
            "n": int(len(rows)),
        }
    return shapes
