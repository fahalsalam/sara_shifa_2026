"""
config.py - Central configuration for the SARA AI Sign Language POC.

Change values here instead of editing the other modules.
Signs are added, edited and deleted in the web app's Collect tab (data/gestures.json).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all relative to this file, so the app works from any directory)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = MODELS_DIR / "sara_model.pkl"
METADATA_PATH = MODELS_DIR / "sara_model_metadata.json"
TRAINING_LOG_PATH = LOGS_DIR / "training.log"
CONFUSION_MATRIX_PNG = LOGS_DIR / "confusion_matrix.png"
DATASET_CHART_PNG = LOGS_DIR / "dataset_stats.png"
BACKUP_DIR = DATA_DIR / "backups"       # copies saved before the dataset is cleared


def ensure_directories():
    """Create data/, models/ and logs/ if they do not exist yet."""
    for folder in (DATA_DIR, MODELS_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Gestures (signs)
# ---------------------------------------------------------------------------
# The sign list is EDITABLE: it lives in data/gestures.json and is managed from
# the web app's Collect tab (add, edit, delete). The list below is only the
# starting set, written to that file the first time the app runs.
#
# NOTE: these are DEMONSTRATION hand poses, NOT verified Indian Sign Language.
# Each sign has:
#   label   - internal class name stored in dataset.csv (never changes)
#   name    - human-readable pose name
#   output  - text shown and spoken when the sign is recognised
#   words   - spoken words/phrases (English, Malayalam script, Manglish) that
#             show this sign on the Speak tab. Longest phrase wins, so
#             "good morning" becomes GOOD MORNING, not GOOD + "morning".
#   key     - keyboard shortcut "1".."9", assigned by position (blank after 9)
GESTURES_PATH = DATA_DIR / "gestures.json"
MAX_GESTURES = 30

DEFAULT_GESTURES = [
    {"label": "open_palm",    "name": "Open Palm",    "output": "HELLO",
     "words": ["hello", "hi", "hey", "namaskaram", "namaskar", "നമസ്കാരം", "ഹലോ", "ഹായ്"]},
    {"label": "closed_fist",  "name": "Closed Fist",  "output": "YES",
     "words": ["yes", "yeah", "yep", "athe", "ate", "uvvu", "അതെ", "ഉവ്വ്", "ശരി", "shari"]},
    {"label": "thumbs_up",    "name": "Thumbs Up",    "output": "GOOD",
     "words": ["good", "great", "nice", "nallathu", "nallath", "kollam", "നല്ലത്", "നല്ല", "കൊള്ളാം", "നന്നായി"]},
    {"label": "victory",      "name": "Victory Sign", "output": "PEACE",
     "words": ["peace", "samadhanam", "സമാധാനം"]},
    {"label": "thumbs_down",  "name": "Thumbs Down",  "output": "NO",
     "words": ["no", "nope", "not", "alla", "illa", "venda", "അല്ല", "ഇല്ല", "വേണ്ട"]},
    # Real ISL "good morning" is a moving sign; this POC uses ONE still pose for it.
    {"label": "good_morning", "name": "Good Morning", "output": "GOOD MORNING",
     "words": ["good morning", "morning", "suprabhatham", "suprabhatam", "സുപ്രഭാതം", "ഗുഡ് മോർണിംഗ്"]},
]

# Live lookups. They are filled by set_gestures() and updated IN PLACE, so every
# module that reads config.GESTURES etc. sees changes made while the app runs.
GESTURES = []
GESTURE_LABELS = []
LABEL_TO_OUTPUT = {}
LABEL_TO_NAME = {}
KEY_TO_LABEL = {}
SPEECH_WORDS = {}


def set_gestures(gestures):
    """Replace the live sign list (in memory only; see save_gestures)."""
    clean = []
    for i, g in enumerate(gestures):
        clean.append({
            "key": str(i + 1) if i < 9 else "",
            "label": g["label"],
            "name": g["name"],
            "output": g["output"],
            "words": list(g.get("words", [])),
        })
    GESTURES[:] = clean
    GESTURE_LABELS[:] = [g["label"] for g in clean]
    for lookup, field in ((LABEL_TO_OUTPUT, "output"), (LABEL_TO_NAME, "name"), (SPEECH_WORDS, "words")):
        lookup.clear()
        lookup.update({g["label"]: g[field] for g in clean})
    KEY_TO_LABEL.clear()
    KEY_TO_LABEL.update({g["key"]: g["label"] for g in clean if g["key"]})


def save_gestures(gestures):
    """Write the sign list to data/gestures.json and make it live."""
    import json
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stored = [{k: g[k] for k in ("label", "name", "output")} | {"words": list(g.get("words", []))}
              for g in gestures]
    tmp = GESTURES_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"gestures": stored}, f, ensure_ascii=False, indent=2)
    tmp.replace(GESTURES_PATH)
    set_gestures(stored)


def load_gestures():
    """Read data/gestures.json (creating it from DEFAULT_GESTURES the first time)."""
    import json
    if GESTURES_PATH.exists():
        try:
            with open(GESTURES_PATH, encoding="utf-8") as f:
                stored = json.load(f)["gestures"]
            set_gestures(stored)
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"[!] Could not read {GESTURES_PATH} ({e}). Using the built-in signs.")
            set_gestures(DEFAULT_GESTURES)
            return
    save_gestures(DEFAULT_GESTURES)


load_gestures()

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3          # x, y, z for each landmark = 63
FEATURE_COLUMNS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]
# Extra (non-feature) columns stored with each sample. session_id lets us later
# evaluate on separate people / recording sessions instead of a random split.
META_COLUMNS = ["label", "session_id", "timestamp"]
CSV_COLUMNS = META_COLUMNS + FEATURE_COLUMNS

# ---------------------------------------------------------------------------
# Camera / MediaPipe
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0                 # try 1 or 2 if you have several cameras
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
MIRROR_PREVIEW = True            # flip horizontally so it feels like a mirror
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
RECOMMENDED_SAMPLES_PER_CLASS = 100   # suggested target shown in the UI
CAPTURE_COOLDOWN_SEC = 0.15           # min time between saved samples (holding SPACE)
DUPLICATE_DECIMALS = 4                # features rounded to this before duplicate check

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
MIN_SAMPLES_PER_CLASS = 20            # training refuses to run below this
TEST_SIZE = 0.2                       # 20% of data held out for testing
RANDOM_STATE = 42
N_ESTIMATORS = 200                    # number of trees in the Random Forest

# ---------------------------------------------------------------------------
# Speech → sign (web app "Speak" tab)
# ---------------------------------------------------------------------------
# Offline speech recognition with faster-whisper. The model downloads once
# (~480 MB for "small") into ~/.cache/huggingface, then runs fully offline.
# "base" is faster but weak at Malayalam; "medium" is better but much slower.
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
SPEECH_LANGUAGES = {"auto": "Detect automatically", "en": "English", "ml": "Malayalam"}

# ---------------------------------------------------------------------------
# Live prediction
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.60           # below this -> UNKNOWN
SMOOTHING_WINDOW = 10                 # number of recent frames used for majority vote
MIN_VOTE_RATIO = 0.6                  # winning label must hold >= 60% of the window
UNKNOWN_TEXT = "UNKNOWN"
