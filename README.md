# SARA – AI Sign Language Recognition POC

A small proof of concept for **SARA**, the Smart AI-Based Universal Communication and Accessibility System.
It checks whether hand gestures can be recognized from a webcam using:

**Webcam (OpenCV) → 21 hand landmarks (MediaPipe) → 63 normalized features → Random Forest (scikit-learn) → text**

Everything runs locally. It uses no cloud services, external APIs, TensorFlow or PyTorch.

> ⚠️ The five gestures are **demonstration hand poses**, not verified Indian Sign Language (ISL) signs.
> Labels are configurable in `config.py` so real ISL signs can be added later.

| Key | Gesture      | Output |
|-----|--------------|--------|
| 1   | Open Palm    | HELLO  |
| 2   | Closed Fist  | YES    |
| 3   | Thumbs Up    | GOOD   |
| 4   | Victory Sign | PEACE  |
| 5   | Thumbs Down  | NO     |
| 6   | Good Morning | GOOD MORNING |

---

## Project structure

```
SARA/
├── main.py            # terminal menu (entry point)
├── web_app.py         # local web interface (Flask), http://127.0.0.1:5050
├── speech.py          # offline speech recognition (Whisper) + word → sign lookup
├── web/               # index.html, style.css, app.js for the web interface
├── collect.py         # webcam dataset collection
├── train.py           # Random Forest training + evaluation
├── predict.py         # live webcam recognition
├── hand_utils.py      # MediaPipe detection, feature extraction, drawing
├── dataset_utils.py   # CSV loading/validation + dataset statistics
├── config.py          # all settings and the gesture list
├── requirements.txt
├── data/dataset.csv          # created when you collect samples
├── models/sara_model.pkl     # created by training (model + metadata)
├── models/sara_model_metadata.json
└── logs/training.log         # plus confusion_matrix.png / dataset_stats.png
```

The `data/`, `models/` and `logs/` folders are created automatically.

---

## Installation

**Requirements:** Python **3.11** and a webcam.

### Python and MediaPipe compatibility

- This POC uses `mediapipe==0.10.21`, a version that still includes the simple `mp.solutions.hands` API with the hand model bundled. Nothing extra needs downloading.
- 0.10.21 provides wheels for Python 3.9–3.12 on Windows, macOS (universal2) and Linux x86_64.
- Newer MediaPipe releases (0.10.30+ and 1.x) are moving to the "Tasks" API, which needs a separately downloaded `.task` model file. For that reason the version is pinned.
- MediaPipe 0.10.21 needs **NumPy 1.x**, and it installs **`opencv-contrib-python`**. Do **not** also install `opencv-python`: two OpenCV packages in one environment break `import cv2`.

### Steps

Create the virtual environment (use your Python 3.11 interpreter):

```bash
python -m venv venv          # or: python3.11 -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

**macOS:** the first time the webcam opens, macOS asks for camera permission for your terminal (Terminal, iTerm, VS Code…).
If you click "Don't Allow", turn it on under *System Settings → Privacy & Security → Camera*, then restart the terminal.

> `pip check` may report "mediapipe 0.10.21 is not supported on this platform" on Apple Silicon.
> That is a harmless metadata quirk. The wheel is universal2 and contains native arm64 code.

---

## Web interface (recommended)

```bash
python web_app.py
```

Then open **http://127.0.0.1:5050** in Chrome, Safari or Edge. That is the landing page; **Open SARA** (or http://127.0.0.1:5050/app) opens the app, and a tab can be opened directly, e.g. `/app#speak`. In the app, click **Turn on camera** (allow camera access when asked).

The landing page's photos are in `web/img/`. They are free-licence photos from Unsplash (credited in the page footer) plus two screenshots of the app (`app-speak.jpg`, `app-train.jpg`). Retake the screenshots if the app's look changes.

| Tab | What it does |
|---|---|
| **Recognize** | Live caption of the recognized word, a probability bar for every gesture, a confidence slider, and a conversation strip with optional read-aloud. |
| **Speak** | Speech → sign. Hold the button (or Space) and say something in English or Malayalam. The words are recognized offline and each one is shown as an animated hand sign. You can also type a sentence. |
| **Collect** | Enter a session name, pick a gesture (click it or press `1`–`6`), then hold **Record** or **Space**. A coloured flash confirms each saved sample. |
| **Train** | Shows whether every gesture has enough samples, then trains with one click. Shows accuracy, precision, recall, F1, per-gesture scores, a confusion matrix and the per-session results. |
| **Dataset** | Samples per gesture, per session, and any invalid rows. |

How it works: the browser shows the webcam and sends small JPEG frames to the local Python server. The server runs **the same** MediaPipe, feature and Random Forest code as the terminal app, so data and models are shared between the two.
The server listens only on `127.0.0.1`, so video never leaves your computer.
Fonts load from Google Fonts when you are online. Offline, the page uses system fonts.

Don't run the web app and the terminal collection/prediction windows at the same time: both need the camera.

### Speak tab (speech → sign)

1. The first time you open **Speak**, the Whisper "small" speech model (~480 MB) downloads once into `~/.cache/huggingface`. After that, recognition runs offline and takes about 1 s per clip.
2. Hold **Hold to speak** (or `Space`), speak, then let go. Allow microphone access when the browser asks.
3. Each word in `SPEECH_WORDS` (`config.py`) is shown as its hand sign. The sign is drawn from the average of your own recorded samples, so it reflects how you recorded it.
4. Other English words are spelled letter by letter. Real finger-spelling handshapes are not added yet. Other non-English words are shown as "no sign".

Supported words include English, Malayalam script and Manglish, for example `hello / namaskaram / നമസ്കാരം` → HELLO, `no / alla / അല്ല` → NO. Add more in `SPEECH_WORDS`.
Choose English or Malayalam in the language menu for better accuracy than "Detect automatically". Whisper's Malayalam accuracy is moderate, and very short single words (like "no") are sometimes misheard.

---

## Using the terminal app

```
1. Collect Gesture Dataset
2. Train AI Model
3. Test Live Gesture Recognition
4. View Dataset Statistics
5. Clear Dataset
6. Exit
```

Each module can also run on its own: `python collect.py`, `python train.py`, `python predict.py`.

### 1. Dataset collection

1. Choose option **1** and enter a session name, such as your name. Press Enter to use an automatic timestamp.
   The session name is stored with every sample, so later you can evaluate on *different people or sessions*.
2. A webcam window opens. **Click it** so it receives your key presses.
3. Press a number key to select a gesture, show that pose, and press **SPACE** to save a sample.
   Holding SPACE saves continuously, one sample every 0.15 s. Move your hand around a little while doing this: closer and farther, slight rotations, different positions in the frame.
4. Repeat for all five gestures. **Aim for 100–200 samples per gesture.** Training needs at least 20 per gesture.
5. Press **Q** to finish.

| Key      | Action                                            |
|----------|---------------------------------------------------|
| `1`–`6`  | Select gesture label                              |
| `SPACE`  | Capture one sample (hold to repeat)               |
| `Q`/`ESC`| Quit collection                                   |

Built-in safeguards:
- If no hand is visible, nothing is saved and you see "No hand detected – sample NOT saved".
- Duplicate samples (identical after rounding to 4 decimals) are skipped.
- New samples are **appended**, so you can run collection again at any time without losing data.

**Tips:** use the same hand (left or right) that you plan to test with, use good lighting, and keep the whole hand in view.

### 2. Model training

Choose option **2**. The script:
1. Loads `data/dataset.csv` and skips invalid rows.
2. Checks that all five gestures exist and that each has at least `MIN_SAMPLES_PER_CLASS` (20) samples.
3. Splits the data with a **stratified** 80/20 train/test split.
4. Trains a `RandomForestClassifier` with 200 trees.
5. Prints accuracy, macro precision/recall/F1, a classification report and a confusion matrix.
6. If the data has **two or more sessions**, also runs a **leave-one-session-out** evaluation: it trains on the other sessions and tests on the held-out one.
7. Retrains on all data and saves `models/sara_model.pkl` (model plus metadata), `models/sara_model_metadata.json`, `logs/confusion_matrix.png`, and appends the results to `logs/training.log`.

> **Read the accuracy carefully.** Samples recorded in one session (same person, same light, nearly identical frames) are very similar.
> A random split puts near-copies of training samples into the test set, so the reported accuracy **usually overestimates real-world performance**.
> The leave-one-session-out numbers, measured on a different person or day, are more realistic. Collect several sessions to get them.

### 3. Live prediction

Choose option **3** and show a gesture. On screen you see:
- **The recognized output** (HELLO, YES, …), or **UNKNOWN**
- **Confidence**: the average model probability for the displayed label
- **Raw**: the model's prediction for the current frame, before smoothing
- **FPS**

| Key      | Action |
|----------|--------|
| `Q`/`ESC`| Quit   |

How the displayed result is stabilized (settings in `config.py`):
- A frame whose top probability is below `CONFIDENCE_THRESHOLD` (default 0.60) counts as UNKNOWN.
- The displayed label is the majority vote over the last `SMOOTHING_WINDOW` (10) frames. It must win at least `MIN_VOTE_RATIO` (60%) of the window, otherwise UNKNOWN is shown.

> The threshold is only a **basic** rejection mechanism. A Random Forest can still be confident about hand poses it was never trained on, and it will map them to one of the five known gestures.

### 5. Clear dataset

Choose option **5**, or use the **Clear data** card at the bottom of the web app's **Dataset** tab. You can clear:
- all samples,
- one gesture (to re-record it), or
- one recording session.

You can also delete the trained model at the same time. You must confirm first, and a backup copy of `dataset.csv` is always saved in `data/backups/`.
To undo, click **Undo last clear** in the web app, or choose option 5 and type `u` in the terminal menu. Undo restores samples only, not a deleted model; train again to get a model.

### 4. Dataset statistics

Choose option **4** to see the total number of samples, samples per gesture, invalid records (with line numbers), the sessions, and whether every class has enough samples.
You can also save a bar chart to `logs/dataset_stats.png`.

---

## Configuration (`config.py`)

- `GESTURES`: add, rename or replace gestures. Each entry has a key, a CSV label, a name and an output text. Changing a `label` means re-collecting that gesture. Changing only `output` does not.
- `CAMERA_INDEX`: try 1 or 2 if the wrong camera opens.
- `CONFIDENCE_THRESHOLD`, `SMOOTHING_WINDOW`, `MIN_VOTE_RATIO`: live prediction behaviour.
- `MIN_SAMPLES_PER_CLASS`, `TEST_SIZE`, `N_ESTIMATORS`: training.

## Features (how a hand becomes 63 numbers)

1. MediaPipe returns 21 landmarks, each with x, y, z.
2. **Translation:** the wrist (landmark 0) is subtracted from every point, so position in the frame does not matter.
3. **Scale:** every point is divided by the largest wrist-to-landmark distance, so distance from the camera matters much less.
4. The result is flattened to 63 values: `x0,y0,z0 … x20,y20,z20`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open webcam` | Close other apps using the camera, grant camera permission (macOS), or change `CAMERA_INDEX`. |
| Keys do nothing | Click the webcam window first so it has keyboard focus. |
| `Dataset header does not match` | The CSV is from an older format. Rename or delete it and collect again. |
| `Trained model not found` | Run option 2 first. |
| `Could not load model` | The file is corrupted or comes from another scikit-learn version. Retrain. |
| `module 'cv2' has no attribute ...` | Both opencv-python and opencv-contrib-python are installed. Run `pip uninstall opencv-python opencv-contrib-python`, then `pip install -r requirements.txt`. |

## Known limitations

- Static poses only. Recognizing signs that involve movement needs sequence models, for example over landmark sequences.
- One hand only, and no left/right normalization. A model trained on right-hand samples may do poorly on a left hand.
- Features depend on hand orientation: rotating the hand changes them. Collect varied samples.
- Accuracy from a single-session random split is optimistic (see above).
- Unknown poses can still be classified as a known gesture with high confidence.
- Performance depends on lighting, camera quality and MediaPipe's detection quality.
- Landmark x/y are fractions of the frame's width and height, so features depend on the camera's aspect ratio. Collect and predict with the same camera setup (the web app uses 4:3).
- Speech → sign is word-by-word lookup into 5 demo poses. Real ISL needs a verified sign dictionary (videos or an avatar), finger-spelling, and ISL grammar, which uses a different word order from spoken English or Malayalam.

## Adding your own signs

Signs are managed in the web app, on the **Collect** tab:

- **Add a sign** asks for a name, the word SARA says, and the spoken words that show the sign on the Speak tab.
- The pencil beside a sign edits or deletes it. Deleting also removes its samples (a backup is saved in `data/backups/`).
- A sign needs 20+ samples before it is trained. Until then training leaves it out and trains the rest.
- The list is stored in `data/gestures.json` (up to 30 signs). Keys 1–9 select the first nine.
