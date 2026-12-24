"""
dataset_utils.py - Load, validate and summarise data/dataset.csv.

Shared by collect.py, train.py and the "View Dataset Statistics" menu option.
"""

import csv
import math
from collections import Counter

import numpy as np
import pandas as pd

import config


class DatasetError(RuntimeError):
    """Raised when the dataset is missing, empty or unusable."""


def load_dataset(path=config.DATASET_PATH):
    """
    Read the CSV row by row and keep only valid records.

    A record is invalid if it has the wrong number of columns, an unknown
    label, or a feature that is missing / not a finite number.

    Returns (DataFrame of valid rows, list of (line_number, reason) for invalid rows).
    Raises DatasetError if the file is missing, has a wrong header or is empty.
    """
    if not path.exists():
        raise DatasetError(
            f"Dataset not found: {path}\nCollect samples first (menu option 1)."
        )

    valid_rows, invalid = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise DatasetError(f"Dataset file is empty: {path}")
        if header != config.CSV_COLUMNS:
            raise DatasetError(
                "Dataset header does not match the expected format "
                f"({len(config.CSV_COLUMNS)} columns: label, session_id, timestamp, x0..z20).\n"
                "Rename or delete the old file and collect again."
            )

        known_labels = set(config.GESTURE_LABELS)
        n_meta = len(config.META_COLUMNS)
        for line_no, row in enumerate(reader, start=2):
            if not row:                       # blank line - ignore silently
                continue
            if len(row) != len(config.CSV_COLUMNS):
                invalid.append((line_no, f"expected {len(config.CSV_COLUMNS)} columns, got {len(row)}"))
                continue
            label = row[0].strip()
            if label not in known_labels:
                invalid.append((line_no, f"unknown label '{label}'"))
                continue
            try:
                feats = [float(v) for v in row[n_meta:]]
            except ValueError:
                invalid.append((line_no, "non-numeric feature value"))
                continue
            if not all(math.isfinite(v) for v in feats):
                invalid.append((line_no, "NaN or infinite feature value"))
                continue
            valid_rows.append([label, row[1], row[2]] + feats)

    df = pd.DataFrame(valid_rows, columns=config.CSV_COLUMNS)
    return df, invalid


def features_and_labels(df):
    """Split a dataset DataFrame into X (n, 63) float array and y label array."""
    X = df[config.FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    return X, y


def class_counts(df):
    """Return {label: count} for every configured gesture (0 if missing)."""
    counts = Counter(df["label"]) if len(df) else Counter()
    return {label: counts.get(label, 0) for label in config.GESTURE_LABELS}


def trainable_labels(df, min_samples=config.MIN_SAMPLES_PER_CLASS):
    """Signs with enough samples to be trained, in configured order."""
    return [label for label, n in class_counts(df).items() if n >= min_samples]


def skipped_labels(df, min_samples=config.MIN_SAMPLES_PER_CLASS):
    """Signs that training will leave out because they have too few samples."""
    return [label for label, n in class_counts(df).items() if n < min_samples]


def check_classes(df, min_samples=config.MIN_SAMPLES_PER_CLASS):
    """
    Return a list of human-readable problems (empty list = dataset is OK to train).
    Training needs at least two signs with enough samples. Signs below the
    minimum are not a problem: they are left out (see skipped_labels).
    """
    problems = []
    if len(df) == 0:
        problems.append("Dataset contains no valid samples.")
        return problems
    ready = trainable_labels(df, min_samples)
    if len(ready) < 2:
        problems.append(f"Need at least 2 signs with {min_samples}+ samples each; "
                        f"{len(ready)} sign(s) are ready.")
        for label, n in class_counts(df).items():
            if n < min_samples:
                problems.append(f"{config.LABEL_TO_NAME[label]}: {n} of {min_samples} samples.")
    return problems


def clear_dataset(scope="all", value=None, delete_model=False):
    """
    Remove samples from dataset.csv. A backup copy is ALWAYS saved first in
    data/backups/, so the change can be undone with restore_latest_backup().

    scope: "all"     - remove every sample
           "label"   - remove samples of one gesture (value = label, e.g. "victory")
           "session" - remove samples of one recording session (value = session_id)
    delete_model: also move the trained model into models/backups/.

    Returns {"removed": n, "remaining": n, "backup": path or None, "model_removed": bool}.
    """
    import shutil
    from datetime import datetime

    if scope not in ("all", "label", "session"):
        raise DatasetError(f"Unknown clear option: {scope}")
    if scope == "label" and value not in config.GESTURE_LABELS:
        raise DatasetError(f"Unknown gesture: {value}")
    if scope == "session" and not value:
        raise DatasetError("Choose a session to clear.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")   # %f: unique even within one second
    result = {"removed": 0, "remaining": 0, "backup": None, "model_removed": False}

    if config.DATASET_PATH.exists():
        with open(config.DATASET_PATH, newline="") as f:
            rows = list(csv.reader(f))
        header, body = (rows[0], rows[1:]) if rows else (config.CSV_COLUMNS, [])
        body = [r for r in body if r]                     # drop blank lines

        if scope == "all":
            keep = []
        else:
            col = 0 if scope == "label" else 1           # label / session_id column
            keep = [r for r in body if not (len(r) > col and r[col].strip() == value)]
        result["removed"] = len(body) - len(keep)
        result["remaining"] = len(keep)

        if result["removed"]:
            config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            backup = config.BACKUP_DIR / f"dataset_{stamp}.csv"
            shutil.copy2(config.DATASET_PATH, backup)
            result["backup"] = str(backup)
            with open(config.DATASET_PATH, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(keep)

    if delete_model:
        model_backup_dir = config.MODELS_DIR / "backups"
        for path in (config.MODEL_PATH, config.METADATA_PATH):
            if path.exists():
                model_backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), model_backup_dir / f"{path.stem}_{stamp}{path.suffix}")
                result["model_removed"] = True
    return result


def list_backups():
    """Dataset backups, newest first."""
    if not config.BACKUP_DIR.exists():
        return []
    return sorted(config.BACKUP_DIR.glob("dataset_*.csv"), reverse=True)


def restore_latest_backup():
    """
    Undo the most recent clear: put the newest backup back as dataset.csv.
    The current dataset is kept as a backup too, so nothing is lost.
    Returns the number of valid samples after restoring.
    """
    import shutil
    from datetime import datetime

    backups = list_backups()
    if not backups:
        raise DatasetError("There is no backup to restore.")
    latest = backups[0]
    if config.DATASET_PATH.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")   # %f: unique even within one second
        shutil.copy2(config.DATASET_PATH, config.BACKUP_DIR / f"before_restore_{stamp}.csv")
    shutil.move(str(latest), config.DATASET_PATH)
    df, _ = load_dataset()
    return len(df)


def show_statistics(save_chart=False):
    """Print dataset statistics; optionally save a bar chart PNG."""
    try:
        df, invalid = load_dataset()
    except DatasetError as e:
        print(f"\n[!] {e}")
        return

    counts = class_counts(df)
    print("\n=========== DATASET STATISTICS ===========")
    print(f"File            : {config.DATASET_PATH}")
    print(f"Valid samples   : {len(df)}")
    print(f"Invalid records : {len(invalid)}")
    for line_no, reason in invalid[:10]:
        print(f"    line {line_no}: {reason}")
    if len(invalid) > 10:
        print(f"    ... and {len(invalid) - 10} more")
    if len(df):
        sessions = df["session_id"].nunique()
        print(f"Sessions        : {sessions} ({', '.join(sorted(df['session_id'].unique()))})")

    print("\nSamples per gesture:")
    for label, n in counts.items():
        g = next(g for g in config.GESTURES if g["label"] == label)
        bar = "#" * min(50, n // 4)
        flag = "OK " if n >= config.MIN_SAMPLES_PER_CLASS else "LOW"
        print(f"  [{g['key']}] {g['name']:<13} -> {g['output']:<6} {n:>5}  {flag} {bar}")

    problems = check_classes(df)
    print()
    if problems:
        print(f"[!] Not ready for training (minimum {config.MIN_SAMPLES_PER_CLASS} per class):")
        for p in problems:
            print(f"    - {p}")
    else:
        print(f"[OK] All {len(counts)} gesture classes have >= {config.MIN_SAMPLES_PER_CLASS} samples.")
        low = [config.LABEL_TO_NAME[l] for l, n in counts.items() if n < config.RECOMMENDED_SAMPLES_PER_CLASS]
        if low:
            print(f"     Recommended: {config.RECOMMENDED_SAMPLES_PER_CLASS}+ per class "
                  f"(still below for: {', '.join(low)}).")
    print("==========================================")

    if save_chart:
        _save_bar_chart(counts)


def _save_bar_chart(counts):
    try:
        import matplotlib
        matplotlib.use("Agg")              # no window needed, just save a file
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib is not installed - skipping chart.")
        return
    names = [config.LABEL_TO_NAME[l] for l in counts]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, list(counts.values()), color="#3b7dd8")
    ax.axhline(config.MIN_SAMPLES_PER_CLASS, color="red", linestyle="--", label="minimum")
    ax.set_ylabel("Samples")
    ax.set_title("SARA dataset - samples per gesture")
    ax.legend()
    fig.tight_layout()
    config.ensure_directories()
    fig.savefig(config.DATASET_CHART_PNG, dpi=100)
    plt.close(fig)
    print(f"Chart saved to {config.DATASET_CHART_PNG}")
