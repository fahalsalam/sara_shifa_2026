"""
train.py - Train a Random Forest gesture classifier on data/dataset.csv.

IMPORTANT ABOUT THE REPORTED ACCURACY
-------------------------------------
The main evaluation uses a random, stratified train/test split. When all
samples come from the same person and recording session, neighbouring
frames are almost identical, so the test set is very similar to the
training set. This usually OVERESTIMATES real-world accuracy.

For a more honest estimate, collect data in several sessions (different
people, lighting, days). When the dataset contains 2+ session_ids, this
script additionally runs a "leave-one-session-out" evaluation: it trains on
all other sessions and tests on the held-out one.
"""

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

import config
from dataset_utils import (DatasetError, check_classes, class_counts, features_and_labels, load_dataset,
                           skipped_labels, trainable_labels)


def _get_logger():
    config.ensure_directories()
    logger = logging.getLogger("sara.train")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(config.TRAINING_LOG_PATH, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s"))
        logger.addHandler(fh)
    return logger


def _new_model():
    return RandomForestClassifier(
        n_estimators=config.N_ESTIMATORS,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def _format_confusion_matrix(cm, labels):
    width = max(len(l) for l in labels) + 2
    lines = ["(rows = true label, columns = predicted label)",
             " " * width + "".join(f"{l[:10]:>12}" for l in labels)]
    for label, row in zip(labels, cm):
        lines.append(f"{label:<{width}}" + "".join(f"{v:>12}" for v in row))
    return "\n".join(lines)


def _save_confusion_png(cm, labels):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion matrix (random split test set)")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_MATRIX_PNG, dpi=100)
    plt.close(fig)
    return config.CONFUSION_MATRIX_PNG


def leave_one_session_out(df):
    """
    Train on all sessions except one, test on that one. Repeat for every session.
    Returns a list of dicts with per-session accuracy (only for sessions where the
    remaining training data still contains every gesture class).
    """
    results = []
    labels = sorted(df["label"].unique())
    for session in sorted(df["session_id"].unique()):
        train_df = df[df["session_id"] != session]
        test_df = df[df["session_id"] == session]
        if set(train_df["label"]) != set(labels):
            results.append({"session": session, "n_test": len(test_df), "accuracy": None,
                            "note": "skipped - other sessions do not cover all gestures"})
            continue
        X_tr, y_tr = features_and_labels(train_df)
        X_te, y_te = features_and_labels(test_df)
        model = _new_model().fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        results.append({"session": session, "n_test": len(test_df), "accuracy": float(acc), "note": ""})
    return results


def train_model():
    """Full training pipeline. Returns the metadata dict, or None on failure."""
    logger = _get_logger()
    print("\n=========== TRAINING ===========")

    # 1. Load and validate the dataset ---------------------------------------
    try:
        df, invalid = load_dataset()
    except DatasetError as e:
        print(f"[!] {e}")
        logger.error(str(e))
        return None

    if invalid:
        print(f"[!] Skipping {len(invalid)} invalid record(s) (see 'View Dataset Statistics').")
    problems = check_classes(df)
    if problems:
        print("[!] Cannot train yet:")
        for p in problems:
            print(f"    - {p}")
        logger.error("Training aborted: " + "; ".join(problems))
        return None

    # Signs without enough samples yet are left out, so a newly added sign
    # does not block training of the others.
    labels = trainable_labels(df)
    skipped = skipped_labels(df)
    if skipped:
        print("Left out (not enough samples yet): "
              + ", ".join(f"{config.LABEL_TO_NAME[l]} ({class_counts(df)[l]})" for l in skipped))
    df = df[df["label"].isin(labels)].reset_index(drop=True)
    counts = {l: n for l, n in class_counts(df).items() if l in labels}
    print(f"Samples: {len(df)}  |  " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    # 2. Stratified random split ---------------------------------------------
    X, y = features_and_labels(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  (stratified random split)")

    # 3. Train ------------------------------------------------------------------
    print(f"Training RandomForestClassifier with {config.N_ESTIMATORS} trees ...")
    model = _new_model().fit(X_train, y_train)

    # 4. Evaluate ----------------------------------------------------------------
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=labels,
                                                       average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0, digits=3)
    report_dict = classification_report(y_test, y_pred, labels=labels, zero_division=0, output_dict=True)
    per_class = {l: {k: float(report_dict[l][k]) for k in ("precision", "recall", "f1-score", "support")}
                 for l in labels}
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\n--- Evaluation on held-out test set (random split) ---")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Precision (macro) : {prec:.4f}")
    print(f"Recall (macro)    : {rec:.4f}")
    print(f"F1-score (macro)  : {f1:.4f}")
    print("\nClassification report:\n" + report)
    print("Confusion matrix:\n" + _format_confusion_matrix(cm, labels))
    print("\nNOTE: samples from the same recording session are very similar, so a random\n"
          "split usually OVERESTIMATES real-world accuracy. Test live and with other people.")

    # 5. Optional session-based evaluation ------------------------------------
    sessions = sorted(df["session_id"].unique())
    loso = None
    if len(sessions) >= 2:
        print(f"\n--- Leave-one-session-out evaluation ({len(sessions)} sessions) ---")
        loso = leave_one_session_out(df)
        for r in loso:
            if r["accuracy"] is None:
                print(f"  {r['session']:<28} n={r['n_test']:<5} {r['note']}")
            else:
                print(f"  {r['session']:<28} n={r['n_test']:<5} accuracy={r['accuracy']:.4f}")
    else:
        print("\n(Only one recording session found - collect another session, ideally with a\n"
              " different person, to enable leave-one-session-out evaluation.)")

    # 6. Retrain on ALL data for the final model, then save ------------------
    # The metrics above describe the held-out evaluation; the saved model uses every sample.
    final_model = _new_model().fit(X, y)
    metadata = {
        "model_type": "RandomForestClassifier",
        "n_estimators": config.N_ESTIMATORS,
        "feature_count": int(X.shape[1]),
        "labels": labels,
        "label_to_output": {l: config.LABEL_TO_OUTPUT[l] for l in labels},
        "label_to_name": {l: config.LABEL_TO_NAME[l] for l in labels},
        "skipped_labels": skipped,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples": int(len(df)),
        "class_counts": counts,
        "sessions": sessions,
        "evaluation": {
            "method": f"stratified random split, test_size={config.TEST_SIZE}",
            "n_test": int(len(X_test)),
            "accuracy": float(acc),
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "leave_one_session_out": loso,
        },
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump({"model": final_model, "metadata": metadata}, config.MODEL_PATH)
    with open(config.METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    png = _save_confusion_png(cm, labels)

    print(f"\nModel saved    : {config.MODEL_PATH}")
    print(f"Metadata saved : {config.METADATA_PATH}")
    if png:
        print(f"Confusion PNG  : {png}")
    print(f"Log            : {config.TRAINING_LOG_PATH}")

    logger.info(
        "Trained on %d samples (%s), sessions=%d | random-split test n=%d: "
        "accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        len(df), counts, len(sessions), len(X_test), acc, prec, rec, f1,
    )
    logger.info("Classification report:\n%s", report)
    logger.info("Confusion matrix (labels=%s): %s", labels, cm.tolist())
    if loso:
        logger.info("Leave-one-session-out: %s", loso)
    return metadata


if __name__ == "__main__":
    train_model()
