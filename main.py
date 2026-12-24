"""
main.py - Terminal menu for the SARA AI Sign Language Recognition POC.

Run:  python main.py
"""

import sys

# ---------------------------------------------------------------------------
# Check dependencies first so beginners get a clear message, not a traceback.
# ---------------------------------------------------------------------------
REQUIRED = {
    "cv2": "opencv-contrib-python",
    "mediapipe": "mediapipe",
    "sklearn": "scikit-learn",
    "numpy": "numpy",
    "pandas": "pandas",
    "joblib": "joblib",
}


def check_dependencies():
    missing = []
    for module, package in REQUIRED.items():
        try:
            __import__(module)
        except Exception as e:      # ImportError, or a broken binary install
            missing.append(f"{package} ({type(e).__name__}: {e})")
    if missing:
        print("[!] Missing or broken Python packages:")
        for m in missing:
            print(f"    - {m}")
        print("\nInstall them with:\n    pip install -r requirements.txt")
        sys.exit(1)
    if sys.version_info[:2] != (3, 11):
        print(f"[!] Warning: this POC was tested on Python 3.11; you are running "
              f"{sys.version_info.major}.{sys.version_info.minor}.")


MENU = """
==============================================
   SARA - AI Sign Language Recognition (POC)
==============================================
  1. Collect Gesture Dataset
  2. Train AI Model
  3. Test Live Gesture Recognition
  4. View Dataset Statistics
  5. Clear Dataset
  6. Exit
"""


def clear_dataset_menu():
    """Ask what to clear, confirm, then clear (a backup is always saved first)."""
    import config
    import dataset_utils

    try:
        df, _ = dataset_utils.load_dataset()
    except dataset_utils.DatasetError as e:
        print(f"\n[!] {e}")
        return
    if dataset_utils.list_backups():
        print("\n(Type 'u' to undo the last clear instead.)")
    print(f"\nThe dataset has {len(df)} samples. What do you want to clear?")
    print("  a  = all samples")
    for g in config.GESTURES:
        n = int((df["label"] == g["label"]).sum())
        print(f"  {g['key']}  = only {g['name']} ({n})")
    print("  s  = one recording session")
    choice = input("Choice (Enter = cancel): ").strip().lower()

    if choice == "u":
        try:
            n = dataset_utils.restore_latest_backup()
            print(f"[OK] Restored the last backup. The dataset has {n} samples.")
        except dataset_utils.DatasetError as e:
            print(f"[!] {e}")
        return
    if choice == "a":
        scope, value, what = "all", None, f"ALL {len(df)} samples"
    elif choice in config.KEY_TO_LABEL:
        value = config.KEY_TO_LABEL[choice]
        scope, what = "label", f"all {config.LABEL_TO_NAME[value]} samples"
    elif choice == "s":
        sessions = sorted(df["session_id"].unique())
        if not sessions:
            print("[!] There are no sessions.")
            return
        for i, s in enumerate(sessions, 1):
            print(f"  {i}. {s} ({int((df['session_id'] == s).sum())})")
        pick = input("Session number: ").strip()
        if not pick.isdigit() or not 1 <= int(pick) <= len(sessions):
            print("[!] Invalid session number. Nothing was cleared.")
            return
        scope, value = "session", sessions[int(pick) - 1]
        what = f"all samples from session '{value}'"
    else:
        print("Cancelled. Nothing was cleared.")
        return

    delete_model = ask_yes_no("Also delete the trained model? (y/N): ")
    if input(f"Type 'yes' to clear {what}: ").strip().lower() != "yes":
        print("Cancelled. Nothing was cleared.")
        return
    result = dataset_utils.clear_dataset(scope, value, delete_model)
    print(f"[OK] Removed {result['removed']} samples, {result['remaining']} left.")
    if result["backup"]:
        print(f"     Backup saved: {result['backup']}  (choose 5 then 'u' to undo)")
    if result["model_removed"]:
        print("     The trained model was moved to models/backups/.")


def ask_yes_no(prompt):
    return input(prompt).strip().lower() in ("y", "yes")


def main():
    check_dependencies()

    import config
    config.ensure_directories()

    # Import modules only after the dependency check passed.
    from collect import run_collection
    from dataset_utils import show_statistics
    from predict import run_prediction
    from train import train_model

    while True:
        print(MENU)
        try:
            choice = input("Select an option (1-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        try:
            if choice == "1":
                name = input("Session name (e.g. your name; Enter = auto timestamp): ").strip()
                # keep names CSV-safe
                name = "".join(c for c in name if c.isalnum() or c in "-_")
                run_collection(session_id=name or None)
            elif choice == "2":
                train_model()
            elif choice == "3":
                run_prediction()
            elif choice == "4":
                show_statistics(save_chart=ask_yes_no("Save a bar chart PNG too? (y/N): "))
            elif choice == "5":
                clear_dataset_menu()
            elif choice == "6":
                print("Goodbye.")
                break
            else:
                print("[!] Invalid choice. Please type a number from 1 to 6.")
        except KeyboardInterrupt:
            print("\n[!] Interrupted - back to menu.")
        except Exception as e:
            # Last-resort safety net so the menu does not crash.
            print(f"\n[!] Unexpected error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
