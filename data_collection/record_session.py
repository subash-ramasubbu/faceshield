"""
FaceShield data collection tool.

Run this on YOUR OWN laptop (it needs a real webcam — it will not work in a
cloud sandbox). It records labeled video sessions for either the reflection
leak or the lip-reading leak, following the layout docs/protocol.md expects.

Usage
-----
Reflection session (cycle through app labels):
    python record_session.py reflection --session-id s01 \
        --labels editor terminal document video messaging slides \
        --seconds-per-label 50

Lip-reading session (one sentence per clip):
    python record_session.py lipreading --clip-id c001 \
        --sentence-id sent_014 --text "The quarterly review starts at nine." \
        --seconds 8

Both modes print a live on-screen countdown and label overlay so you know
exactly what's being recorded, and refuse to run unless you confirm consent
at the prompt (see docs/protocol.md before your first session).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

try:
    import cv2
except ImportError:
    print("This script needs opencv-python. Install with:")
    print("    pip install opencv-python")
    sys.exit(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"


def confirm_consent(label_summary: str) -> None:
    print("=" * 60)
    print("FaceShield data collection — consent check")
    print("=" * 60)
    print(f"About to record: {label_summary}")
    print(
        "Only proceed if everyone on camera (you, or a volunteer) has agreed "
        "to this recording and its use in a RES300 research project.\n"
        "No real passwords/PINs. No private conversations."
    )
    answer = input("Type 'yes' to confirm and start recording: ").strip().lower()
    if answer != "yes":
        print("Consent not confirmed — aborting.")
        sys.exit(0)


def open_camera(cam_index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera index {cam_index}.")
        sys.exit(1)
    return cap


def record_clip(cap: cv2.VideoCapture, out_path: Path, seconds: float, overlay: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    start = time.time()
    while time.time() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            print("Warning: dropped a frame read.")
            continue
        remaining = seconds - (time.time() - start)
        display = frame.copy()
        cv2.putText(
            display, f"{overlay}  |  {remaining:4.1f}s left",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
        )
        cv2.imshow("FaceShield recording (press q to abort clip)", display)
        writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Clip aborted by user.")
            break

    writer.release()
    print(f"Saved: {out_path}")


def run_reflection(args: argparse.Namespace) -> None:
    summary = (
        f"REFLECTION session '{args.session_id}', "
        f"{len(args.labels)} app labels x {args.seconds_per_label}s each"
    )
    confirm_consent(summary)
    cap = open_camera(args.camera)
    session_dir = RAW_DIR / "reflection" / args.session_id
    try:
        for label in args.labels:
            input(
                f"\nSwitch your screen to '{label}' now, then press Enter "
                f"to record {args.seconds_per_label}s..."
            )
            # take number lets you redo a label without overwriting
            existing = sorted(session_dir.glob(f"{label}_*.mp4"))
            take = len(existing) + 1
            out_path = session_dir / f"{label}_{take}.mp4"
            record_clip(cap, out_path, args.seconds_per_label, overlay=label)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("\nReflection session complete.")


def run_lipreading(args: argparse.Namespace) -> None:
    summary = f"LIP-READING clip '{args.clip_id}' ({args.seconds}s): \"{args.text}\""
    confirm_consent(summary)
    cap = open_camera(args.camera)
    out_dir = RAW_DIR / "lipreading"
    out_path = out_dir / f"{args.clip_id}__{args.sentence_id}.mp4"
    try:
        input("Press Enter when ready to read the sentence aloud...")
        record_clip(cap, out_path, args.seconds, overlay=args.text[:40])
    finally:
        cap.release()
        cv2.destroyAllWindows()

    sentences_csv = out_dir / "sentences.csv"
    is_new = not sentences_csv.exists()
    with sentences_csv.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["sentence_id", "clip_id", "text"])
        writer.writerow([args.sentence_id, args.clip_id, args.text])
    print(f"Logged sentence to {sentences_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_reflection = sub.add_parser("reflection", help="record an app-cycling reflection session")
    p_reflection.add_argument("--session-id", required=True)
    p_reflection.add_argument("--labels", nargs="+", required=True, help="app labels, in order")
    p_reflection.add_argument("--seconds-per-label", type=float, default=50.0)
    p_reflection.set_defaults(func=run_reflection)

    p_lip = sub.add_parser("lipreading", help="record one labeled sentence clip")
    p_lip.add_argument("--clip-id", required=True)
    p_lip.add_argument("--sentence-id", required=True)
    p_lip.add_argument("--text", required=True)
    p_lip.add_argument("--seconds", type=float, default=8.0)
    p_lip.set_defaults(func=run_lipreading)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
