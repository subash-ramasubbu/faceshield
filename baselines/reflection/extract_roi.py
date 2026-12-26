"""
Reflection-leak feature extraction.

Reads a labeled video clip (one "app" label per clip, per docs/protocol.md),
locates a stable skin region via MediaPipe FaceMesh, and emits a per-frame
time series of brightness + color-channel statistics from that region —
the raw signal the app-identification attack is trained on.

This mirrors the spirit of the FaceTell-style attack (light reflected off
skin correlates with on-screen app content) without reusing any of that
paper's code — this is an independent implementation built from the
published problem description.

Usage:
    python extract_roi.py --video path/to/editor_1.mp4 --out path/to/editor_1.npz --label editor
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

# A small set of FaceMesh landmark indices covering forehead + cheek skin,
# chosen to avoid eyes, eyebrows and lips (those move independently of
# screen-reflected light and would add noise/motion artifacts).
SKIN_LANDMARK_IDS = [10, 338, 297, 332, 284, 251, 389, 356, 454, 234, 127, 162, 21, 54, 103, 67, 109]


def _roi_mask(landmarks, shape) -> np.ndarray:
    h, w = shape[:2]
    pts = np.array(
        [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in SKIN_LANDMARK_IDS],
        dtype=np.int32,
    )
    hull = cv2.convexHull(pts)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def extract(video_path: Path) -> np.ndarray:
    """Returns an (N, 6) array: per frame [mean_B, mean_G, mean_R, std_B, std_G, std_R]."""
    if mp is None:
        raise RuntimeError("mediapipe is required: pip install mediapipe")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                continue  # skip frames with no detected face
            landmarks = result.multi_face_landmarks[0].landmark
            mask = _roi_mask(landmarks, frame.shape)
            pixels = frame[mask == 255]
            if pixels.size == 0:
                continue
            means = pixels.mean(axis=0)   # B, G, R
            stds = pixels.std(axis=0)
            rows.append(np.concatenate([means, stds]))
    finally:
        cap.release()
        face_mesh.close()

    if not rows:
        raise RuntimeError(f"No face detected in any frame of {video_path}")
    return np.stack(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    features = extract(args.video)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features=features, label=args.label)
    print(f"Wrote {features.shape[0]} frames x {features.shape[1]} features -> {args.out}")


if __name__ == "__main__":
    main()
