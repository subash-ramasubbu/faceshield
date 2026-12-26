"""
Lip-reading baseline — mouth ROI extraction.

Reads a labeled sentence clip (see docs/protocol.md / sentences.csv), locates
the mouth region per frame via MediaPipe FaceMesh, crops + resizes it to a
fixed size, and saves the resulting grayscale frame sequence as a single
.npy tensor — the input the lip-reading classifier trains on.

Usage:
    python extract_mouth_roi.py --video path/to/c001__sent_014.mp4 \
        --out path/to/c001__sent_014.npz --sentence-id sent_014 --size 64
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

# FaceMesh landmark indices tracing the outer lip contour.
MOUTH_LANDMARK_IDS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]


def _mouth_bbox(landmarks, shape, margin: float = 0.4) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    xs = [landmarks[i].x * w for i in MOUTH_LANDMARK_IDS]
    ys = [landmarks[i].y * h for i in MOUTH_LANDMARK_IDS]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    mx = (x1 - x0) * margin
    my = (y1 - y0) * margin
    x0, x1 = max(0, x0 - mx), min(w, x1 + mx)
    y0, y1 = max(0, y0 - my), min(h, y1 + my)
    return int(x0), int(y0), int(x1), int(y1)


def extract(video_path: Path, size: int = 64) -> np.ndarray:
    """Returns a (T, size, size) uint8 grayscale mouth-crop sequence."""
    if mp is None:
        raise RuntimeError("mediapipe is required: pip install mediapipe")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                continue
            landmarks = result.multi_face_landmarks[0].landmark
            x0, y0, x1, y1 = _mouth_bbox(landmarks, frame.shape)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = frame[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(resized)
    finally:
        cap.release()
        face_mesh.close()

    if not frames:
        raise RuntimeError(f"No mouth region detected in any frame of {video_path}")
    return np.stack(frames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sentence-id", required=True)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    frames = extract(args.video, size=args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, frames=frames, sentence_id=args.sentence_id)
    print(f"Wrote {frames.shape[0]} frames of {args.size}x{args.size} -> {args.out}")


if __name__ == "__main__":
    main()
