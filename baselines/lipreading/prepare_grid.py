"""
Converts a downloaded GRID corpus speaker's videos + alignments into the
.npz feature files classifier.py trains on.

GRID ships per-speaker as separate video and alignment downloads (e.g. from
https://spandh.dcs.shef.ac.uk/gridcorpus/ -- see docs/references.md). After
downloading and extracting one speaker, you'll typically have:

    <videos-dir>/bbaf2n.mpg
    <videos-dir>/bgwi8p.mpg
    ...
    <align-dir>/bbaf2n.align
    <align-dir>/bgwi8p.align
    ...

Each .align file has lines like:
    0 23750 sil
    23750 29500 bin
    29500 34250 blue
    ...
    <end> sil

This script pairs each video with its .align file by filename stem, strips
the silence/pause tokens, maps the remaining 6 words onto GRID's fixed
grammar slots, extracts the mouth ROI from the video (reusing
extract_mouth_roi.py), and writes one .npz per clip.

Usage:
    python prepare_grid.py --videos-dir path/to/s1/video \
        --align-dir path/to/s1/align --out-dir ../../data/processed/lipreading/s1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from baselines.lipreading.extract_mouth_roi import extract
from baselines.lipreading.grid_vocab import NON_WORD_TOKENS, words_to_slot_labels


def parse_align(align_path: Path) -> list[str]:
    """Returns the spoken words in order, with silence/pause tokens stripped."""
    words = []
    with align_path.open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            _, _, word = parts
            if word.lower() not in NON_WORD_TOKENS:
                words.append(word.lower())
    return words


def convert_one(video_path: Path, align_path: Path, out_path: Path, size: int = 64) -> None:
    words = parse_align(align_path)
    try:
        slot_labels = words_to_slot_labels(words)
    except ValueError as e:
        raise ValueError(f"{align_path.name}: {e}") from e

    frames = extract(video_path, size=size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, frames=frames, slot_labels=np.array(slot_labels, dtype=np.int64))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-dir", required=True, type=Path)
    parser.add_argument("--align-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--video-ext", default=".mpg", help="GRID's native format; re-encode first if needed")
    args = parser.parse_args()

    video_paths = sorted(args.videos_dir.glob(f"*{args.video_ext}"))
    if not video_paths:
        print(f"No *{args.video_ext} files found in {args.videos_dir}")
        sys.exit(1)

    ok, failed = 0, []
    for video_path in video_paths:
        align_path = args.align_dir / f"{video_path.stem}.align"
        if not align_path.exists():
            failed.append((video_path.name, "no matching .align file"))
            continue
        out_path = args.out_dir / f"{video_path.stem}.npz"
        try:
            convert_one(video_path, align_path, out_path, size=args.size)
            ok += 1
        except Exception as e:  # noqa: BLE001 -- report and keep going across a whole corpus
            failed.append((video_path.name, str(e)))

    print(f"Converted {ok}/{len(video_paths)} clips -> {args.out_dir}")
    if failed:
        print(f"\n{len(failed)} failed:")
        for name, reason in failed[:20]:
            print(f"  {name}: {reason}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")


if __name__ == "__main__":
    main()
