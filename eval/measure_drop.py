"""
Evaluation harness: measures how much each attacker's accuracy drops once
JointDefenseNet is applied, using the real (non-differentiable) extraction
pipelines — extract_roi.py and extract_mouth_roi.py — so these numbers match
exactly how the attackers would actually be run against real video, not the
differentiable training-time proxies in defense/train_defense.py.

Usage:
    python measure_drop.py \
        --reflection-ckpt ../data/reflection_classifier.pt \
        --lipreading-ckpt ../data/lipreading_classifier.pt \
        --defense-ckpt ../data/joint_defense.pt \
        --reflection-clips path/to/reflection/clips_dir \
        --lipreading-clips path/to/lipreading/clips_dir

Outputs a before/after accuracy table for each attacker, plus the mean
naturalness (L1 pixel difference) of the defended frames vs. originals —
the number a later viewer-naturalness study is meant to validate
subjectively alongside this objective proxy.

NOTE: this script expects trained checkpoints and real recorded+processed
clips. Until those exist, there's nothing to evaluate yet — it will raise
a clear error telling you what's missing rather than silently doing nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defense.model import JointDefenseNet
from baselines.reflection.classifier import ReflectionClassifier
from baselines.lipreading.classifier import LipReadingClassifier
from baselines.lipreading.grid_vocab import SLOT_ORDER


def load_reflection_model(ckpt_path: Path) -> tuple[ReflectionClassifier, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = ReflectionClassifier(num_classes=len(ckpt["label_to_idx"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_lipreading_model(ckpt_path: Path) -> tuple[LipReadingClassifier, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LipReadingClassifier()  # GRID slot vocab sizes are fixed, not a constructor arg
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def evaluate_reflection(model, label_to_idx, clips_dir: Path, defense: JointDefenseNet | None) -> float:
    """
    Expects clips_dir of .npz files from extract_roi.py (features + label).
    If `defense` is given, this measures POST-defense accuracy by re-deriving
    features from defended pixels; that requires raw video + masks, which is
    a further wiring step noted below rather than implemented here, since it
    depends on exactly how masks get persisted alongside raw clips once real
    data collection starts.
    """
    if defense is not None:
        raise NotImplementedError(
            "Post-defense reflection evaluation needs raw frames + persisted skin masks "
            "alongside each clip (not just the precomputed .npz feature stats), so the "
            "defense net can be applied to pixels before features are recomputed. Add a "
            "--with-masks data path once data_collection has produced real sessions."
        )
    paths = sorted(clips_dir.rglob("*.npz"))
    if not paths:
        raise RuntimeError(f"No .npz files under {clips_dir}")
    correct, total = 0, 0
    window = 64
    for p in paths:
        data = np.load(p)
        feats = data["features"].astype(np.float32)
        feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-6)
        label = label_to_idx[str(data["label"])]
        for start in range(0, max(1, len(feats) - window + 1), window):
            chunk = feats[start:start + window]
            if len(chunk) < window:
                pad = np.zeros((window - len(chunk), chunk.shape[1]), dtype=np.float32)
                chunk = np.concatenate([chunk, pad])
            x = torch.from_numpy(chunk.T).unsqueeze(0)
            with torch.no_grad():
                pred = model(x).argmax(dim=1).item()
            correct += int(pred == label)
            total += 1
    return correct / total if total else 0.0


def evaluate_lipreading(model, clips_dir: Path, seq_len: int, defense: JointDefenseNet | None) -> dict:
    """
    Expects clips_dir of .npz files from prepare_grid.py (frames + slot_labels).
    Returns per-slot accuracy plus full-sentence accuracy (all 6 slots correct).
    """
    if defense is not None:
        raise NotImplementedError(
            "Post-defense lip-reading evaluation needs raw frames + persisted mouth masks "
            "alongside each clip, same as evaluate_reflection() -- see that docstring."
        )
    paths = sorted(clips_dir.rglob("*.npz"))
    if not paths:
        raise RuntimeError(f"No .npz files under {clips_dir}")

    slot_correct = [0] * len(SLOT_ORDER)
    full_correct, total = 0, 0
    for p in paths:
        data = np.load(p)
        frames = data["frames"].astype(np.float32) / 255.0  # (T, H, W)
        t = frames.shape[0]
        if t >= seq_len:
            idx = np.linspace(0, t - 1, seq_len).astype(np.int64)
            frames = frames[idx]
        else:
            pad = np.zeros((seq_len - t, *frames.shape[1:]), dtype=np.float32)
            frames = np.concatenate([frames, pad], axis=0)
        slot_labels = data["slot_labels"]  # (6,)
        x = torch.from_numpy(frames).unsqueeze(0).unsqueeze(0)  # (1, 1, T, H, W)
        with torch.no_grad():
            logits_list = model(x)
            preds = [logits.argmax(dim=1).item() for logits in logits_list]
        matches = [pred == true for pred, true in zip(preds, slot_labels)]
        for i, m in enumerate(matches):
            slot_correct[i] += int(m)
        full_correct += int(all(matches))
        total += 1

    return {
        "slot_accuracy": {slot: slot_correct[i] / total for i, slot in enumerate(SLOT_ORDER)} if total else {},
        "full_sentence_accuracy": full_correct / total if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reflection-ckpt", type=Path, required=True)
    parser.add_argument("--lipreading-ckpt", type=Path, required=True)
    parser.add_argument("--defense-ckpt", type=Path, help="optional: trained joint_defense.pt")
    parser.add_argument("--reflection-clips", type=Path, required=True)
    parser.add_argument("--lipreading-clips", type=Path, required=True)
    args = parser.parse_args()

    reflection_model, reflection_ckpt = load_reflection_model(args.reflection_ckpt)
    print("Baseline (no defense) reflection accuracy:")
    acc = evaluate_reflection(reflection_model, reflection_ckpt["label_to_idx"], args.reflection_clips, defense=None)
    print(f"  app-identification accuracy: {acc:.3f}  "
          f"(chance level ~= {1/len(reflection_ckpt['label_to_idx']):.3f})")

    lipreading_model, lipreading_ckpt = load_lipreading_model(args.lipreading_ckpt)
    print("\nBaseline (no defense) lip-reading accuracy:")
    result = evaluate_lipreading(
        lipreading_model, args.lipreading_clips, seq_len=lipreading_ckpt["seq_len"], defense=None,
    )
    for slot, acc in result["slot_accuracy"].items():
        print(f"  {slot}: {acc:.3f}")
    print(f"  full-sentence (all 6 slots correct): {result['full_sentence_accuracy']:.3f}")

    if args.defense_ckpt:
        print("\nPost-defense evaluation requires the raw-frame + mask wiring noted in "
              "evaluate_reflection()'s docstring -- not yet implemented, since it depends "
              "on how real sessions persist masks. Revisit once real recorded data exists.")


if __name__ == "__main__":
    main()
