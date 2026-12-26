"""
Joint defense training loop.

Wires together: JointDefenseNet (defense/model.py) + frozen attacker models
(baselines/reflection/classifier.py, baselines/lipreading/classifier.py) +
losses (defense/losses.py).

How the attacker feedback is made differentiable
--------------------------------------------------
The real attacker pipelines (extract_roi.py, extract_mouth_roi.py) use
MediaPipe landmark detection, which is not differentiable and runs on raw
video, not tensors. For *training* the defense we don't need to backprop
through landmark detection — only through "did the defended pixels still
leak the signal." So this script:

  1. Takes landmark-derived masks (skin_mask, mouth_mask) as FIXED, precomputed
     inputs (same masks JointDefenseNet already consumes).
  2. Recomputes attacker-style features from the DEFENDED frame directly in
     torch (masked color stats for reflection; masked+pooled grayscale for
     lip motion) — differentiable proxies of what extract_roi.py /
     extract_mouth_roi.py compute offline.
  3. Feeds those features to the frozen, already-trained attacker
     classifiers and backpropagates only into JointDefenseNet. The
     lip-reading model returns one logits tensor per GRID grammar slot
     (see baselines/lipreading/grid_vocab.py); all of them feed into the
     same entropy-based privacy loss as the reflection model's output.

The exact, non-differentiable extraction pipelines remain the ground truth
for *evaluation* (see eval/measure_drop.py) — this training-time proxy only
needs to correlate with them well enough to provide a useful gradient.

Run `python train_defense.py --selftest` to verify the whole pipeline wires
together correctly on synthetic data (no real dataset or trained attacker
checkpoints required). Once the core baselines are trained on real data
(baselines/reflection/classifier.py, baselines/lipreading/classifier.py),
swap in their checkpoints via --reflection-ckpt / --lipreading-ckpt and feed
real recorded clips instead of synthetic tensors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defense.model import JointDefenseNet
from defense.losses import total_defense_loss
from baselines.reflection.classifier import ReflectionClassifier
from baselines.lipreading.classifier import LipReadingClassifier

GRAY_WEIGHTS = torch.tensor([0.114, 0.587, 0.299]).view(1, 3, 1, 1)  # BGR-order, matches cv2 convention


def extract_skin_stats(frame: torch.Tensor, skin_mask: torch.Tensor) -> torch.Tensor:
    """Differentiable analogue of extract_roi.py's per-frame mean/std. Returns (B, 6)."""
    mask = skin_mask.clamp(min=1e-6)
    denom = mask.sum(dim=(2, 3))  # (B, 1)
    means = (frame * mask).sum(dim=(2, 3)) / denom  # (B, 3)
    sq_means = ((frame ** 2) * mask).sum(dim=(2, 3)) / denom
    var = (sq_means - means ** 2).clamp(min=1e-8)
    stds = var.sqrt()
    return torch.cat([means, stds], dim=1)  # (B, 6)


def extract_mouth_gray(frame: torch.Tensor, mouth_mask: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Differentiable analogue of extract_mouth_roi.py's cropped grayscale patch. Returns (B, 1, size, size)."""
    gray = (frame * GRAY_WEIGHTS.to(frame.device)).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    masked = gray * mouth_mask
    return F.adaptive_avg_pool2d(masked, (size, size))


def run_training(
    defense: JointDefenseNet,
    reflection_model: ReflectionClassifier,
    lipreading_model: LipReadingClassifier,
    frames: torch.Tensor,       # (B, T, 3, H, W)
    skin_masks: torch.Tensor,   # (B, T, 1, H, W)
    mouth_masks: torch.Tensor,  # (B, T, 1, H, W)
    mouth_size: int,
    epochs: int,
    lr: float,
) -> JointDefenseNet:
    for p in reflection_model.parameters():
        p.requires_grad_(False)
    for p in lipreading_model.parameters():
        p.requires_grad_(False)
    reflection_model.eval()
    lipreading_model.eval()

    opt = torch.optim.Adam(defense.parameters(), lr=lr)
    B, T = frames.shape[:2]

    for epoch in range(epochs):
        flat_frames = frames.reshape(B * T, *frames.shape[2:])
        flat_skin = skin_masks.reshape(B * T, *skin_masks.shape[2:])
        flat_mouth = mouth_masks.reshape(B * T, *mouth_masks.shape[2:])

        defended = defense(flat_frames, flat_skin, flat_mouth)  # (B*T, 3, H, W)

        skin_stats = extract_skin_stats(defended, flat_skin).reshape(B, T, 6).transpose(1, 2)  # (B,6,T)
        mouth_gray = extract_mouth_gray(defended, flat_mouth, size=mouth_size).reshape(B, T, mouth_size, mouth_size)
        mouth_seq = mouth_gray.unsqueeze(1)  # (B, 1, T, size, size)

        reflection_logits = reflection_model(skin_stats)
        lipreading_logits_per_slot = lipreading_model(mouth_seq)  # list of 6 tensors, one per GRID slot

        outside_mask = (1 - torch.clamp(flat_skin + flat_mouth, 0, 1))
        loss, parts = total_defense_loss(
            flat_frames, defended, outside_mask,
            attacker_logits_list=[reflection_logits, *lipreading_logits_per_slot],
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

        print(f"epoch {epoch+1:2d}/{epochs}  "
              f"total={parts['total']:.4f}  naturalness={parts['naturalness']:.4f}  "
              f"adversarial={parts['adversarial']:.4f}")

    return defense


def selftest() -> None:
    torch.manual_seed(0)
    B, T, H, W = 2, 6, 128, 128
    window = T          # reflection classifier window must match T here
    seq_len = T          # lipreading classifier seq_len must match T here
    mouth_size = 32

    frames = torch.rand(B, T, 3, H, W)
    skin_masks = torch.zeros(B, T, 1, H, W)
    skin_masks[:, :, :, 10:60, 20:100] = 1.0
    mouth_masks = torch.zeros(B, T, 1, H, W)
    mouth_masks[:, :, :, 80:110, 40:90] = 1.0

    defense = JointDefenseNet()
    reflection_model = ReflectionClassifier(num_classes=4)
    lipreading_model = LipReadingClassifier()  # GRID slot vocab sizes are fixed, not a constructor arg

    print("Running self-test: random synthetic frames/masks, randomly-initialized "
          "frozen attacker models. This only verifies the training loop wires "
          "together and gradients flow -- it is NOT a measure of real defense quality.\n")
    run_training(
        defense, reflection_model, lipreading_model,
        frames, skin_masks, mouth_masks,
        mouth_size=mouth_size, epochs=3, lr=1e-3,
    )
    print("\nSelf-test passed: forward + backward pass completed without shape/gradient errors.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true", help="run on synthetic data to verify wiring")
    parser.add_argument("--reflection-ckpt", type=Path, help="path to trained reflection_classifier.pt")
    parser.add_argument("--lipreading-ckpt", type=Path, help="path to trained lipreading_classifier.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return

    if not args.reflection_ckpt or not args.lipreading_ckpt:
        print("Real training needs --reflection-ckpt and --lipreading-ckpt (train those baselines "
              "first on real recorded data). Run with --selftest to just verify the pipeline wiring.")
        sys.exit(1)

    print(
        "Real-data training loop isn't wired up yet -- it needs a batch loader over real "
        "(frame, skin_mask, mouth_mask) sequences from recorded + processed sessions, which "
        "don't exist until data_collection/record_session.py has been run and the baselines "
        "have been extracted/trained. Use --selftest until then; this is where that loader goes."
    )


if __name__ == "__main__":
    main()
