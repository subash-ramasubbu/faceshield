"""
FaceShield joint defense network.

Takes a full video frame plus two precomputed region masks (skin ROI, mouth
ROI — the same regions the two attackers read from) and outputs a *defended*
frame: visually close to the original everywhere, but perturbed inside the
skin region enough to scramble the reflection signal, and inside the mouth
region enough to scramble lip-motion detail — without looking like an
obvious filter.

Design: a small encoder-decoder predicts a bounded residual over the whole
frame; that residual is then masked so it applies at full strength inside
the two ROIs and is strongly damped everywhere else (background identical,
rest-of-face lightly touched). This is what makes it "joint": one network,
one forward pass, both leaks addressed, as opposed to two separate filters
stacked together.
"""

from __future__ import annotations

import torch
from torch import nn


class JointDefenseNet(nn.Module):
    def __init__(self, max_delta: float = 0.15, background_leak: float = 0.05, hidden: int = 32):
        """
        max_delta: largest per-pixel change allowed inside a masked ROI (in [0,1] pixel space).
        background_leak: how much residual is still allowed outside both masks
                          (kept small and nonzero so the ROI edges don't look cut out).
        """
        super().__init__()
        self.max_delta = max_delta
        self.background_leak = background_leak

        # input: frame (3) + skin_mask (1) + mouth_mask (1) = 5 channels
        self.encoder = nn.Sequential(
            nn.Conv2d(5, hidden, 3, padding=1), nn.InstanceNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden * 2, 3, padding=1, stride=2), nn.InstanceNorm2d(hidden * 2), nn.ReLU(),
            nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1), nn.InstanceNorm2d(hidden * 2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden * 2, hidden, 4, stride=2, padding=1), nn.InstanceNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, 3, 3, padding=1),
            nn.Tanh(),  # residual in [-1, 1], scaled below
        )

    def forward(self, frame: torch.Tensor, skin_mask: torch.Tensor, mouth_mask: torch.Tensor) -> torch.Tensor:
        """
        frame:       (B, 3, H, W) in [0, 1]
        skin_mask:   (B, 1, H, W) in [0, 1]
        mouth_mask:  (B, 1, H, W) in [0, 1]
        returns defended frame, same shape as `frame`, clamped to [0, 1].
        """
        x = torch.cat([frame, skin_mask, mouth_mask], dim=1)
        residual = self.decoder(self.encoder(x)) * self.max_delta  # (B, 3, H, W)

        combined_mask = torch.clamp(skin_mask + mouth_mask, 0, 1)
        weight = combined_mask + self.background_leak * (1 - combined_mask)
        defended = frame + residual * weight
        return torch.clamp(defended, 0.0, 1.0)
