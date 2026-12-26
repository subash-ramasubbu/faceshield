"""
Losses for training JointDefenseNet.

Two objectives in tension, as in any privacy-defense training setup:

1. naturalness_loss — defended frame should stay close to the original,
   especially outside the two ROIs (nobody should see an obvious filter).
2. privacy_entropy_loss — a frozen attacker's prediction on the defended
   signal should become as uninformative as possible. Framed as entropy
   maximization rather than "minimize accuracy" directly: pushing a
   classifier's output toward a uniform distribution is a smoother,
   better-behaved training signal than trying to directly suppress the
   correct-class logit, and it doesn't require knowing the true label at
   defense-training time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def naturalness_loss(original: torch.Tensor, defended: torch.Tensor, outside_mask: torch.Tensor) -> torch.Tensor:
    """
    original, defended: (B, 3, H, W) in [0, 1]
    outside_mask: (B, 1, H, W), 1 where the frame must stay (near) identical,
                  i.e. 1 - (skin_mask or mouth_mask).
    Weights the background region's reconstruction error much more heavily
    than the ROI region's, where change is expected and intentional.
    """
    diff = (original - defended).abs()
    background_term = (diff * outside_mask).mean()
    roi_term = (diff * (1 - outside_mask)).mean()
    return background_term + 0.1 * roi_term


def privacy_entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: (B, num_classes) from a frozen attacker model, run on features
            recomputed from the defended frame.
    Returns a loss that is LOW when the attacker's output distribution is
    HIGH entropy (near-uniform / confused), so minimizing this loss trains
    the defense to confuse the attacker.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)  # (B,) higher = more confused
    return -entropy.mean()


def total_defense_loss(
    original: torch.Tensor,
    defended: torch.Tensor,
    outside_mask: torch.Tensor,
    attacker_logits_list: list[torch.Tensor],
    natural_weight: float = 1.0,
    adv_weight: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    l_nat = naturalness_loss(original, defended, outside_mask)
    l_adv = sum(privacy_entropy_loss(logits) for logits in attacker_logits_list) / len(attacker_logits_list)
    total = natural_weight * l_nat + adv_weight * l_adv
    return total, {"naturalness": l_nat.item(), "adversarial": l_adv.item(), "total": total.item()}
