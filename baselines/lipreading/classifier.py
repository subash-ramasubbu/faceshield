"""
Lip-reading baseline classifier -- GRID-corpus version.

Scope decision (revised): GRID's 1000 sentences/talker are generated from a
6-word grammar (command, color, preposition, letter, digit, adverb), so whole
sentences are close to combinatorially unique -- there's no small fixed set of
repeated sentences to train a single "sentence identity" classifier against
(that was the original design, built for a self-recorded ~100-sentence set).
Instead this treats lip-reading as 6 independent closed-set classification
problems, one per grammar slot, matching how GRID is actually used in the
literature (e.g. word-level lip-reading work). Getting all 6 slots right
reconstructs the full spoken command -- still a faithful reproduction of
"recover speech from mouth motion alone," just scoped to what the dataset
provides. See grid_vocab.py for the slot vocabularies.

Architecture: a small 3D-CNN shared backbone over the (T, H, W) grayscale
mouth sequence, pooled over time into one embedding, then 6 independent
linear heads (one per slot) over that shared embedding.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Make this importable both as a script (`python classifier.py`) and as a
# package module (`from baselines.lipreading.classifier import ...`, as
# defense/train_defense.py and eval/measure_drop.py do).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
try:
    from baselines.lipreading.grid_vocab import SLOT_ORDER, SLOT_SIZES
except ImportError:
    from grid_vocab import SLOT_ORDER, SLOT_SIZES


class LipSequenceDataset(Dataset):
    """Loads .npz files written by prepare_grid.py: frames + slot_labels (6 ints)."""

    def __init__(self, npz_paths: list[Path], seq_len: int = 48):
        self.seq_len = seq_len
        self.paths = npz_paths

    def __len__(self) -> int:
        return len(self.paths)

    def _fit_length(self, frames: np.ndarray) -> np.ndarray:
        t = frames.shape[0]
        if t >= self.seq_len:
            idx = np.linspace(0, t - 1, self.seq_len).astype(np.int64)
            return frames[idx]
        pad = np.zeros((self.seq_len - t, *frames.shape[1:]), dtype=frames.dtype)
        return np.concatenate([frames, pad], axis=0)

    def __getitem__(self, i: int):
        data = np.load(self.paths[i])
        frames = data["frames"].astype(np.float32) / 255.0  # (T, H, W)
        frames = self._fit_length(frames)
        slot_labels = torch.from_numpy(data["slot_labels"].astype(np.int64))  # (6,)
        tensor = torch.from_numpy(frames).unsqueeze(0)  # (1, T, H, W)
        return tensor, slot_labels


class LipReadingClassifier(nn.Module):
    def __init__(self, hidden: int = 16, slot_sizes: dict[str, int] | None = None):
        super().__init__()
        self.slot_sizes = slot_sizes or SLOT_SIZES
        self.net = nn.Sequential(
            nn.Conv3d(1, hidden, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(hidden),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(hidden, hidden * 2, kernel_size=(3, 3, 3), padding=1, stride=(2, 2, 2)),
            nn.BatchNorm3d(hidden * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.heads = nn.ModuleDict({
            slot: nn.Linear(hidden * 2, size) for slot, size in self.slot_sizes.items()
        })

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Returns a list of logits tensors, one per slot, in SLOT_ORDER."""
        embedding = self.net(x).flatten(1)
        return [self.heads[slot](embedding) for slot in SLOT_ORDER]


def train(npz_dir: Path, epochs: int = 20, seq_len: int = 48, lr: float = 1e-3) -> None:
    npz_paths = sorted(npz_dir.rglob("*.npz"))
    if not npz_paths:
        raise RuntimeError(f"No .npz files found under {npz_dir} -- run prepare_grid.py first.")

    dataset = LipSequenceDataset(npz_paths, seq_len=seq_len)
    print(f"Samples: {len(dataset)}")

    n_val = max(1, len(dataset) // 5)
    n_train = len(dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=8)

    model = LipReadingClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            logits_list = model(x)  # list of 6 (B, vocab_size) tensors
            loss = sum(loss_fn(logits_list[i], y[:, i]) for i in range(len(SLOT_ORDER)))
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)

        model.eval()
        slot_correct = [0] * len(SLOT_ORDER)
        full_correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                logits_list = model(x)
                preds = torch.stack([logits_list[i].argmax(dim=1) for i in range(len(SLOT_ORDER))], dim=1)
                matches = (preds == y)  # (B, 6)
                for i in range(len(SLOT_ORDER)):
                    slot_correct[i] += matches[:, i].sum().item()
                full_correct += matches.all(dim=1).sum().item()
                total += y.size(0)

        slot_accs = ", ".join(f"{slot}={slot_correct[i]/total:.2f}" for i, slot in enumerate(SLOT_ORDER)) if total else "n/a"
        full_acc = full_correct / total if total else 0.0
        print(f"epoch {epoch+1:2d}/{epochs}  train_loss={total_loss/n_train:.4f}  "
              f"full_sentence_acc={full_acc:.3f}  per_slot=[{slot_accs}]")

    torch.save({"state_dict": model.state_dict(), "seq_len": seq_len}, npz_dir.parent / "lipreading_classifier.pt")
    print(f"Saved model -> {npz_dir.parent / 'lipreading_classifier.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", required=True, type=Path, help="directory of .npz files from prepare_grid.py")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=48)
    args = parser.parse_args()
    train(args.features_dir, epochs=args.epochs, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
