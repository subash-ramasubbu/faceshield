"""
Reflection-leak baseline classifier: predicts the active on-screen app label
from the per-frame skin-reflection feature sequences produced by
extract_roi.py.

Architecture: a small 1D temporal CNN over the 6-channel (mean/std x BGR)
feature sequence, pooled to a fixed-size embedding, then a linear head over
the app-label classes. This is deliberately lightweight — the signal here is
slow-varying color/brightness drift, not fine spatial detail, so a heavy
vision backbone isn't needed; a temporal CNN over the extracted ROI stats is
enough to establish a first baseline number.

This is an original architecture choice for this project, not a copy of any
published model — FaceTell's own network details aren't reproduced here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


class ReflectionSequenceDataset(Dataset):
    """Loads .npz files written by extract_roi.py, chunked into fixed-length windows."""

    def __init__(self, npz_paths: list[Path], window: int = 64, label_to_idx: dict[str, int] | None = None):
        self.window = window
        self.samples: list[tuple[np.ndarray, int]] = []

        labels = sorted({str(np.load(p)["label"]) for p in npz_paths}) if label_to_idx is None else None
        self.label_to_idx = label_to_idx or {lbl: i for i, lbl in enumerate(labels)}

        for p in npz_paths:
            data = np.load(p)
            feats = data["features"].astype(np.float32)  # (N, 6)
            label = str(data["label"])
            idx = self.label_to_idx[label]
            # normalize per-clip (zero mean, unit std) to reduce lighting-condition bias
            feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-6)
            for start in range(0, max(1, len(feats) - window + 1), window):
                chunk = feats[start:start + window]
                if len(chunk) < window:
                    pad = np.zeros((window - len(chunk), chunk.shape[1]), dtype=np.float32)
                    chunk = np.concatenate([chunk, pad])
                self.samples.append((chunk, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        chunk, label = self.samples[i]
        return torch.from_numpy(chunk.T), label  # (channels=6, time=window)


class ReflectionClassifier(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 6, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=2, stride=2),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x).squeeze(-1)
        return self.head(z)


def train(npz_dir: Path, epochs: int = 20, window: int = 64, lr: float = 1e-3) -> None:
    npz_paths = sorted(npz_dir.rglob("*.npz"))
    if not npz_paths:
        raise RuntimeError(f"No .npz feature files found under {npz_dir} — run extract_roi.py first.")

    dataset = ReflectionSequenceDataset(npz_paths, window=window)
    num_classes = len(dataset.label_to_idx)
    print(f"Classes: {dataset.label_to_idx}")
    print(f"Samples: {len(dataset)}")

    n_val = max(1, len(dataset) // 5)
    n_train = len(dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16)

    model = ReflectionClassifier(num_classes=num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_acc = correct / total if total else 0.0
        print(f"epoch {epoch+1:2d}/{epochs}  train_loss={total_loss/n_train:.4f}  val_acc={val_acc:.3f}")

    torch.save(
        {"state_dict": model.state_dict(), "label_to_idx": dataset.label_to_idx, "window": window},
        npz_dir.parent / "reflection_classifier.pt",
    )
    print(f"Saved model -> {npz_dir.parent / 'reflection_classifier.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", required=True, type=Path, help="directory of .npz files from extract_roi.py")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--window", type=int, default=64)
    args = parser.parse_args()
    train(args.features_dir, epochs=args.epochs, window=args.window)


if __name__ == "__main__":
    main()
