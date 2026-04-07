"""
evaluate.py
Evaluates the best saved model on the test set.

Usage:
    python evaluate.py

Outputs saved to ./results/:
    confusion_matrix.png   — heatmap of predicted vs actual classes
    evaluation_report.txt  — per-class precision / recall / F1
"""

from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from models.alexnet import build_model
from utils.transforms import val_transforms

CLASSES     = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASSES)
BATCH_SIZE  = 32
NUM_WORKERS = 2
DATA_DIR    = Path("./data")
RESULTS_DIR = Path("./results")


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = build_model(num_classes=NUM_CLASSES).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} "
          f"(val acc = {ckpt['val_acc']*100:.2f}%)")
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    all_preds  = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(y_true, y_pred, out_dir: Path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=cm,           # show raw counts in cells
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label",      fontsize=12)
    ax.set_title("Confusion Matrix — Garbage Classification (AlexNet)", fontsize=13)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix → {out_dir / 'confusion_matrix.png'}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = RESULTS_DIR / "best_model.pth"
    if not ckpt_path.exists():
        print(f"ERROR: No checkpoint found at {ckpt_path}. Run train.py first.")
        return

    model = load_model(ckpt_path, device)

    test_ds = ImageFolder(DATA_DIR / "test", transform=val_transforms)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    print(f"Test set: {len(test_ds):,} images\n")

    y_true, y_pred = get_predictions(model, test_loader, device)

    acc = (y_true == y_pred).mean() * 100
    print(f"Test Accuracy: {acc:.2f}%\n")

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
    print(report)

    report_path = RESULTS_DIR / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {acc:.2f}%\n\n")
        f.write(report)
    print(f"Saved report → {report_path}")

    plot_confusion_matrix(y_true, y_pred, RESULTS_DIR)


if __name__ == "__main__":
    main()