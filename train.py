"""
train.py 
Key techniques:
  - Pretrained AlexNet (full fine-tune, all layers unfrozen)
  - Balanced augmentation (no MixUp)
  - Label smoothing loss
  - Cosine annealing LR
  - Early stopping
"""

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.alexnet import build_model
from utils.transforms import train_transforms, val_transforms

# ── Config ────────────────────────────────────────────────────────────────────
CLASSES      = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES  = len(CLASSES)
BATCH_SIZE   = 64
NUM_EPOCHS   = 120
LR           = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 0           # MUST be 0 on Windows
PATIENCE     = 25
DATA_DIR     = Path("./data")
RESULTS_DIR  = Path("./results")


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("No GPU — training on CPU")
    return device


def build_dataloaders(data_dir: Path):
    train_ds = ImageFolder(data_dir / "train", transform=train_transforms)
    val_ds   = ImageFolder(data_dir / "val",   transform=val_transforms)

    # Weighted sampler for class imbalance
    class_counts = torch.zeros(NUM_CLASSES)
    for _, label in train_ds.samples:
        class_counts[label] += 1
    class_weights  = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[label] for _, label in train_ds.samples]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print(f"\nTrain : {len(train_ds):,} images")
    print(f"Val   : {len(val_ds):,} images")
    print(f"Class mapping: {train_ds.class_to_idx}\n")
    return train_loader, val_loader


# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total   = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted  = outputs.max(1)
        correct       += predicted.eq(labels).sum().item()
        total         += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total   = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted  = outputs.max(1)
        correct       += predicted.eq(labels).sum().item()
        total         += labels.size(0)

    return running_loss / total, correct / total


def save_training_curves(history, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#2563eb")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss",   color="#dc2626")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc", color="#2563eb")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]],   label="Val Acc",   color="#dc2626")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved training curves -> {out_dir / 'training_curves.png'}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    train_loader, val_loader = build_dataloaders(DATA_DIR)

    model = build_model(num_classes=NUM_CLASSES).to(device)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total:,}")
    print(f"Trainable params : {trainable:,}\n")

    # Label smoothing reduces overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    feature_params    = [p for n, p in model.named_parameters() if 'classifier' not in n]
    classifier_params = [p for n, p in model.named_parameters() if 'classifier' in n]

    optimizer = optim.AdamW([
        {'params': feature_params,    'lr': LR * 0.1},   # pretrained layers — slow
        {'params': classifier_params, 'lr': LR},           # new layers — fast
    ], weight_decay=WEIGHT_DECAY)
    
    

    # Simple cosine annealing — more stable than warm restarts
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )

    history      = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch   = 0
    no_improve   = 0

    log_path = RESULTS_DIR / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    print("=" * 70)
    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>8}")
    print("=" * 70)

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        elapsed    = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"{epoch:>6}  {train_loss:>10.4f}  {train_acc * 100:>8.2f}%"
            f"  {val_loss:>8.4f}  {val_acc * 100:>7.2f}%  "
            f"lr={current_lr:.1e}  [{elapsed:.0f}s]"
        )

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.4f}", f"{train_acc:.4f}",
                f"{val_loss:.4f}", f"{val_acc:.4f}", f"{current_lr:.2e}"
            ])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            no_improve   = 0
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc":         val_acc,
                "classes":         CLASSES,
            }, RESULTS_DIR / "best_model.pth")
            print(f"         * New best model saved (val acc = {val_acc * 100:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\nEarly stopping triggered — no improvement for {PATIENCE} epochs.")
                break

    print("=" * 70)
    print(f"\nTraining complete!")
    print(f"Best val accuracy : {best_val_acc * 100:.2f}% at epoch {best_epoch}")
    print(f"Checkpoint saved  : {RESULTS_DIR / 'best_model.pth'}")

    save_training_curves(history, RESULTS_DIR)


if __name__ == "__main__":
    main()