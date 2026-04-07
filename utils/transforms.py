"""
utils/transforms.py
Balanced augmentation pipeline targeting 95%+ accuracy.
"""

from torchvision import transforms

IMAGE_SIZE = 227
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ── Training: balanced augmentation ──────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),  # less aggressive crop
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(degrees=15),                         # reduced from 30
    transforms.ColorJitter(
        brightness=0.3,                                            # reduced from 0.5
        contrast=0.3,                                              # reduced from 0.5
        saturation=0.2,                                            # reduced from 0.4
        hue=0.05,                                                  # reduced from 0.15
    ),
    transforms.RandomGrayscale(p=0.05),                           # reduced from 0.1
    transforms.RandomPerspective(distortion_scale=0.1, p=0.2),    # reduced from 0.3, 0.4
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),           # reduced from 0.3
])

# ── Validation / Test / Inference ─────────────────────────────────────────────
val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

inference_transforms = val_transforms

# ── Augmentation preview (PIL output for Streamlit) ───────────────────────────
augmentation_preview_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
])

AUGMENTATION_DESCRIPTIONS = [
    "Random crop + resize",
    "Horizontal flip",
    "15° rotation",
    "Color jitter",
]