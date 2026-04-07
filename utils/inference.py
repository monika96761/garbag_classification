"""
utils/inference.py
Single-image inference helpers used by the Streamlit app.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.alexnet import build_model
from utils.transforms import inference_transforms

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Bin colour hints shown in the app
BIN_INFO = {
    "cardboard": {"bin": "Recycling (Blue Bin)",  "colour": "#3B82F6", "tip": "Flatten boxes before recycling."},
    "glass":     {"bin": "Glass Bin",              "colour": "#10B981", "tip": "Rinse jars. Remove lids."},
    "metal":     {"bin": "Recycling (Blue Bin)",   "colour": "#3B82F6", "tip": "Rinse cans. Crush if possible."},
    "paper":     {"bin": "Recycling (Blue Bin)",   "colour": "#3B82F6", "tip": "Remove plastic film or staples."},
    "plastic":   {"bin": "Recycling (Blue Bin)",   "colour": "#3B82F6", "tip": "Rinse thoroughly before recycling."},
    "trash":     {"bin": "General Waste (Black Bin)", "colour": "#6B7280", "tip": "Cannot be recycled — landfill."},
}


def load_model(checkpoint_path: str | Path, device: torch.device) -> torch.nn.Module:
    """Load the saved AlexNet checkpoint."""
    model = build_model(num_classes=len(CLASSES)).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def preprocess_image(pil_image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess a PIL image for inference.

    Returns:
        tensor:   (1, 3, 227, 227) float tensor (preprocessed, normalised)
        img_np:   (H, W, 3) float32 in [0,1] — for GradCAM overlay
    """
    rgb = pil_image.convert("RGB")
    img_np = np.array(rgb.resize((227, 227))).astype(np.float32) / 255.0
    tensor = inference_transforms(rgb).unsqueeze(0)
    return tensor, img_np


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
) -> tuple[str, float, dict[str, float]]:
    """
    Run inference and return predicted class + confidence scores.

    Returns:
        predicted_class: e.g. "plastic"
        confidence:      top-1 probability (0..1)
        scores:          {class_name: probability} for all 6 classes
    """
    tensor = tensor.to(device)
    logits = model(tensor)
    probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    top_idx         = int(probs.argmax())
    predicted_class = CLASSES[top_idx]
    confidence      = float(probs[top_idx])
    scores          = {cls: float(probs[i]) for i, cls in enumerate(CLASSES)}

    return predicted_class, confidence, scores