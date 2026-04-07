"""
utils/gradcam.py
GradCAM heatmap generation for AlexNet.

Targets the last conv layer: model.features[-3]  (Conv5, before ReLU)
Returns an overlay image (numpy uint8 RGB) suitable for display.
"""

import numpy as np
import torch
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def get_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_image_np: np.ndarray,
    target_class: int | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Generate a GradCAM heatmap and blend it with the original image.

    Args:
        model:             Trained AlexNet (in eval mode).
        input_tensor:      Preprocessed image tensor (1, 3, 227, 227).
        original_image_np: Float32 RGB image in [0, 1], shape (H, W, 3).
                           Used as the background for the overlay.
        target_class:      Class index to explain. If None, uses top prediction.
        device:            torch.device. Inferred if None.

    Returns:
        overlay_rgb: uint8 numpy array (H, W, 3) — heatmap blended on image.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    input_tensor = input_tensor.to(device)

    # Target the last conv layer (Conv5, index -3 because features ends with: Conv5 → ReLU → MaxPool)
    target_layer = [model.features[-3]]

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with GradCAM(model=model, target_layers=target_layer) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    grayscale_cam = grayscale_cam[0]  # (H, W)

    # Resize heatmap to match the original image display size
    if original_image_np.shape[:2] != grayscale_cam.shape:
        grayscale_cam = cv2.resize(
            grayscale_cam,
            (original_image_np.shape[1], original_image_np.shape[0]),
        )

    overlay = show_cam_on_image(
        original_image_np.astype(np.float32),
        grayscale_cam,
        use_rgb=True,
        image_weight=0.5,
    )
    return overlay  # uint8 RGB