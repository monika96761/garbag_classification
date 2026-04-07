"""
models/alexnet.py
Pretrained AlexNet with stronger classifier head + BatchNorm.
"""

import torch
import torch.nn as nn
import torchvision.models as models


def build_model(num_classes: int = 6, dropout: float = 0.4) -> nn.Module:
    model = models.alexnet(weights="IMAGENET1K_V1")

    # Unfreeze ALL layers — fine-tune everything
    for param in model.parameters():
        param.requires_grad = True

    # Stronger classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(256 * 6 * 6, 4096),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(4096),
        nn.Dropout(p=dropout),
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(4096),
        nn.Dropout(p=dropout / 2),
        nn.Linear(4096, num_classes),
    )

    # Initialise the new classifier layers
    for m in model.classifier.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            nn.init.constant_(m.bias, 0)

    return model