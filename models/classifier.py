"""
MLP 瑜伽動作分類器
"""

import torch
import torch.nn as nn

from .features import FEATURE_DIM

POSE_CLASSES = ["downdog", "goddess", "plank", "tree", "warrior2"]
NUM_CLASSES = len(POSE_CLASSES)


class YogaPoseClassifier(nn.Module):
    def __init__(self, input_dim: int = FEATURE_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
