import torch
from torch import nn

from ..drawings.drawing import GRID_SIZE

CHANNELS = (1, 32, 64, 128)
CONV_KERNEL = 3
POOL_KERNEL = 2
PADDING = 1


class Judge(nn.Module):
    """A small CNN that names a rasterized drawing's subject, kept frozen once trained to judge the model's drawings"""

    def __init__(self, subjects: int, size: int = GRID_SIZE) -> None:
        """Creates three convolution blocks for size × size images, and the linear layer that scores each subject"""
        super().__init__()
        self.subjects = subjects
        self.size = size
        self.net = nn.Sequential(
            nn.Conv2d(CHANNELS[0], CHANNELS[1], kernel_size=CONV_KERNEL, padding=PADDING),
            nn.ReLU(),
            nn.MaxPool2d(POOL_KERNEL),
            nn.Conv2d(CHANNELS[1], CHANNELS[2], kernel_size=CONV_KERNEL, padding=PADDING),
            nn.ReLU(),
            nn.MaxPool2d(POOL_KERNEL),
            nn.Conv2d(CHANNELS[2], CHANNELS[3], kernel_size=CONV_KERNEL, padding=PADDING),
            nn.ReLU(),
            nn.MaxPool2d(POOL_KERNEL),
            nn.Flatten(),
        )
        self.head = nn.Linear(CHANNELS[3] * (size // POOL_KERNEL**3) ** 2, subjects)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Returns the last linear layer's input for (batch size, 1, size, size) images: (batch size, features)"""
        return self.net(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns each image's logits over the subjects, shaped (batch size, subjects)"""
        return self.head(self.features(images))
