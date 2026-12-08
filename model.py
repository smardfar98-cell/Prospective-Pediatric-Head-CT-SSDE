import torch
import torch.nn as nn
from torchvision import models


class ScoutRegressionResNet(nn.Module):
    """
    Modified ResNet-34 architecture for direct scalar regression of
    water-equivalent diameter (Dw) from single-channel lateral CT localizers.
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet34(weights=weights)

        # Adapt initial 7x7 convolution from 3 RGB channels to 1 grayscale channel
        # by summing pre-trained weights along the channel dimension
        original_conv1_weight = self.resnet.conv1.weight.data
        new_conv1_weight = torch.sum(original_conv1_weight, dim=1, keepdim=True)
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            self.resnet.conv1.weight.data = new_conv1_weight

        # Replace 1000-class classification head with a single scalar regression node
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x).squeeze(-1)
