
import torch
import torch.nn as nn


class BridgeGuardCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # First convolution block
        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, padding=1
        )

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(kernel_size=2)

        # Second convolution block
        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, padding=1
        )

        # Third convolution block
        self.conv3 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        # Reduce feature maps to 1x1
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final classification layer
        self.fc = nn.Linear(64, 2)

    def forward(self, x):

        x = self.pool(self.relu(self.conv1(x)))

        x = self.pool(self.relu(self.conv2(x)))

        x = self.pool(self.relu(self.conv3(x)))

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x
