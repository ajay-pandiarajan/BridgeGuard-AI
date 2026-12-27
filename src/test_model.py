
import torch
from model import BridgeGuardCNN

# Create model
model = BridgeGuardCNN()

# Create a sample input image
sample = torch.randn(1, 3, 128, 128)

# Pass image through CNN
output = model(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)
print("Model output:", output)

# Get predicted class
prediction = torch.argmax(output, dim=1)

print("Predicted class:", prediction.item())
