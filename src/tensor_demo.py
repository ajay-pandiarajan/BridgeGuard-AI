import cv2
import torch
from pathlib import Path

dataset = Path(
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

image_path = next((dataset / "D" / "CD").glob("*.jpg"))

# Read image
image = cv2.imread(str(image_path))

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert NumPy image into PyTorch tensor
tensor = torch.from_numpy(image)

# Change dimensions: HWC to CHW
tensor = tensor.permute(2, 0, 1)

# Convert pixel values from 0-255 to 0-1
tensor = tensor.float() / 255.0

print("Original image shape:", image.shape)
print("Tensor shape:", tensor.shape)
print("Tensor data type:", tensor.dtype)
print("Minimum value:", tensor.min().item())
print("Maximum value:", tensor.max().item())