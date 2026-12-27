
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from dataset import BridgeDataset
from model import BridgeGuardCNN


# 1. Load dataset
dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

# 2. Create training split
train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

train_dataset = torch.utils.data.Subset(
    dataset, train_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

# 3. Calculate class weights
train_labels = [labels[i] for i in train_indices]

class_counts = torch.bincount(
    torch.tensor(train_labels),
    minlength=2
)

class_weights = len(train_labels) / (2.0 * class_counts.float())

print("Class counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())

# 4. Create CNN
model = BridgeGuardCNN()

# 5. Define loss function
criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

# 6. Define optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# 7. Get one batch
images, actual_labels = next(iter(train_loader))

# 8. Training mode
model.train()

# 9. Clear previous gradients
optimizer.zero_grad()

# 10. Predict
outputs = model(images)

# 11. Calculate loss
loss = criterion(outputs, actual_labels)

# 12. Backpropagation
loss.backward()

# 13. Update weights
optimizer.step()

print("\nTraining step successful!")
print("Input shape:", images.shape)
print("Output shape:", outputs.shape)
print("Loss:", loss.item())
print("Actual labels:", actual_labels.tolist())
