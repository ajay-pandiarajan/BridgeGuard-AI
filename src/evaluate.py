
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from dataset import BridgeDataset
from model import BridgeGuardCNN


# 1. Load dataset
dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))


# 2. Recreate the same dataset split
train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

temp_labels = [labels[i] for i in temp_indices]

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

test_dataset = Subset(dataset, test_indices)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


# 3. Load trained model
model = BridgeGuardCNN()

checkpoint = torch.load(
    "models/bridgeguard_balanced_best.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# 4. Make predictions
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, actual_labels in test_loader:

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.tolist())
        all_labels.extend(actual_labels.tolist())


# 5. Calculate evaluation metrics
accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n========== BRIDGEGUARD AI RESULTS ==========")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Uncracked", "Cracked"],
        digits=4
    )
)


# 6. Confusion Matrix
matrix = confusion_matrix(
    all_labels,
    all_predictions
)

print("\nConfusion Matrix:")
print(matrix)

print("\nEvaluation completed!")
