
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from dataset import BridgeDataset
from model import BridgeGuardCNN

# ==========================================
# 1. SETTINGS
# ==========================================

DATASET_PATH = "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS = {
    "Original": "models/bridgeguard_best.pth",
    "Balanced": "models/bridgeguard_balanced_best.pth"
}

# ==========================================
# 2. LOAD DATASET AND SAME SPLIT
# ==========================================

dataset = BridgeDataset(DATASET_PATH)

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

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

val_dataset = Subset(dataset, val_indices)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Validation images:", len(val_dataset))
print("Device:", DEVICE)

# ==========================================
# 3. LOAD VALIDATION LABELS
# ==========================================

actual_labels = []
for _, batch_labels in val_loader:
    actual_labels.extend(batch_labels.numpy())

actual_labels = np.array(actual_labels)

# ==========================================
# 4. EVALUATE CHECKPOINTS
# ==========================================

thresholds = np.arange(0.10, 0.91, 0.05)

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("=" * 55)

    model = BridgeGuardCNN().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probabilities = []

    with torch.no_grad():
        for images, _ in val_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            probabilities.extend(probs[:, 1].cpu().numpy())

    probabilities = np.array(probabilities)

    print("Mean crack probability:", round(float(probabilities.mean()), 4))
    print("Min probability:", round(float(probabilities.min()), 4))
    print("Max probability:", round(float(probabilities.max()), 4))

    print("\nThreshold | Accuracy | Precision | Recall | F1")
    print("-" * 55)

    best_f1 = -1
    best_threshold = 0.5

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        accuracy = accuracy_score(actual_labels, predictions)
        precision = precision_score(actual_labels, predictions, zero_division=0)
        recall = recall_score(actual_labels, predictions, zero_division=0)
        f1 = f1_score(actual_labels, predictions, zero_division=0)

        print(
            f"{threshold:.2f}      | "
            f"{accuracy:.4f}   | "
            f"{precision:.4f}    | "
            f"{recall:.4f} | "
            f"{f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("\nBest F1 threshold:", round(float(best_threshold), 2))
    print("Best validation F1:", round(float(best_f1), 4))

print("\nThreshold analysis completed!")
