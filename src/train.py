
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torch.utils.data import (
    DataLoader,
    Subset,
    WeightedRandomSampler
)

from sklearn.model_selection import train_test_split
from tqdm import tqdm

from dataset import BridgeDataset
from model import BridgeGuardCNN


# ==========================================
# 1. BASIC SETTINGS
# ==========================================

EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 0.001

torch.manual_seed(42)


# ==========================================
# 2. LOAD DATASET
# ==========================================

dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

print("Total images:", len(dataset))


# ==========================================
# 3. SPLIT DATASET
# ==========================================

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

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ==========================================
# 4. CALCULATE CLASS WEIGHTS
# ==========================================

train_labels = [labels[i] for i in train_indices]

class_counts = torch.bincount(
    torch.tensor(train_labels),
    minlength=2
)

class_weights = (
    len(train_labels) / (2.0 * class_counts.float())
)

print("\nClass counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())


# ==========================================
# 5. WEIGHTED RANDOM SAMPLER
# ==========================================

sample_weights = [
    class_weights[label].item()
    for label in train_labels
]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

print("\nWeightedRandomSampler enabled!")


# ==========================================
# 6. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 7. CREATE CNN MODEL
# ==========================================

model = BridgeGuardCNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 8. MODEL CHECKPOINT SETTINGS
# ==========================================

Path("models").mkdir(exist_ok=True)

best_val_loss = float("inf")

checkpoint_path = "models/bridgeguard_sampler_only_best.pth"

# ==========================================
# 9. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, actual_labels in progress_bar:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, actual_labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * images.size(0)

    train_loss /= len(train_dataset)


    # ======================================
    # 10. VALIDATION
    # ======================================

    model.eval()

    val_loss = 0.0
    correct = 0

    with torch.no_grad():

        for images, actual_labels in val_loader:

            outputs = model(images)

            loss = criterion(outputs, actual_labels)

            val_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == actual_labels
            ).sum().item()

    val_loss /= len(val_dataset)

    val_accuracy = correct / len(val_dataset)


    # ======================================
    # 11. DISPLAY RESULTS
    # ======================================

    print(f"\nEpoch: {epoch + 1}/{EPOCHS}")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")

    print(
        f"Validation Accuracy: {val_accuracy * 100:.2f}%"
    )


    # ======================================
    # 12. SAVE BEST MODEL
    # ======================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "class_weights": class_weights
            },
            checkpoint_path
        )

print("Best sampler-only model saved!")

# ==========================================
# 13. TRAINING COMPLETED
# ==========================================

print("\nTraining completed!")

print("Best validation loss:", best_val_loss)

print("Saved model:", checkpoint_path)
