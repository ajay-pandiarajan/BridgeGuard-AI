
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from tqdm import tqdm

from dataset import BridgeDataset
from model import BridgeGuardCNN
import config


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

SEED = config.RANDOM_SEED

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. EXPERIMENT SETTINGS
# ==========================================

EPOCHS = 5
BATCH_SIZE = config.BATCH_SIZE
LEARNING_RATE = config.LEARNING_RATE
DEVICE = config.DEVICE

EXPERIMENTS = [
    "normal",
    "sampler",
    "class_weight"
]

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)


# ==========================================
# 3. LOAD DATASET
# ==========================================

dataset = BridgeDataset(str(config.DATASET_PATH))

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

print("Total images:", len(dataset))


# ==========================================
# 4. STRATIFIED DATA SPLIT
# ==========================================

train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

temp_labels = [labels[i] for i in temp_indices]

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images reserved:", len(test_indices))


# ==========================================
# 5. CLASS COUNTS AND WEIGHTS
# ==========================================

train_labels = [labels[i] for i in train_indices]

class_counts = torch.bincount(
    torch.tensor(train_labels),
    minlength=2
)

class_weights = (
    len(train_labels) / (2.0 * class_counts.float())
).to(DEVICE)

print("Class counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())


# ==========================================
# 6. VALIDATION LOADER
# ==========================================

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Same unweighted validation loss for all experiments
val_criterion = nn.CrossEntropyLoss()


# ==========================================
# 7. TRAINING FUNCTION
# ==========================================

def train_experiment(experiment):

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment.upper())
    print("=" * 60)

    # Reset seed for comparable initialization
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = BridgeGuardCNN().to(DEVICE)

    # Training loss
    if experiment == "class_weight":

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

    else:

        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------
    # CREATE TRAINING LOADER
    # --------------------------------------

    if experiment == "sampler":

        sample_weights = [
            class_weights[label].item()
            for label in train_labels
        ]

        generator = torch.Generator()
        generator.manual_seed(SEED)

        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0
        )

    else:

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

    # --------------------------------------
    # CHECKPOINT SETTINGS
    # --------------------------------------

    best_val_loss = float("inf")
    best_f1 = -1.0

    checkpoint_path = (
        Path("models") / f"bridgeguard_v2_{experiment}.pth"
    )

    history_path = (
        Path("outputs") / f"history_{experiment}.csv"
    )

    # --------------------------------------
    # CSV HISTORY
    # --------------------------------------

    with open(history_path, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "accuracy",
            "precision",
            "recall",
            "f1"
        ])

        # ==================================
        # EPOCH LOOP
        # ==================================

        for epoch in range(EPOCHS):

            # ------------------------------
            # TRAINING
            # ------------------------------

            model.train()
            total_train_loss = 0.0

            progress = tqdm(
                train_loader,
                desc=f"{experiment} Epoch {epoch + 1}/{EPOCHS}"
            )

            for images, actual_labels in progress:

                images = images.to(DEVICE)
                actual_labels = actual_labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(
                    outputs,
                    actual_labels
                )

                loss.backward()
                optimizer.step()

                total_train_loss += (
                    loss.item() * images.size(0)
                )

            train_loss = (
                total_train_loss / len(train_dataset)
            )

            # ------------------------------
            # VALIDATION
            # ------------------------------

            model.eval()

            total_val_loss = 0.0
            all_predictions = []
            all_actual = []

            with torch.no_grad():

                for images, actual_labels in val_loader:

                    images = images.to(DEVICE)
                    actual_labels = actual_labels.to(DEVICE)

                    outputs = model(images)

                    loss = val_criterion(
                        outputs,
                        actual_labels
                    )

                    total_val_loss += (
                        loss.item() * images.size(0)
                    )

                    predictions = torch.argmax(
                        outputs,
                        dim=1
                    )

                    all_predictions.extend(
                        predictions.cpu().tolist()
                    )

                    all_actual.extend(
                        actual_labels.cpu().tolist()
                    )

            val_loss = (
                total_val_loss / len(val_dataset)
            )

            # ------------------------------
            # METRICS
            # ------------------------------

            accuracy = accuracy_score(
                all_actual,
                all_predictions
            )

            precision = precision_score(
                all_actual,
                all_predictions,
                zero_division=0
            )

            recall = recall_score(
                all_actual,
                all_predictions,
                zero_division=0
            )

            f1 = f1_score(
                all_actual,
                all_predictions,
                zero_division=0
            )

            # ------------------------------
            # DISPLAY RESULTS
            # ------------------------------

            print(f"\nEpoch: {epoch + 1}/{EPOCHS}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Accuracy: {accuracy * 100:.2f}%")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1 Score: {f1:.4f}")

            # ------------------------------
            # SAVE CSV HISTORY
            # ------------------------------

            writer.writerow([
                epoch + 1,
                train_loss,
                val_loss,
                accuracy,
                precision,
                recall,
                f1
            ])

            csvfile.flush()

            # ------------------------------
            # SAVE BEST CHECKPOINT
            # ------------------------------

            if val_loss < best_val_loss:

                best_val_loss = val_loss
                best_f1 = f1

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "val_loss": val_loss,
                        "val_f1": f1,
                        "class_weights": class_weights.cpu(),
                        "experiment": experiment
                    },
                    checkpoint_path
                )

    print("\nExperiment completed:", experiment)
    print("Best validation loss:", best_val_loss)
    print("F1 at best-loss epoch:", best_f1)
    print("Saved:", checkpoint_path)


# ==========================================
# 8. RUN ALL EXPERIMENTS
# ==========================================

for experiment in EXPERIMENTS:

    train_experiment(experiment)

print("\nALL V2 EXPERIMENTS COMPLETED!")
