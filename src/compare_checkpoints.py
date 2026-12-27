
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from dataset import BridgeDataset
from model import BridgeGuardCNN
from config import DATASET_PATH, DEVICE, RANDOM_SEED, CLASS_NAMES


# ==========================================
# 1. SETTINGS
# ==========================================

CHECKPOINTS = {
    "Original": Path("models/bridgeguard_best.pth"),
    "Balanced": Path("models/bridgeguard_balanced_best.pth")
}

BATCH_SIZE = 32

Path("outputs").mkdir(exist_ok=True)


# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

print("\nLoading dataset...")

dataset = BridgeDataset(DATASET_PATH)

labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

_, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=labels
)

temp_labels = [labels[i] for i in temp_indices]

_, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_labels
)

test_dataset = Subset(dataset, test_indices)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Total dataset:", len(dataset))
print("Test images:", len(test_dataset))
print("Device:", DEVICE)


# ==========================================
# 3. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, checkpoint_path):

    print(f"\nEvaluating {name} model...")

    model = BridgeGuardCNN().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []
    actuals = []

    # Warm-up
    with torch.no_grad():
        for images, _ in test_loader:
            model(images.to(DEVICE))
            break

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():

        for images, labels_batch in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            predictions.extend(preds.cpu().tolist())
            actuals.extend(labels_batch.tolist())

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    accuracy = accuracy_score(actuals, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            actuals,
            predictions,
            average="binary",
            pos_label=1,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        actuals,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        actuals,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    results = {
        "accuracy": round(accuracy * 100, 2),
        "crack_precision": round(precision * 100, 2),
        "crack_recall": round(recall * 100, 2),
        "crack_f1": round(f1 * 100, 2),
        "inference_time_seconds": round(elapsed, 3),
        "milliseconds_per_image": round(
            elapsed / len(actuals) * 1000, 3
        ),
        "throughput": round(len(actuals) / elapsed, 2),
        "confusion_matrix": cm.tolist()
    }

    print("\n", "=" * 45)
    print(name, "MODEL RESULTS")
    print("=" * 45)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")
    print(report)

    return results


# ==========================================
# 4. COMPARE BOTH MODELS
# ==========================================

all_results = {}

for name, checkpoint_path in CHECKPOINTS.items():

    if not checkpoint_path.exists():
        print(f"\nMissing checkpoint: {checkpoint_path}")
        continue

    all_results[name] = evaluate_model(
        name,
        checkpoint_path
    )


# ==========================================
# 5. FINAL COMPARISON
# ==========================================

print("\n\n========== FINAL MODEL COMPARISON ==========")

print(
    f"{'Metric':<25}"
    f"{'Original':<15}"
    f"{'Balanced':<15}"
)

for metric in [
    "accuracy",
    "crack_precision",
    "crack_recall",
    "crack_f1",
    "milliseconds_per_image",
    "throughput"
]:

    original = all_results.get("Original", {}).get(metric, "N/A")
    balanced = all_results.get("Balanced", {}).get(metric, "N/A")

    print(f"{metric:<25}{str(original):<15}{str(balanced):<15}")


# ==========================================
# 6. SAVE RESULTS
# ==========================================

with open("outputs/model_comparison.json", "w") as f:
    json.dump(all_results, f, indent=4)

print("\nComparison saved to outputs/model_comparison.json")
print("\nEvaluation completed!")
