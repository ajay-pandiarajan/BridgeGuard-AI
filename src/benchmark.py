import time
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from dataset import BridgeDataset
from model import BridgeGuardCNN
from config import DATASET_PATH, CHECKPOINT_PATH, DEVICE, RANDOM_SEED

# Load dataset & recreate the exact test split
dataset = BridgeDataset(DATASET_PATH)
labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

_, temp_idx = train_test_split(indices, test_size=0.30, random_state=RANDOM_SEED, stratify=labels)
temp_labels = [labels[i] for i in temp_idx]
_, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels)

test_loader = DataLoader(Subset(dataset, test_idx), batch_size=32, shuffle=False, num_workers=0)

# Load model
model = BridgeGuardCNN().to(DEVICE)
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Benchmark accuracy & speed
preds, actuals = [], []
start = time.perf_counter()

with torch.no_grad():
    for imgs, lbls in test_loader:
        imgs = imgs.to(DEVICE)
        out = model(imgs)
        preds.extend(torch.argmax(out, dim=1).cpu().tolist())
        actuals.extend(lbls.tolist())

elapsed = time.perf_counter() - start
n_images = len(test_idx)

acc = accuracy_score(actuals, preds)
prec, rec, f1, _ = precision_recall_fscore_support(actuals, preds, average="binary")
cm = confusion_matrix(actuals, preds)

print("\n=== BRIDGEGUARD AI EFFICIENCY REPORT ===")
print(f"Device              : {DEVICE}")
print(f"Test Images         : {n_images}")
print(f"Total Eval Time     : {elapsed:.2f} s ({(elapsed / n_images) * 1000:.2f} ms/image)")
print(f"Throughput          : {n_images / elapsed:.1f} images/sec")
print(f"Accuracy            : {acc * 100:.2f}%")
print(f"Crack Precision     : {prec * 100:.2f}%")
print(f"Crack Recall        : {rec * 100:.2f}%")
print(f"Crack F1-Score      : {f1 * 100:.2f}%")
print(f"\nConfusion Matrix:\n{cm}")
