
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from dataset import BridgeDataset

dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

# Get labels
labels = [label for _, label in dataset.samples]
indices = list(range(len(dataset)))

# Split dataset
train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

temp_labels = [labels[i] for i in temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

# Create subsets
train_dataset = Subset(dataset, train_idx)
val_dataset = Subset(dataset, val_idx)
test_dataset = Subset(dataset, test_idx)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

# Check batches
images, labels = next(iter(train_loader))

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

print("Training image shape:", images.shape)
print("Training labels:", labels.tolist())
