
from sklearn.model_selection import train_test_split
from dataset import BridgeDataset

dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

# Extract labels
labels = [label for _, label in dataset.samples]

# Generate sample indices
indices = list(range(len(dataset)))

# First split: 70% train, 30% temporary
train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

# Second split: 15% validation, 15% test
temp_labels = [labels[i] for i in temp_indices]

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

print("Training images:", len(train_indices))
print("Validation images:", len(val_indices))
print("Testing images:", len(test_indices))

print("Total:", len(train_indices) +
      len(val_indices) + len(test_indices))
