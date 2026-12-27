
from torch.utils.data import DataLoader
from dataset import BridgeDataset

dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

# Load our custom dataset
dataset = BridgeDataset(dataset_path)

# Create DataLoader
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

# Get one batch
images, labels = next(iter(loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)

print("First batch labels:", labels.tolist())
