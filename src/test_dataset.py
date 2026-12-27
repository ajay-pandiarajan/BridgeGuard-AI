
from dataset import BridgeDataset

dataset_path = (
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

dataset = BridgeDataset(dataset_path)

print("Total images:", len(dataset))

image, label = dataset[0]

print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Label:", label.item())
