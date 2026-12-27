
from pathlib import Path

# Dataset location
dataset_path = Path(
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

# Folder names and their labels
folder_labels = {
    "CD": 1,
    "UD": 0,
    "CP": 1,
    "UP": 0,
    "CW": 1,
    "UW": 0
}

# Store image paths and labels
samples = []

for folder, label in folder_labels.items():

    # Find the folder location
    if folder in ["CD", "UD"]:
        folder_path = dataset_path / "D" / folder
    elif folder in ["CP", "UP"]:
        folder_path = dataset_path / "P" / folder
    else:
        folder_path = dataset_path / "W" / folder

    # Collect image files
    for image_path in folder_path.glob("*.jpg"):
        samples.append((image_path, label))

# Display results
print("Total images:", len(samples))

print("\nFirst 5 samples:")

for image_path, label in samples[:5]:
    print("Image:", image_path.name, "| Label:", label)
