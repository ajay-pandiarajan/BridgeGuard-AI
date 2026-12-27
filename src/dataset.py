
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
from torchvision import transforms


class BridgeDataset(Dataset):

    def __init__(self, root_dir):

        self.root_dir = Path(root_dir)

        self.folder_labels = {
            "CD": 1,
            "UD": 0,
            "CP": 1,
            "UP": 0,
            "CW": 1,
            "UW": 0
        }

        self.samples = []

        for folder, label in self.folder_labels.items():

            if folder in ["CD", "UD"]:
                folder_path = self.root_dir / "D" / folder

            elif folder in ["CP", "UP"]:
                folder_path = self.root_dir / "P" / folder

            else:
                folder_path = self.root_dir / "W" / folder

            for image_path in folder_path.glob("*.jpg"):
                self.samples.append((image_path, label))

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
