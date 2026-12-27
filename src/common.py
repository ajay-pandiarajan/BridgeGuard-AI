"""Shared settings, data split, transforms and model for the v3 pipeline."""
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
CHECKPOINT = ROOT / "models/bridgeguard_v3.pth"
LAST_CHECKPOINT = ROOT / "models/bridgeguard_v3_last.pth"
IMAGE_SIZE = 224
SEED = 42
CLASS_NAMES = ["Uncracked", "Cracked"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), _NORMALIZE])
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), _NORMALIZE])


def list_samples(data_dir=DATA_DIR):
    """Return (paths, labels, groups). A group is one original photograph."""
    paths, labels, groups = [], [], []
    for surface in "DPW":
        for prefix, label in (("C", 1), ("U", 0)):
            for p in sorted((Path(data_dir) / surface / (prefix + surface)).glob("*.jpg")):
                paths.append(p)
                labels.append(label)
                groups.append(f"{surface}_{p.stem.split('-')[0]}")
    if not paths:
        raise SystemExit(f"No images found in {data_dir}")
    return paths, labels, groups


def split_indices(labels, groups):
    """About 70/15/15. Patches of one photo never appear in two splits."""
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    split = {"train": [], "val": [], "test": []}
    for k, (_, idx) in enumerate(folds.split(labels, labels, groups)):
        name = "test" if k < 3 else "val" if k < 6 else "train"
        split[name].extend(idx.tolist())
    return split


class CrackDataset(Dataset):
    def __init__(self, paths, labels, indices, transform):
        self.items = [(paths[i], labels[i]) for i in indices]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def build_model(pretrained=False):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    return model


def load_trained(path=CHECKPOINT):
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Run: python src/train_v3.py")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = build_model().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["threshold"]


@torch.no_grad()
def predict_probs(model, loader):
    """Crack probability and true label for every image in the loader."""
    model.eval()
    probs, actual = [], []
    for images, labels in loader:
        out = model(images.to(DEVICE))
        probs.extend(torch.softmax(out, dim=1)[:, 1].cpu().tolist())
        actual.extend(labels.tolist())
    return probs, actual
