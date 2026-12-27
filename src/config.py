from pathlib import Path
import torch

DATASET_PATH = Path("datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018")
MODELS_DIR = Path("models")
CHECKPOINT_PATH = MODELS_DIR / "bridgeguard_best.pth"

IMAGE_SIZE = 128
BATCH_SIZE = 32          # drop to 8 or 16 if CPU RAM is tight
EPOCHS = 10
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Uncracked", "Cracked"]
