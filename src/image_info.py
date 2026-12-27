import cv2
from pathlib import Path

dataset = Path(
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

cracked_folder = dataset / "D" / "CD"
uncracked_folder = dataset / "D" / "UD"

cracked_path = next(cracked_folder.glob("*.jpg"))
uncracked_path = next(uncracked_folder.glob("*.jpg"))

images = {
    "Cracked": cracked_path,
    "Uncracked": uncracked_path
}

for label, path in images.items():

    image = cv2.imread(str(path))

    print("\nClass:", label)
    print("Image path:", path)
    print("Image dimensions:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())