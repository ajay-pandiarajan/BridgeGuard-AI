import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset location
dataset = Path("datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018")

# Select one cracked and one uncracked image
cracked_folder = dataset / "D" / "CD"
uncracked_folder = dataset / "D" / "UD"

cracked_image = next(cracked_folder.glob("*.jpg"))
uncracked_image = next(uncracked_folder.glob("*.jpg"))

# Read images
img1 = cv2.imread(str(cracked_image))
img2 = cv2.imread(str(uncracked_image))

# Convert BGR to RGB
img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

# Display images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title("Cracked Concrete")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title("Uncracked Concrete")
plt.axis("off")

plt.tight_layout()
plt.show()