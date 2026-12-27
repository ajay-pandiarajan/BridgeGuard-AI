from pathlib import Path

dataset_path = Path(
    "datasets/SDNET2018/DATA_Maguire_20180517_ALL/SDNET2018"
)

folders = {
    "CD": "D",
    "UD": "D",
    "CP": "P",
    "UP": "P",
    "CW": "W",
    "UW": "W"
}

cracked_total = 0
uncracked_total = 0

print("\nBRIDGEGUARD AI - DATASET ANALYSIS\n")

for folder, category in folders.items():

    folder_path = dataset_path / category / folder

    images = list(folder_path.glob("*.jpg"))
    count = len(images)

    print(f"{folder}: {count} images")

    if folder in ["CD", "CP", "CW"]:
        cracked_total += count
    else:
        uncracked_total += count

print("\n-----------------------------")
print("Cracked images:", cracked_total)
print("Uncracked images:", uncracked_total)
print("Total images:", cracked_total + uncracked_total)