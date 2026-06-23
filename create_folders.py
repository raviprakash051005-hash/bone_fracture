import os

folders = [
    "sample_data/train/normal",
    "sample_data/train/fractured",
    "sample_data/valid/normal",
    "sample_data/valid/fractured"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Folders created successfully.")
