import os
import random
import shutil
from pathlib import Path

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = Path("dataset")
SOURCE_DIR = BASE_DIR / "original" / "train"
FED_DIR = BASE_DIR / "federated"


clients = ["client1", "client2", "client3"]

# -----------------------------
# CREATE FOLDERS
# -----------------------------
def create_folders():
    for client in clients:
        for class_name in os.listdir(SOURCE_DIR):
            path = FED_DIR / client / "train" / class_name
            os.makedirs(path, exist_ok=True)

# -----------------------------
# IID SPLIT
# -----------------------------
def split_iid():
    for class_name in os.listdir(SOURCE_DIR):
        class_path = SOURCE_DIR / class_name
        images = os.listdir(class_path)
        random.shuffle(images)

        total = len(images)
        per_client = total // len(clients)

        for i, client in enumerate(clients):
            start = i * per_client
            end = (i + 1) * per_client if i != len(clients) - 1 else total
            selected_images = images[start:end]

            for img in selected_images:
                src = class_path / img
                dst = FED_DIR / client / "train" / class_name / img
                shutil.copy(src, dst)

    print("✅ IID Split Completed Successfully!")

# -----------------------------
if __name__ == "__main__":
    create_folders()
    split_iid()