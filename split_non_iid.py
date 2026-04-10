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
# HOSPITAL DISTRIBUTION
# -----------------------------
distribution = {
    "normal": {
        "client1": 0.6,
        "client2": 0.2,
        "client3": 0.2,
    },
    "adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib": {
        "client1": 0.2,
        "client2": 0.6,
        "client3": 0.2,
    },
    "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa": {
        "client1": 0.15,
        "client2": 0.15,
        "client3": 0.7,
    },
    "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa": {
        "client1": 0.15,
        "client2": 0.25,
        "client3": 0.6,
    },
}

# -----------------------------
# CREATE CLIENT TRAIN FOLDERS
# -----------------------------
def create_folders():
    for client in clients:
        for class_name in distribution.keys():
            path = FED_DIR / client / "train" / class_name
            os.makedirs(path, exist_ok=True)

# -----------------------------
# SPLIT FUNCTION
# -----------------------------
def split_data():
    for class_name in distribution.keys():
        class_path = SOURCE_DIR / class_name
        images = os.listdir(class_path)
        random.shuffle(images)

        total = len(images)

        start = 0
        for client in clients:
            ratio = distribution[class_name][client]
            count = int(total * ratio)

            selected_images = images[start:start + count]
            start += count

            for img in selected_images:
                src = class_path / img
                dst = FED_DIR / client / "train" / class_name / img
                shutil.copy(src, dst)

    print("✅ Non-IID Hospital Split Completed Successfully!")

# -----------------------------
if __name__ == "__main__":
    create_folders()
    split_data()