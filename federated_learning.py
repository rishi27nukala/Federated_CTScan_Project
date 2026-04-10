import torch
import os
import copy   # IMPORTANT

from models.resnet18_model import get_resnet18_model
from clients.client import FederatedClient
from server.server import federated_averaging

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ----------------------------
# EVALUATION FUNCTION
# ----------------------------
def evaluate(model, test_path, device):
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),  
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_dataset = datasets.ImageFolder(test_path, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# ----------------------------
# DEVICE
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ----------------------------
# DATA PATHS
# ----------------------------
MODE = "iid"  
BASE_PATH = f"dataset/federated/{MODE}"

client_paths = [
    os.path.join(BASE_PATH, "client1", "train"),
    os.path.join(BASE_PATH, "client2", "train"),
    os.path.join(BASE_PATH, "client3", "train"),
]


# ----------------------------
# INITIALIZE GLOBAL MODEL
# ----------------------------
global_model = get_resnet18_model(num_classes=4).to(device)  # FIXED


# ----------------------------
# CREATE CLIENT OBJECTS
# ----------------------------
clients = []
for i, path in enumerate(client_paths):
    client = FederatedClient(
        client_id=f"client{i+1}",
        data_path=path,
        device=device
    )
    clients.append(client)


# ----------------------------
# FEDERATED TRAINING
# ----------------------------
rounds = 15
local_epochs = 2

for round_num in range(rounds):
    print(f"\n--- Federated Round {round_num+1} ---")

    client_weights = []

    for client in clients:
        print(f"Training {client.client_id}...")

        # ⭐ VERY IMPORTANT: send copy
        local_model = copy.deepcopy(global_model)

        weights, loss = client.train(local_model, epochs=local_epochs)
        client_weights.append(weights)

        print(f"{client.client_id} Loss: {loss:.4f}")

    # Federated Averaging
    global_model = federated_averaging(global_model, client_weights)
    print("Global model updated.")

    test_accuracy = evaluate(global_model, "dataset/global_test", device)
    print(f"Global Test Accuracy: {test_accuracy:.2f}%")

print("\nFederated Training Completed.")