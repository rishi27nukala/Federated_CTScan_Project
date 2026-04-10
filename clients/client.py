import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class FederatedClient:
    def __init__(self, client_id, data_path, device):
        self.client_id = client_id
        self.data_path = data_path
        self.device = device

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),  
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )        
        ])

        self.dataset = datasets.ImageFolder(self.data_path, transform=self.transform)
        self.loader = DataLoader(self.dataset, batch_size=32, shuffle=True)

    def train(self, model, epochs=1, lr=0.0001):
        model.to(self.device)
        model.train()

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay = 1e-4)

        total_loss = 0

        for epoch in range(epochs):
            for images, labels in self.loader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

        return model.state_dict(), total_loss