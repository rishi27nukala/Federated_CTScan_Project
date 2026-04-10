import torch
import torch.nn as nn
import torchvision.models as models


def get_resnet18_model(num_classes=4):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Replace final fully connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model