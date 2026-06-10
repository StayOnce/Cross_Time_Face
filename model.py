import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ResNet50Backbone(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(model.children())[:-1])
        self.embedding = nn.Linear(2048, 512)
        self.bn = nn.BatchNorm1d(512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.embedding(x)
        x = self.bn(x)

        embedding = F.normalize(x, dim=1)

        logits = self.classifier(embedding)

        return embedding, logits