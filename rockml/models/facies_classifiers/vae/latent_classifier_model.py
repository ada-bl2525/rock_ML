import torch.nn as nn


class LatentClassifier(nn.Module):
    def __init__(self, latent_size, n_classes, hidden=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, z):
        return self.net(z)
