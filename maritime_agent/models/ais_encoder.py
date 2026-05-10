import torch
import torch.nn as nn


class AISEncoder(nn.Module):

    def __init__(self, input_dim=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256)
        )

    def forward(self, x):
        return self.encoder(x)
