import torch
import torch.nn as nn
from transformers import ViTModel


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = ViTModel.from_pretrained(
            'google/vit-base-patch16-224'
        )

        self.proj = nn.Linear(768, 768)

    def forward(self, x):

        outputs = self.backbone(pixel_values=x)

        cls_feature = outputs.last_hidden_state[:, 0]

        feature = self.proj(cls_feature)

        return feature
