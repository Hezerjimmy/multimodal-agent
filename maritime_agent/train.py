import torch

from models.visual_encoder import VisualEncoder
from models.ais_encoder import AISEncoder
from models.ahscl_fusion import AHSCLFusion


visual_model = VisualEncoder()
ais_model = AISEncoder()
fusion_model = AHSCLFusion()

optimizer = torch.optim.Adam(
    list(visual_model.parameters()) +
    list(ais_model.parameters()) +
    list(fusion_model.parameters()),
    lr=1e-4
)

print('Training framework initialized.')
