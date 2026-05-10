import torch
import torch.nn as nn
import torch.nn.functional as F


class AHSCLFusion(nn.Module):

    def __init__(self, visual_dim=768, ais_dim=256):
        super().__init__()

        self.visual_proj = nn.Linear(visual_dim, 512)
        self.ais_proj = nn.Linear(ais_dim, 512)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            batch_first=True
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256)
        )

    def contrastive_loss(self, visual_feat, ais_feat):

        visual_feat = F.normalize(visual_feat, dim=-1)
        ais_feat = F.normalize(ais_feat, dim=-1)

        similarity = torch.matmul(
            visual_feat,
            ais_feat.T
        )

        labels = torch.arange(similarity.size(0)).to(similarity.device)

        loss = F.cross_entropy(similarity, labels)

        return loss

    def hallucination_score(self, visual_feat, ais_feat):

        cosine = F.cosine_similarity(
            visual_feat,
            ais_feat,
            dim=-1
        )

        hallucination = 1 - cosine

        return hallucination

    def forward(self, visual_feat, ais_feat):

        v = self.visual_proj(visual_feat)
        a = self.ais_proj(ais_feat)

        v_seq = v.unsqueeze(1)
        a_seq = a.unsqueeze(1)

        attended, _ = self.cross_attention(
            v_seq,
            a_seq,
            a_seq
        )

        attended = attended.squeeze(1)

        fusion = torch.cat([attended, a], dim=-1)

        fused_feature = self.fusion_head(fusion)

        hallucination = self.hallucination_score(v, a)

        return fused_feature, hallucination
