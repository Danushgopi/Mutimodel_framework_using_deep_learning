import torch
import torch.nn as nn
from torchvision import models
from pytorch_tabnet.tab_network import TabNetEncoder


class TabularNet(nn.Module):
    def __init__(self, input_dim=11):
        super().__init__()
        self.tabnet = TabNetEncoder(
            input_dim=input_dim,
            output_dim=64,
            n_d=64, n_a=64,
            n_steps=3,
            gamma=1.5
        )

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        res = self.tabnet(x)
        # TabNetEncoder returns (output, M_loss) — always unpack safely
        if isinstance(res, (list, tuple)):
            res = res[0]
        # res may still be a list of step outputs — take the last one
        if isinstance(res, (list, tuple)):
            res = res[-1]
        return res


class ImageNet(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        self.model = models.vit_b_16(weights=weights)
        self.model.heads = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return self.fc(self.model(x))


class CrossAttentionFusion(nn.Module):
    def __init__(self, tab_dim=64, img_dim=256, embed_dim=128):
        super().__init__()
        self.q = nn.Linear(tab_dim, embed_dim)
        self.k = nn.Linear(img_dim, embed_dim)
        self.v = nn.Linear(img_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tab_feat, img_feat):
        query = self.q(tab_feat).unsqueeze(1)
        key   = self.k(img_feat).unsqueeze(1)
        value = self.v(img_feat).unsqueeze(1)
        attn_out, _ = self.attn(query, key, value)
        return self.norm((query + attn_out).squeeze(1))


class HybridModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.fusion = CrossAttentionFusion()
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, tab_feat, img_feat):
        # Unpack if TabularNet accidentally passed a tuple through
        if isinstance(tab_feat, (list, tuple)):
            tab_feat = tab_feat[0]
        if isinstance(img_feat, (list, tuple)):
            img_feat = img_feat[0]

        fused = self.fusion(tab_feat, img_feat)
        return self.classifier(fused)