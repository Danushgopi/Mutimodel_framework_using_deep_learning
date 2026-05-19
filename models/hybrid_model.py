import torch
import torch.nn as nn
from models.fusion_model import CrossAttentionFusion

class HybridModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.fusion = CrossAttentionFusion()
        
        # We upgraded the classifier to include BatchNorm and more neurons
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
        fused = self.fusion(tab_feat, img_feat)
        return self.classifier(fused)