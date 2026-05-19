import torch.nn as nn
from torchvision import models

class ImageNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Use updated weight parameter for newer Torch versions
        self.model = models.vit_b_16(weights='IMAGENET1K_V1')
        
        # Explicitly ensure the ViT can learn from your images
        for param in self.model.parameters():
            param.requires_grad = True
            
        # Identity removes the final ImageNet classification layer
        self.model.heads = nn.Identity()
        
        # Add projection layer to reduce to 256 dimensions for fusion
        self.fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        vit_out = self.model(x)
        return self.fc(vit_out)