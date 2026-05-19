import torch
import torch.nn as nn

class CrossAttentionFusion(nn.Module):
    def __init__(self, tab_dim=64, img_dim=256, embed_dim=128):
        super().__init__()
        self.q = nn.Linear(tab_dim, embed_dim)
        self.k = nn.Linear(img_dim, embed_dim)
        self.v = nn.Linear(img_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tab_feat, img_feat):
        # Add sequence dimension for MultiheadAttention [Batch, Seq_Len, Dim]
        query = self.q(tab_feat).unsqueeze(1) 
        key = self.k(img_feat).unsqueeze(1)
        value = self.v(img_feat).unsqueeze(1)
        
        attn_out, _ = self.attn(query, key, value)
        return self.norm(attn_out.squeeze(1))