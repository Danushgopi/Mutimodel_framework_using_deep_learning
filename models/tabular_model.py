import torch
import torch.nn as nn
from pytorch_tabnet.tab_network import TabNetEncoder

class TabularNet(nn.Module):
    def __init__(self, input_dim=11, device='cuda'):
        super().__init__()
        self.device = device
        self.tabnet = TabNetEncoder(
            input_dim=input_dim, 
            output_dim=64, 
            n_d=64, 
            n_a=64, 
            n_steps=3, 
            gamma=1.5
        )
        self.tabnet.to(self.device)

    def forward(self, x):
        # Force move internal matrices to GPU to prevent device mismatch errors
        for module in self.tabnet.modules():
            if hasattr(module, 'group_attention_matrix'):
                module.group_attention_matrix = module.group_attention_matrix.to(x.device)
        
        x = x.to(self.device).float()
        res = self.tabnet(x)
        
        # FIX: TabNet returns [features, loss]. We must return ONLY the tensor (index 0).
        if isinstance(res, (list, tuple)):
            return res[0]
        return res