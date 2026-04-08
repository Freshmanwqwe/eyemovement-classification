import torch
from torch import nn

class ModelSingle(nn.Module):
    def __init__(self, in_sz, out_sz):
        super(ModelSingle, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_sz, 32),
            nn.ReLU(),
            nn.Linear(32, out_sz),
        )
        
    def forward(self, x):
        return self.layer(x)
    