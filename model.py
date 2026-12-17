# SPDX-License-Identifier: GPL-3.0-or-later
import torch
from torch import nn
from common import PLANES

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.ReLU(),
                                nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x): return torch.relu(x+self.conv(x))

class JanggiNet(nn.Module):
    def __init__(self,channels=96,blocks=6):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(PLANES,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU())
        self.tower=nn.Sequential(*(Block(channels) for _ in range(blocks)))
        # Learned pairwise from/to score for all 90x90 actions (including pass).
        self.q=nn.Conv2d(channels,32,1)
        self.k=nn.Conv2d(channels,32,1)
        self.source=nn.Conv2d(channels,1,1)
        self.target=nn.Conv2d(channels,1,1)
        self.value=nn.Sequential(nn.Conv2d(channels,8,1),nn.ReLU(),nn.Flatten(),nn.Linear(720,128),nn.ReLU(),nn.Linear(128,3))
    def forward(self,x):
        x=self.tower(self.stem(x))
        q=self.q(x).flatten(2);k=self.k(x).flatten(2)
        logits=(q.transpose(1,2)@k)/32**.5
        logits=logits+self.source(x).flatten(2).transpose(1,2)+self.target(x).flatten(2)
        return logits.flatten(1),self.value(x)

def load_model(path,device):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state.get("format")!=1: raise ValueError("unsupported checkpoint")
    net=JanggiNet(**state["arch"]).to(device)
    net.load_state_dict(state["model"])
    return net,state
