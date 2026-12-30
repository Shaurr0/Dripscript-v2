"""Lightweight garment parser shared by training and CPU inference."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small

SIZE = (128, 192)
VERSION = "atr-mobile-fpn-v1"


def conv(inputs, channels, kernel=3):
    return nn.Sequential(nn.Conv2d(inputs, channels, kernel, padding=kernel//2, bias=False),
                         nn.BatchNorm2d(channels), nn.ReLU(inplace=True))


class Parser(nn.Module):
    def __init__(self, pretrained=None, classes=4):
        super().__init__()
        mobile = mobilenet_v3_small(weights=None)
        if pretrained:
            mobile.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
        self.encoder = mobile.features[:12]
        self.maps = nn.ModuleList(conv(c, 32, 1) for c in (16,24,48,96))
        self.fuse = nn.Sequential(conv(128,64),nn.Dropout2d(.1),conv(64,32),nn.Conv2d(32,classes,1))
        for name,values in (("mean",[.485,.456,.406]),("std",[.229,.224,.225])):
            self.register_buffer(name,torch.tensor(values).view(1,3,1,1))

    def forward(self, pixels):
        x = (pixels-self.mean)/self.std
        levels = []
        for i,layer in enumerate(self.encoder):
            x = layer(x)
            if i in (1,3,8,11):
                levels.append(x)
        maps = [F.interpolate(layer(feature),size=levels[0].shape[-2:],mode="bilinear",align_corners=False)
                for layer,feature in zip(self.maps,levels)]
        logits = self.fuse(torch.cat(maps,dim=1))
        return F.interpolate(logits,size=pixels.shape[-2:],mode="bilinear",align_corners=False)
