"""A small U-Net: QPI map (1 x n x n) in, slice logits (1 x n x n) out.

Left side: conv blocks + max-pool, n -> n/2 -> ... (pattern finding).
Right side: transposed conv back up, concatenating the matching left-side features
(skip connections carry fine detail, e.g. exactly where a thin ring sits).
"""
import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_channels=16, depth=4):
        super().__init__()
        chs = [base_channels * 2 ** i for i in range(depth + 1)]   # e.g. 16, 32, 64, 128, 256
        self.downs = nn.ModuleList()
        c = in_ch
        for ch in chs[:-1]:
            self.downs.append(DoubleConv(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottom = DoubleConv(chs[-2], chs[-1])
        self.ups, self.up_convs = nn.ModuleList(), nn.ModuleList()
        for ch in reversed(chs[:-1]):
            self.ups.append(nn.ConvTranspose2d(ch * 2, ch, 2, stride=2))
            self.up_convs.append(DoubleConv(ch * 2, ch))
        self.head = nn.Conv2d(chs[0], out_ch, 1)
        self.depth = depth

    def forward(self, x):
        if x.shape[-1] % 2 ** self.depth:
            raise ValueError(f"input size must be divisible by {2 ** self.depth}")
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = conv(torch.cat([skip, up(x)], dim=1))
        return self.head(x)          # logits; apply sigmoid for a slice in [0, 1]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
