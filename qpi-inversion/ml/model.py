"""A small U-Net: QPI map (1 x n x n) in, slice logits (1 x n x n) out.

Left side: conv blocks + max-pool, n -> n/2 -> ... (pattern finding).
Right side: transposed conv back up, concatenating the matching left-side features
(skip connections carry fine detail, e.g. exactly where a thin ring sits).

Physics built into the output (no loss weights to tune):
    symmetric       output = average of the raw output and its flip through k = 0, so
                    p(k) = p(-k) exactly. Time-reversal symmetry (no magnetism, no field)
                    gives E(k) = E(-k) for ANY material, real or synthetic. It also stops
                    drift: the QPI can't see where a pattern sits, but a pattern slid away
                    from k = 0 is no longer symmetric. Set False for magnetic materials.
    peak_normalise  slice = sigmoid / its max, so it peaks at 1 like every real slice.
                    The QPI can't see overall brightness, so this only fixes the units.
"""
import math
import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_channels=16, depth=4,
                 symmetric=False, peak_normalise=False, flip_delta=0.0):
        super().__init__()
        self.symmetric = symmetric
        self.peak_normalise = peak_normalise
        self.flip_delta = flip_delta     # from ml.metrics.flip_shift(k_axis)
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
        logits = self.head(x)
        if self.symmetric:
            logits = 0.5 * (logits + flip_through_zero(logits, self.flip_delta))
        return logits                # logits; use to_slice() for the slice


def flip_through_zero(p, delta):
    """p(-k) for images p (..., n, n): flip, then slide by `delta` pixels.

    A plain flip lands a fraction of a pixel off when k = 0 sits between pixels; the
    slide (done in Fourier space by multiplying with a phase) is exact between pixels.
    delta = ml.metrics.flip_shift(k_axis)."""
    g = torch.flip(p, dims=(-2, -1))
    if abs(delta) < 1e-9:
        return g
    n = p.shape[-1]
    f = torch.fft.fftfreq(n, device=p.device, dtype=p.dtype)
    ph = torch.exp(2j * math.pi * f * delta)
    G = torch.fft.fft2(g) * ph[:, None] * ph[None, :]
    return torch.fft.ifft2(G).real.to(p.dtype)


def to_slice(logits, peak_normalise=False):
    """Logits -> slice in [0, 1]; optionally divided by its own max (peaks at exactly 1)."""
    p = torch.sigmoid(logits)
    if peak_normalise:
        p = p / p.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return p


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
