"""Training losses.

    bce        pixel-wise binary cross-entropy against the true slice (soft targets)
    dice       overlap loss; keeps a thin ring from losing to the all-dark background
    physics    autocorrelate the PREDICTED slice and compare with the INPUT QPI.
               Needs no true slice, so it is the loss for physics-only training.

Penalties (need no true slice either; they add what the QPI cannot see):
    sparsity   mean brightness of the prediction -> thinner rings, fewer lit pixels
    peak       (max - 1)^2 per image: real slices peak at exactly 1, so the model
               can't satisfy `sparsity` by just dimming everything
    tv         total variation (mean |neighbour difference|) -> smooth, less jagged edges
    support    brightness where the input QPI is ~0. With E(k) = E(-k) the QPI always
               reaches twice as far as the slice, and on the ML grid (QPI window = 2x
               slice window, same pixels) that means: QPI dark at a pixel -> slice dark there.
    symmetry   the slice should look the same flipped through k = 0: p(k) = p(-k).
               Time-reversal symmetry (no magnetic field) guarantees E(k) = E(-k) for ANY
               material, so this holds for circles, ellipses and graphene's K/K' pockets
               alike. The QPI cannot see where the pattern sits (sliding it leaves the QPI
               unchanged); this term anchors it to k = 0 without assuming any shape.
"""
import math
import torch
import torch.nn.functional as F

from .data import transform_input
from .metrics import flip_shift


def autocorr_normalised(p):
    """Torch version of ml.metrics.qpi_of_slice. p: (B, 1, n, n) -> (B, 1, n, n), C(0) = 1."""
    n = p.shape[-1]
    spec = torch.fft.rfft2(p, s=(2 * n, 2 * n))
    C = torch.fft.irfft2(spec.real ** 2 + spec.imag ** 2, s=(2 * n, 2 * n))
    C = torch.fft.fftshift(C, dim=(-2, -1))
    c0 = C[..., n, n].clamp_min(1e-12)
    C = C / c0[..., None, None]
    return F.avg_pool2d(C, 2)


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum(dim=(1, 2, 3))
    total = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (total + eps)).mean()


def sparsity_penalty(p):
    return p.mean()


def peak_penalty(p):
    return ((p.amax(dim=(1, 2, 3)) - 1) ** 2).mean()


def tv_penalty(p):
    dx = (p[..., :, 1:] - p[..., :, :-1]).abs().mean()
    dy = (p[..., 1:, :] - p[..., :-1, :]).abs().mean()
    return dx + dy


def support_penalty(p, x_raw, threshold=0.01):
    outside = (x_raw < threshold).float()      # where the input QPI is (almost) dark
    return (p * outside).mean()


def flip_through_zero(p, k_axis):
    """p(-k) for images p (..., n, n) on the grid k_axis (both axes).

    Flip the image, then slide it by the leftover fraction of a pixel. The slide is done
    in Fourier space (multiply by a phase), which is exact between pixels."""
    g = torch.flip(p, dims=(-2, -1))
    delta = flip_shift(k_axis)
    if abs(delta) < 1e-9:
        return g
    n = p.shape[-1]
    f = torch.fft.fftfreq(n, device=p.device, dtype=torch.float32)
    ph = torch.exp(2j * math.pi * f * delta)                 # slide by delta pixels
    G = torch.fft.fft2(g) * ph[:, None] * ph[None, :]
    return torch.fft.ifft2(G).real


def symmetry_penalty(p, k_axis):
    return ((p - flip_through_zero(p, k_axis)) ** 2).mean()


def compute_loss(logits, y, x_raw, weights, transform="sqrt", support_threshold=0.01,
                 k_axis=None):
    """Weighted sum of the active terms. Returns (total, {term: value})."""
    parts = {}
    p = torch.sigmoid(logits)
    if weights.get("bce", 0):
        parts["bce"] = F.binary_cross_entropy_with_logits(logits, y)
    if weights.get("dice", 0):
        parts["dice"] = dice_loss(p, y)
    if weights.get("physics", 0):
        pred_qpi = transform_input(autocorr_normalised(p), transform)
        parts["physics"] = F.mse_loss(pred_qpi, transform_input(x_raw, transform))
    if weights.get("sparsity", 0):
        parts["sparsity"] = sparsity_penalty(p)
    if weights.get("peak", 0):
        parts["peak"] = peak_penalty(p)
    if weights.get("tv", 0):
        parts["tv"] = tv_penalty(p)
    if weights.get("support", 0):
        parts["support"] = support_penalty(p, x_raw, support_threshold)
    if weights.get("symmetry", 0):
        if k_axis is None:
            raise ValueError("the symmetry term needs k_axis")
        parts["symmetry"] = symmetry_penalty(p, k_axis)
    if not parts:
        raise ValueError("all loss weights are zero")
    total = sum(weights[k] * v for k, v in parts.items())
    return total, parts
