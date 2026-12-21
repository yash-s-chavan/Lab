"""Training losses.

    bce        pixel-wise binary cross-entropy against the true slice (soft targets)
    dice       overlap loss; keeps a thin ring from losing to the all-dark background
    physics    autocorrelate the PREDICTED slice and compare with the INPUT QPI.
               Needs no true slice, so it is the loss for physics-only training.
"""
import torch
import torch.nn.functional as F

from .data import transform_input
from .model import to_slice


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


def compute_loss(logits, y, x_raw, weights, transform="sqrt", peak_normalise=False):
    """Weighted sum of the active terms. Returns (total, {term: value})."""
    parts = {}
    p = to_slice(logits, peak_normalise)
    if weights.get("bce", 0):
        parts["bce"] = F.binary_cross_entropy_with_logits(logits, y)
    if weights.get("dice", 0):
        parts["dice"] = dice_loss(p, y)
    if weights.get("physics", 0):
        pred_qpi = transform_input(autocorr_normalised(p), transform)
        parts["physics"] = F.mse_loss(pred_qpi, transform_input(x_raw, transform))
    if not parts:
        raise ValueError("all loss weights are zero")
    total = sum(weights[k] * v for k, v in parts.items())
    return total, parts
