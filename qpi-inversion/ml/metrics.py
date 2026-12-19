"""Per-sample evaluation metrics (numpy only).

    mse            pixel error between predicted and true slice
    iou            overlap of the bright contour (pixels > 0.5) in prediction vs truth
    radius_pred    circle radius read off the prediction (radial-profile peak), 1/Å
    radius_err     (radius_pred - kF) / kF, the physics check (ruler centred on k = 0)
    --- shape-independent (work for any slice: circles, ellipses, graphene pockets) ---
    drift_px       how far (pixels) the prediction must slide to line up best with the true
                   slice (found by cross-correlation). The QPI cannot see position, so a
                   physics-only model can drift; this measures it without assuming a shape.
    iou_aligned, mse_aligned   overlap / pixel error after undoing that slide:
                   "is the shape right, ignoring where it sits?"
    lit_ratio      lit pixels (> 0.5) in prediction / in truth: > 1 = rings too thick,
                   << 1 = dimmed or collapsed
    tv_ratio       total variation (mean jump between neighbouring pixels) of prediction /
                   of truth: > 1 = more jagged or dotted than the real slice
    symmetry_err   mean (p(k) - p(-k))^2: how far the prediction is from the
                   time-reversal rule E(k) = E(-k); symmetry_floor is the same for the TRUE
                   slice (not exactly 0 because of the pixel grid)
    --- circles only (parabolic stage) ---
    radius_err_centred   the same, but the ruler is centred on the prediction's own
                   brightness centre. The QPI cannot see where the contour sits (shifting a
                   slice leaves its QPI unchanged), so this is the fair size check for
                   physics-only models; a shifted ring of the right size scores ~0 here.
    centre_offset  distance of that brightness centre from k = 0, 1/Å (how far it drifted)
    radius_err_floor   the SAME ruler applied to the TRUE slice: (radius_true - kF) / kF.
                   This is the resolution floor: how well radius can be measured on this
                   pixel grid at all. Model error near the floor = model is as good as
                   the image allows.
    consistency    does the prediction's own QPI reproduce the input QPI?
                   (MSE after the input transform; compare with consistency_floor,
                   the same number for the TRUE slice, which is not exactly 0
                   because of grid discretisation)
"""
import numpy as np
from scipy.ndimage import shift as nd_shift

from qpipe.qpi import autocorrelate, block_average, radial_profile
from .data import transform_input


def qpi_of_slice(img):
    """QPI of an ML-size slice, on the same q grid as the input maps (C(0) = 1)."""
    n = img.shape[0]
    C = autocorrelate(img.astype(np.float64))
    c0 = C[n, n]
    if c0 > 0:
        C /= c0
    return block_average(C, n)


def radius_from_slice(img, k):
    """Radius of the brightest ring (radial-profile peak, refined to sub-pixel)."""
    centres, prof = radial_profile(img, k, max_q=np.abs(k).max())
    i = int(np.argmax(prof))
    if 0 < i < len(prof) - 1:
        a, b, c = prof[i - 1], prof[i], prof[i + 1]
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if den != 0 else 0.0
        return centres[i] + np.clip(shift, -0.5, 0.5) * (centres[1] - centres[0])
    return centres[i]


def brightness_centre(img):
    """(row, col) offset of the brightness-weighted centre from the image centre, in pixels."""
    n = img.shape[0]
    w = img.sum()
    if w <= 0:
        return 0.0, 0.0
    rows, cols = np.mgrid[:n, :n]
    return (img * rows).sum() / w - (n - 1) / 2, (img * cols).sum() / w - (n - 1) / 2


def centred(img):
    """The image slid (sub-pixel) so its brightness centre sits at the image centre."""
    dr, dc = brightness_centre(img)
    return nd_shift(img, (-dr, -dc), order=1, mode="constant")


def flip_shift(k_axis):
    """Sub-pixel slide (pixels) that turns a plain image flip into a flip through k = 0.

    A plain flip maps pixel j -> n-1-j. Flipping through k = 0 maps j -> c-j with
    c = -2*k_axis[0]/dk. When k = 0 falls between pixels these differ by a fraction of a
    pixel (on the ML grid: slide by -0.5 px). 0 when k = 0 is exactly mid-grid."""
    k_axis = [float(v) for v in k_axis]
    dk = k_axis[1] - k_axis[0]
    return (len(k_axis) - 1) + 2 * k_axis[0] / dk


def flip_through_zero(img, k_axis):
    """img(-k): flip, then slide by the leftover fraction of a pixel (exact, via Fourier phase)."""
    g = img[::-1, ::-1]
    delta = flip_shift(k_axis)
    if abs(delta) < 1e-9:
        return g.copy()
    ph = np.exp(2j * np.pi * np.fft.fftfreq(img.shape[0]) * delta)
    return np.fft.ifft2(np.fft.fft2(g) * ph[:, None] * ph[None, :]).real


def symmetry_err(img, k_axis):
    return float(np.mean((img - flip_through_zero(img, k_axis)) ** 2))


def best_shift(pred, true):
    """Whole-pixel (row, col) slide of `pred` that best overlaps `true` (cross-correlation,
    zero-padded so nothing wraps around)."""
    n = pred.shape[0]
    xc = np.fft.irfft2(np.fft.rfft2(true, s=(2 * n, 2 * n)) *
                       np.conj(np.fft.rfft2(pred, s=(2 * n, 2 * n))), s=(2 * n, 2 * n))
    r, c = np.unravel_index(int(np.argmax(xc)), xc.shape)
    return (r if r < n else r - 2 * n), (c if c < n else c - 2 * n)


def slide(img, dr, dc):
    """Move img by (dr, dc) whole pixels, filling with zeros (no wrap-around)."""
    out = np.zeros_like(img)
    n = img.shape[0]
    src = img[max(0, -dr):n - max(0, dr), max(0, -dc):n - max(0, dc)]
    out[max(0, dr):max(0, dr) + src.shape[0], max(0, dc):max(0, dc) + src.shape[1]] = src
    return out


def tv(img):
    """Total variation: mean |jump| between neighbouring pixels (same as losses.tv_penalty)."""
    return float(np.abs(np.diff(img, axis=1)).mean() + np.abs(np.diff(img, axis=0)).mean())


def iou(pred, true, thr=0.5):
    p, t = pred > thr, true > thr
    union = (p | t).sum()
    return float((p & t).sum() / union) if union else 1.0


def per_sample(preds, ys, xs, kF, k_axis, transform="sqrt"):
    """Metric arrays for a batch. preds, ys, xs: (N, n, n)."""
    n = len(preds)
    out = {m: np.empty(n) for m in ("mse", "iou", "radius_pred", "radius_err", "radius_err_floor",
                                    "radius_err_centred", "centre_offset",
                                    "drift_px", "iou_aligned", "mse_aligned",
                                    "symmetry_err", "symmetry_floor", "lit_ratio", "tv_ratio",
                                    "consistency", "consistency_floor")}
    dk = k_axis[1] - k_axis[0]
    for i in range(n):
        p, y, x = preds[i].astype(np.float64), ys[i].astype(np.float64), xs[i].astype(np.float64)
        tx = transform_input(x, transform)
        out["mse"][i] = np.mean((p - y) ** 2)
        out["iou"][i] = iou(p, y)
        out["radius_pred"][i] = radius_from_slice(p, k_axis)
        out["radius_err"][i] = (out["radius_pred"][i] - kF[i]) / kF[i]
        out["radius_err_floor"][i] = (radius_from_slice(y, k_axis) - kF[i]) / kF[i]
        out["radius_err_centred"][i] = (radius_from_slice(centred(p), k_axis) - kF[i]) / kF[i]
        out["centre_offset"][i] = float(np.hypot(*brightness_centre(p))) * dk
        dr, dc = best_shift(p, y)
        pa = slide(p, dr, dc)
        out["drift_px"][i] = float(np.hypot(dr, dc))
        out["iou_aligned"][i] = iou(pa, y)
        out["mse_aligned"][i] = np.mean((pa - y) ** 2)
        out["symmetry_err"][i] = symmetry_err(p, k_axis)
        out["symmetry_floor"][i] = symmetry_err(y, k_axis)
        out["lit_ratio"][i] = (p > 0.5).sum() / max((y > 0.5).sum(), 1)
        out["tv_ratio"][i] = tv(p) / max(tv(y), 1e-12)
        out["consistency"][i] = np.mean((transform_input(qpi_of_slice(p), transform) - tx) ** 2)
        out["consistency_floor"][i] = np.mean((transform_input(qpi_of_slice(y), transform) - tx) ** 2)
    return out


def summarise(metrics, mask=None):
    """Mean / median / 90th percentile of each metric."""
    out = {}
    for name, v in metrics.items():
        v = v if mask is None else v[mask]
        if not len(v):
            continue
        a = np.abs(v) if name.startswith("radius_err") else v
        out[name] = {"mean": float(np.mean(a)), "median": float(np.median(a)),
                     "p90": float(np.percentile(a, 90))}
    return out
