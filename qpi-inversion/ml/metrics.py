"""Per-sample evaluation metrics (numpy only).

    mse            pixel error between predicted and true slice
    iou            overlap of the bright contour (pixels > 0.5) in prediction vs truth
    radius_pred    circle radius read off the prediction (radial-profile peak), 1/Å
    radius_err     (radius_pred - kF) / kF, the physics check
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


def iou(pred, true, thr=0.5):
    p, t = pred > thr, true > thr
    union = (p | t).sum()
    return float((p & t).sum() / union) if union else 1.0


def per_sample(preds, ys, xs, kF, k_axis, transform="sqrt"):
    """Metric arrays for a batch. preds, ys, xs: (N, n, n)."""
    n = len(preds)
    out = {m: np.empty(n) for m in ("mse", "iou", "radius_pred", "radius_err", "radius_err_floor",
                                    "consistency", "consistency_floor")}
    for i in range(n):
        p, y, x = preds[i].astype(np.float64), ys[i].astype(np.float64), xs[i].astype(np.float64)
        tx = transform_input(x, transform)
        out["mse"][i] = np.mean((p - y) ** 2)
        out["iou"][i] = iou(p, y)
        out["radius_pred"][i] = radius_from_slice(p, k_axis)
        out["radius_err"][i] = (out["radius_pred"][i] - kF[i]) / kF[i]
        out["radius_err_floor"][i] = (radius_from_slice(y, k_axis) - kF[i]) / kF[i]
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
