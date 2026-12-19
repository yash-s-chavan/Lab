"""Pick a penalty weight WITHOUT training.  python -m ml probe --run NAME [--term tv]

Each loss term pulls on the predicted picture, like a rope. How hard it pulls is the size
of its gradient with respect to the predicted slice (times its weight). We measure every
rope on a trained model (val set), then compare with a penalty whose good weight we already
know (symmetry: 1e-3 worked, 1e-2 collapsed the ring to a dot). A new penalty given the same
pull as a known-good one is a sensible first guess, so the sweep can be planned in one go.

Also prints the new term's value on the predictions vs on the TRUE slices: if the model is
already at the true value, the penalty has nothing to fix.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from .data import ml_settings, dataset_path, load_ml_data, split_index, transform_input
from .evaluate import load_model
from .losses import (autocorr_normalised, sparsity_penalty, peak_penalty, tv_penalty,
                     support_penalty, symmetry_penalty)
from .train import tensors

# Known results on circles (docs/STATUS.md): the reference ropes
KNOWN = {"symmetry": {"good": 1e-3, "too strong": 1e-2}}


def term_value(name, p, x_raw, transform, k_axis, support_threshold):
    if name == "physics":
        return F.mse_loss(transform_input(autocorr_normalised(p), transform),
                          transform_input(x_raw, transform))
    if name == "sparsity":
        return sparsity_penalty(p)
    if name == "peak":
        return peak_penalty(p)
    if name == "tv":
        return tv_penalty(p)
    if name == "support":
        return support_penalty(p, x_raw, support_threshold)
    if name == "symmetry":
        return symmetry_penalty(p, k_axis)
    raise ValueError(name)


def probe(cfg=None, run=None, term="tv", split="val", batch=50, verbose=True):
    ml, cfg = ml_settings(cfg)
    model, rcfg, device = load_model(cfg, run)
    model.eval()
    transform = rcfg["ml"]["input_transform"]
    thr = rcfg["train"].get("support_threshold", 0.01)
    data = load_ml_data(Path(rcfg.get("dataset") or dataset_path(cfg)))
    idx = split_index(data, split)
    k_axis = data["k_axis"]
    x, y, x_raw = tensors(data, idx, transform)

    names = ["physics", "sparsity", "symmetry", term]
    names = list(dict.fromkeys(names))          # drop the duplicate if term is one of them
    grad_norm = {n: [] for n in names}
    value_pred, value_true = [], []
    for i in range(0, len(idx), batch):
        xb, yb, rb = x[i:i + batch].to(device), y[i:i + batch].to(device), x_raw[i:i + batch].to(device)
        with torch.no_grad():
            p0 = torch.sigmoid(model(xb))
        p = p0.clone().requires_grad_(True)
        for n in names:
            v = term_value(n, p, rb, transform, k_axis, thr)
            g, = torch.autograd.grad(v, p)
            grad_norm[n].append(g.norm().item())
        with torch.no_grad():
            value_pred.append(term_value(term, p0, rb, transform, k_axis, thr).item())
            value_true.append(term_value(term, yb, rb, transform, k_axis, thr).item())
    g = {n: float(np.mean(v)) for n, v in grad_norm.items()}

    used = rcfg.get("loss_weights", {})
    out = {"grad": g, "value_pred": float(np.mean(value_pred)),
           "value_true": float(np.mean(value_true)), "suggest": {}}
    for ref, levels in KNOWN.items():
        for label, w_ref in levels.items():
            # same pull: w_term * g_term = w_ref * g_ref
            out["suggest"][f"{ref} {label}"] = w_ref * g[ref] / g[term]

    if verbose:
        print(f"run '{run}' on {split} ({len(idx)} samples)")
        print(f"  {term} on predictions {out['value_pred']:.4g}   on true slices "
              f"{out['value_true']:.4g}   ratio {out['value_pred'] / out['value_true']:.2f}")
        print("  pull of each term (gradient size, relative to physics):")
        for n in names:
            w = used.get(n, 0.0)
            pulled = f"x weight {w:g} -> {w * g[n] / g['physics']:.3g}" if w else ""
            print(f"    {n:9s} {g[n] / g['physics']:10.3g}   {pulled}")
        print(f"  {term} weight giving the same pull as:")
        for k, v in out["suggest"].items():
            print(f"    {k:22s} {v:.3g}")
    return out
