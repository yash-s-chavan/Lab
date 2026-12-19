"""Train + evaluate one penalty at several weights in one go, then print one table.

    python -m ml sweep --term tv --values 1e-4 3e-4 1e-3 \
        --base-w sparsity=1e-2 peak=1e-3 symmetry=1e-3

Runs are named <prefix>_<term>_<value> (e.g. circles_tv_0.0003). The table is on the VAL
split (never pick weights on test) and marks each run PASS/FAIL with the rule fixed in advance:
    radius err <= 0.6 %, drift = 0 px, lit_ratio >= 0.9, IoU aligned >= base run's.
"""
import json

from .evaluate import evaluate
from .train import train, run_dir

RULE = {"radius_err": 0.006, "drift_px": 0.0, "lit_ratio": 0.9}
COLS = [("radius_err", "radius", 100, "{:6.2f}%"), ("drift_px", "drift", 1, "{:5.1f}"),
        ("iou_aligned", "IoU al", 1, "{:6.3f}"), ("lit_ratio", "lit", 1, "{:5.2f}"),
        ("tv_ratio", "tv", 1, "{:5.2f}")]


def summary(cfg, run):
    path = run_dir(cfg, run) / "summary.json"
    s = json.loads(path.read_text()) if path.exists() else None
    if s is None or "tv_ratio" not in s["splits"]["val"]:      # older run: add the new metrics
        evaluate(cfg, run=run, verbose=False)
        s = json.loads(path.read_text())
    return s["splits"]


def passes(val, base_val):
    return (val["radius_err"]["median"] <= RULE["radius_err"]
            and val["drift_px"]["median"] <= RULE["drift_px"]
            and val["lit_ratio"]["median"] >= RULE["lit_ratio"]
            and val["iou_aligned"]["median"] >= base_val["iou_aligned"]["median"])


def sweep(cfg, term, values, base_w, base_run=None, prefix="circles", epochs=None, smoke=False):
    runs = []
    for v in values:
        run = f"{'smoke' if smoke else prefix}_{term}_{v:g}"
        w = {"physics": 1.0, **base_w, term: v}
        train(cfg, run=run, epochs=2 if smoke else epochs, mode="physics",
              limit=64 if smoke else None, weights=w)
        evaluate(cfg, run=run, verbose=False)
        runs.append(run)

    base = summary(cfg, base_run) if base_run else None
    head = "".join(f"{c[1]:>8s}" for c in COLS)
    print(f"\nVAL medians{'':22s}{head}  ood_large IoU al  verdict")
    for run in ([base_run] if base_run else []) + runs:
        s = summary(cfg, run)
        val = s["val"]
        cells = "".join(f"{c[3].format(val[c[0]]['median'] * c[2]):>8s}" for c in COLS)
        ood = s.get("ood_large", {}).get("iou_aligned", {}).get("median", float("nan"))
        verdict = "base" if run == base_run else ("PASS" if base and passes(val, base["val"]) else "fail")
        print(f"  {run:30s}{cells}  {ood:16.3f}  {verdict}")
    return runs
