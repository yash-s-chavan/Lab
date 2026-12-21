"""Evaluate a trained run.  python -m ml evaluate [--run NAME]

Runs the model on every split (plus a slice of the training set, to spot memorisation)
and writes, in runs/<run>/:
    results.npz    for every evaluated sample: input QPI, true slice, predicted slice,
                   split, physical parameters, and every metric (the dashboard reads this)
    summary.json   mean / median / p90 of each metric per split
"""
import json
from pathlib import Path
import numpy as np
import torch

from .data import ml_settings, dataset_path, load_ml_data, split_index, PARAMS, MIXED, component_path
from .metrics import flip_shift, per_sample, summarise
from .model import UNet, to_slice
from .train import get_device, run_dir, tensors

TRAIN_SUBSET = 200


@torch.no_grad()
def predict(model, x, device, batch=64):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        logits = model(x[i:i + batch].to(device))
        out.append(to_slice(logits, model.peak_normalise).cpu().numpy()[:, 0])
    return np.concatenate(out)


def load_model(cfg, run, k_axis, device=None, which="model.pt"):
    """Rebuild a run's model. Old runs (no symmetric / peak_normalise keys) load as before."""
    rd = run_dir(cfg, run)
    rcfg = json.loads((rd / "config.json").read_text())
    device = device or get_device("auto")
    model = UNet(**rcfg["ml"]["model"], flip_delta=flip_shift(k_axis)).to(device)
    model.load_state_dict(torch.load(rd / which, map_location=device))
    return model, rcfg, device


def evaluate(cfg=None, run=None, verbose=True):
    """Evaluate on the run's own dataset -> runs/<run>/. A mixed run is evaluated on each
    set in MIXED instead -> runs/<run>_on_<set>/ (each a normal run folder for the
    dashboard, with the same samples as that set's single-shape runs)."""
    ml, cfg = ml_settings(cfg)
    run = run or ml["run_name"]
    rcfg = json.loads((run_dir(cfg, run) / "config.json").read_text())
    if rcfg["ml"].get("dataset") == "mixed":
        return [_evaluate_on(cfg, run, component_path(cfg, name), f"{run}_on_{name}", name, verbose)
                for name in MIXED]
    path = Path(rcfg.get("dataset") or dataset_path(cfg))                 # the run's own dataset
    return _evaluate_on(cfg, run, path, run, None, verbose)


def _evaluate_on(cfg, run, path, out_name, set_name, verbose):
    data = load_ml_data(path)
    model, rcfg, device = load_model(cfg, run, data["k_axis"])
    transform = rcfg["ml"]["input_transform"]

    idx = []
    for s in data["split_names"]:
        i = split_index(data, s)
        idx.append(i[:TRAIN_SUBSET] if s == "train" else i)
    idx = np.concatenate(idx)

    x, _, _ = tensors(data, idx, transform)
    preds = predict(model, x, device)
    xs, ys = data["x"][idx], data["y"][idx]
    metrics = per_sample(preds, ys, xs, data["kF"][idx], data["k_axis"], transform)

    split = data["split"][idx]
    summary = {"run": out_name, "splits": {}}
    for k, s in enumerate(data["split_names"]):
        m = split == k
        if m.any():
            summary["splits"][s] = {"n": int(m.sum()), **summarise(metrics, m)}

    rd = run_dir(cfg, out_name)
    if out_name != run:             # evaluation-only folder: a copy of the run's config
        rd.mkdir(parents=True, exist_ok=True)
        ecfg = dict(rcfg, run=out_name, evaluated_from=run, dataset=str(path))
        ecfg["ml"] = dict(rcfg["ml"], dataset=set_name)
        (rd / "config.json").write_text(json.dumps(ecfg, indent=2))
        hist = run_dir(cfg, run) / "history.json"
        if hist.exists():
            (rd / "history.json").write_text(hist.read_text())
    np.savez_compressed(
        rd / "results.npz", index=idx, split=split, split_names=np.array(data["split_names"]),
        x=xs, y=ys, pred=preds.astype(np.float16), k_axis=data["k_axis"], q_axis=data["q_axis"],
        **{p: data[p][idx] for p in PARAMS if p in data}, **{f"m_{k}": v for k, v in metrics.items()})
    (rd / "summary.json").write_text(json.dumps(summary, indent=2))

    if verbose:
        print(f"run '{out_name}'   |radius error| (floor)  centred   IoU   drift  IoU aligned"
              f"   consistency (floor)")
        for s, v in summary["splits"].items():
            print(f"  {s:10s} n={v['n']:4d}   {100 * v['radius_err']['median']:5.2f}% "
                  f"({100 * v['radius_err_floor']['median']:5.2f}%)  "
                  f"{100 * v['radius_err_centred']['median']:6.2f}%   "
                  f"{v['iou']['median']:.3f}  {v['drift_px']['median']:4.1f}px  "
                  f"{v['iou_aligned']['median']:.3f}       {v['consistency']['median']:.2e} "
                  f"({v['consistency_floor']['median']:.2e})")
        print("  floor = the same measurement on the TRUE slice (best the pixel grid allows)")
        print(f"saved {rd / 'results.npz'}")
    return rd
