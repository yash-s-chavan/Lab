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

from .data import ml_settings, dataset_path, load_ml_data, split_index, PARAMS
from .metrics import per_sample, summarise
from .model import UNet
from .train import get_device, run_dir, tensors

TRAIN_SUBSET = 200


@torch.no_grad()
def predict(model, x, device, batch=64):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(torch.sigmoid(model(x[i:i + batch].to(device))).cpu().numpy()[:, 0])
    return np.concatenate(out)


def load_model(cfg, run, device=None, which="model.pt"):
    rd = run_dir(cfg, run)
    rcfg = json.loads((rd / "config.json").read_text())
    device = device or get_device("auto")
    model = UNet(**rcfg["ml"]["model"]).to(device)
    model.load_state_dict(torch.load(rd / which, map_location=device))
    return model, rcfg, device


def evaluate(cfg=None, run=None, verbose=True):
    ml, cfg = ml_settings(cfg)
    run = run or ml["run_name"]
    model, rcfg, device = load_model(cfg, run)
    transform = rcfg["ml"]["input_transform"]
    data = load_ml_data(Path(rcfg.get("dataset") or dataset_path(cfg)))   # the run's own dataset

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
    summary = {"run": run, "splits": {}}
    for k, s in enumerate(data["split_names"]):
        m = split == k
        if m.any():
            summary["splits"][s] = {"n": int(m.sum()), **summarise(metrics, m)}

    rd = run_dir(cfg, run)
    np.savez_compressed(
        rd / "results.npz", index=idx, split=split, split_names=np.array(data["split_names"]),
        x=xs, y=ys, pred=preds.astype(np.float16), k_axis=data["k_axis"], q_axis=data["q_axis"],
        **{p: data[p][idx] for p in PARAMS if p in data}, **{f"m_{k}": v for k, v in metrics.items()})
    (rd / "summary.json").write_text(json.dumps(summary, indent=2))

    if verbose:
        print(f"run '{run}'   |radius error| (floor)  centred   IoU   drift  IoU aligned"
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
