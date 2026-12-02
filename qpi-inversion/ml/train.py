"""Train the U-Net.  python -m ml train [--run NAME] [--epochs N] [--mode supervised|physics]

Writes runs/<run>/:
    config.json     the exact settings used
    model.pt        weights with the best validation loss
    last.pt         weights after the final epoch
    history.json    per-epoch losses (rewritten every epoch, so it can be watched live)
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import ml_settings, dataset_path, make_dataset, load_ml_data, split_index, transform_input
from .losses import compute_loss
from .model import UNet, count_parameters



def loss_weights(t, overrides=None):
    """Weights for this run: physics mode -> physics_weights, otherwise loss_weights.
    `overrides` ({term: value}, e.g. from --w) are applied on top."""
    if t["mode"] == "physics":
        w = dict(t.get("physics_weights") or {"physics": 1.0})
    else:
        w = dict(t["loss_weights"])
    w.update(overrides or {})
    return w


def get_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tensors(data, idx, transform):
    x_raw = torch.from_numpy(data["x"][idx].astype(np.float32))[:, None]
    y = torch.from_numpy(data["y"][idx].astype(np.float32))[:, None]
    return transform_input(x_raw, transform), y, x_raw


def run_dir(cfg, run):
    return cfg["_paths"]["data"].parent / "runs" / run


def train(cfg=None, run=None, epochs=None, mode=None, limit=None, weights=None,
          verbose=True):
    ml, cfg = ml_settings(cfg)
    t = dict(ml["train"])
    if epochs is not None:
        t["epochs"] = epochs
    if mode is not None:
        t["mode"] = mode
    weights = loss_weights(t, weights)
    support_threshold = t.get("support_threshold", 0.01)
    run = run or ml["run_name"]
    transform = ml["input_transform"]

    path = dataset_path(cfg)
    if not path.exists():
        print("dataset not found, generating it first")
        make_dataset(cfg)
    data = load_ml_data(path)
    tr, va = split_index(data, "train"), split_index(data, "val")
    k_axis = data["k_axis"]
    if limit:                       # quick smoke test on a few samples
        tr, va = tr[:limit], va[:max(limit // 4, 4)]

    torch.manual_seed(t.get("seed", 0))
    device = get_device(t.get("device", "auto"))
    train_dl = DataLoader(TensorDataset(*tensors(data, tr, transform)),
                          batch_size=t["batch_size"], shuffle=True)
    val_dl = DataLoader(TensorDataset(*tensors(data, va, transform)), batch_size=t["batch_size"])

    model = UNet(**ml["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])

    out = run_dir(cfg, run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"run": run, "ml": ml, "train": t, "loss_weights": weights, "device": str(device),
         "n_train": len(tr), "n_val": len(va), "dataset": str(path)}, indent=2))
    if verbose:
        print(f"run '{run}': {t['mode']} training, losses {weights}, device {device}, "
              f"{count_parameters(model):,} parameters, {len(tr)} train / {len(va)} val samples")

    history, best = [], float("inf")
    for epoch in range(1, t["epochs"] + 1):
        t0 = time.time()
        model.train()
        sums, n = {}, 0
        for x, y, x_raw in train_dl:
            x, y, x_raw = x.to(device), y.to(device), x_raw.to(device)
            loss, parts = compute_loss(model(x), y, x_raw, weights, transform, support_threshold, k_axis)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in {"loss": loss, **parts}.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(x)
            n += len(x)
        row = {"epoch": epoch, **{f"train_{k}": v / n for k, v in sums.items()}}

        model.eval()
        sums, n = {}, 0
        with torch.no_grad():
            for x, y, x_raw in val_dl:
                x, y, x_raw = x.to(device), y.to(device), x_raw.to(device)
                loss, parts = compute_loss(model(x), y, x_raw, weights, transform, support_threshold, k_axis)
                for k, v in {"loss": loss, **parts}.items():
                    sums[k] = sums.get(k, 0.0) + v.item() * len(x)
                n += len(x)
        row.update({f"val_{k}": v / n for k, v in sums.items()})
        row["seconds"] = time.time() - t0
        history.append(row)

        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save(model.state_dict(), out / "model.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if verbose:
            print(f"  epoch {epoch:3d}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}"
                  f"{'  *best' if row['val_loss'] == best else ''}  ({row['seconds']:.1f} s)")

    torch.save(model.state_dict(), out / "last.pt")
    if verbose:
        print(f"saved {out}")
    return out
