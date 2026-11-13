"""Make FAKE runs for previewing/testing the dashboard without training anything.

    python -m dashboard.demo_run        -> runs/DEMO_supervised, runs/DEMO_physics

The "predictions" are just true circles re-drawn at a slightly wrong radius (error
growing outside the training range); the physics demo also shifts some circles off
centre, which the QPI cannot detect (the phase problem). The dashboard shows a red
banner for these runs: they are NOT results. Delete runs/DEMO_* any time.
"""
import json
import numpy as np

from qpipe import load_config
from ml.data import ParabolicGenerator, dataset_path, make_dataset, load_ml_data, split_index, PARAMS
from ml.metrics import per_sample, summarise
from .loaders import RUNS

DEMOS = {
    "DEMO_supervised": dict(noise=0.01, outside=0.35, shift_frac=0.0, blur=0.9),
    "DEMO_physics": dict(noise=0.03, outside=0.5, shift_frac=0.25, blur=0.75),
}
PER_SPLIT = 60


def make_demo(name, style, cfg, data, gen, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = cfg["ml"]["data"]["kF_train"]
    idx = np.concatenate([split_index(data, s)[:PER_SPLIT] for s in data["split_names"]])
    preds = np.empty((len(idx), gen.n_out, gen.n_out), np.float32)
    for j, i in enumerate(idx):
        kF = data["kF"][i]
        out = max(lo - kF, 0) / lo - max(kF - hi, 0) / hi        # >0 too small, <0 too large
        kp = kF * (1 + rng.normal(0, style["noise"]) + style["outside"] * out)
        _, p, _ = gen.pair(max(kp, 0.01), data["m_eff"][i], data["E0"][i], data["eta"][i] * 1.4)
        if rng.random() < style["shift_frac"]:
            p = np.roll(p, rng.integers(-4, 5, 2), axis=(0, 1))
        preds[j] = np.clip(style["blur"] * p + rng.normal(0, 0.01, p.shape), 0, 1)

    m = per_sample(preds, data["y"][idx], data["x"][idx], data["kF"][idx], data["k_axis"])
    rd = RUNS / name
    rd.mkdir(parents=True, exist_ok=True)
    split = data["split"][idx]
    np.savez_compressed(
        rd / "results.npz", index=idx, split=split, split_names=np.array(data["split_names"]),
        x=data["x"][idx], y=data["y"][idx], pred=preds.astype(np.float16),
        k_axis=data["k_axis"], q_axis=data["q_axis"], **{p: data[p][idx] for p in PARAMS},
        **{f"m_{k}": v for k, v in m.items()})
    ep = np.arange(1, 31)
    hist = [{"epoch": int(e), "train_loss": float(1.2 * np.exp(-e / 6) + 0.05),
             "val_loss": float(1.25 * np.exp(-e / 6) + 0.07 + 0.002 * e)} for e in ep]
    (rd / "history.json").write_text(json.dumps(hist))
    (rd / "config.json").write_text(json.dumps({"run": name, "demo": True, "ml": cfg["ml"],
                                               "train": {"mode": name.split("_")[1]}}, indent=2))
    summary = {"run": name, "splits": {s: {"n": int((split == k).sum()), **summarise(m, split == k)}
                                       for k, s in enumerate(data["split_names"])}}
    (rd / "summary.json").write_text(json.dumps(summary, indent=2))
    return rd


def main():
    cfg = load_config()
    path = dataset_path(cfg)
    if not path.exists():
        make_dataset(cfg)
    data = load_ml_data(path)
    gen = ParabolicGenerator(cfg["ml"]["data"])
    for k, (name, style) in enumerate(DEMOS.items()):
        print("wrote", make_demo(name, style, cfg, data, gen, seed=k))


if __name__ == "__main__":
    main()
