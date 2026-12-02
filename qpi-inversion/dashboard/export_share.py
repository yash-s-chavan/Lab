"""Write a small snapshot of results into share/ so the dashboard can run online.

    python -m dashboard.export_share                 # all real runs, 20 samples per split
    python -m dashboard.export_share --runs circles_supervised circles_physics --per-split 20

The full runs/ and data/ folders are hundreds of MB and stay git-ignored. The snapshot keeps:
    share/runs/<run>/   results.npz (a k_F-spread subset of samples) + the run's json files
    share/data/         forward-pipeline datasets with every Nth energy (each ~10 MB or less)
    share/outputs/      pipeline animations
    share/info.json     export date and settings (shown in the dashboard sidebar)
DEMO_* runs are never exported. share/ is rebuilt from scratch on every export.
"""
import argparse
import json
import math
import shutil
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHARE = ROOT / "share"
RUN_FILES = ("summary.json", "config.json", "history.json")
MAX_DATASET_MB = 10


def pick_subset(split, kF, per_split):
    """Indices of up to `per_split` samples per split, evenly spread in k_F (or energy)."""
    keep = []
    for s in np.unique(split):
        idx = np.flatnonzero(split == s)
        idx = idx[np.argsort(kF[idx])]
        n = min(per_split, len(idx))
        keep.extend(idx[np.unique(np.linspace(0, len(idx) - 1, n).round().astype(int))])
    return np.sort(np.array(keep, int))


def export_run(src, dst, per_split):
    with np.load(src / "results.npz", allow_pickle=False) as f:
        r = {k: f[k] for k in f.files}
    size = r["kF"] if np.isfinite(r["kF"]).any() else r["E"]     # graphene etc. have no k_F
    keep = pick_subset(r["split"], size, per_split)
    n_total = len(r["split"])
    for k, v in r.items():                      # per-sample arrays share the first dimension
        if v.ndim and len(v) == n_total and k not in ("split_names", "k_axis", "q_axis"):
            r[k] = v[keep]
    dst.mkdir(parents=True)
    np.savez_compressed(dst / "results.npz", **r)
    for name in RUN_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    return len(keep), n_total


def export_dataset(src, dst):
    from qpipe import load_dataset, save_dataset
    step = max(1, math.ceil(src.stat().st_size / (MAX_DATASET_MB * 1e6)))
    ds = load_dataset(src)
    ds.energies, ds.slices, ds.qpi = ds.energies[::step], ds.slices[::step], ds.qpi[::step]
    save_dataset(ds, dst)
    return step, len(ds.energies)


def folder_mb(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def main():
    p = argparse.ArgumentParser(prog="dashboard.export_share")
    p.add_argument("--runs", nargs="*", help="run names (default: every evaluated, non-demo run)")
    p.add_argument("--per-split", type=int, default=20)
    args = p.parse_args()

    runs_dir = ROOT / "runs"
    runs = args.runs or sorted(d.name for d in runs_dir.iterdir()
                               if (d / "results.npz").exists() and not d.name.startswith("DEMO_"))
    runs = [r for r in runs if not r.startswith("DEMO_")]
    if not runs:
        raise SystemExit("no evaluated runs to export")

    for sub in ("runs", "data", "outputs"):     # generated: rebuild from scratch
        shutil.rmtree(SHARE / sub, ignore_errors=True)

    for run in runs:
        kept, total = export_run(runs_dir / run, SHARE / "runs" / run, args.per_split)
        print(f"run {run}: {kept} of {total} samples")

    for src in sorted((ROOT / "data").glob("*.npz")):
        step, n = export_dataset(src, SHARE / "data" / src.name)
        print(f"data {src.stem}: every {step} energies -> {n} slices")

    (SHARE / "outputs").mkdir(parents=True)
    for src in sorted((ROOT / "outputs").glob("*.gif")) + sorted((ROOT / "outputs").glob("*.mp4")):
        shutil.copy2(src, SHARE / "outputs" / src.name)
        print(f"animation {src.name}")

    info = {"exported": date.today().isoformat(), "per_split": args.per_split, "runs": runs}
    (SHARE / "info.json").write_text(json.dumps(info, indent=1))
    print(f"share/ is {folder_mb(SHARE):.1f} MB")


if __name__ == "__main__":
    main()
