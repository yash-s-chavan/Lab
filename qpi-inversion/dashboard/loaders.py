
"""Find and load runs, results and pipeline data (no Streamlit here, so it is testable)."""
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHARE = ROOT / "share"      # small committed snapshot (dashboard/export_share.py), for the web copy

# Snapshot mode: forced with QPI_SHARE=1, automatic when runs/ is missing (Streamlit Cloud).
SNAPSHOT = bool(os.environ.get("QPI_SHARE")) or not (ROOT / "runs").exists()
BASE = SHARE if SNAPSHOT else ROOT
RUNS = BASE / "runs"
DATA = BASE / "data"
OUTPUTS = BASE / "outputs"


def snapshot_info():
    """Contents of share/info.json (export date, samples per split), or {}."""
    return _json(SHARE / "info.json", {}) if SNAPSHOT else {}

METRIC_LABELS = {
    "radius_err": "radius error",
    "iou": "contour overlap (IoU)",
    "mse": "pixel error (MSE)",
    "consistency": "QPI consistency",
}
SPLIT_LABELS = {
    "train": "training circles",
    "val": "validation",
    "test": "test (same size range)",
    "ood_small": "smaller than trained",
    "ood_large": "larger than trained",
    "cu111": "real Cu(111) parameters",
}


def list_runs(runs_dir=RUNS):
    """Runs that have been evaluated (have results.npz): labelled runs first, then newest first."""
    if not runs_dir.exists():
        return []
    runs = [p for p in runs_dir.iterdir() if (p / "results.npz").exists()]
    runs = sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)
    return sorted([p.name for p in runs], key=lambda name: run_label(name, runs_dir) == name)   # labelled (False) first


def run_label(run, runs_dir=RUNS):
    """Name shown in the run pickers: the "label" in the run's config.json (e.g. "TEST · ..."),
    else the folder name. The folder itself is never renamed."""
    return _json(runs_dir / run / "config.json", {}).get("label") or run


def load_results(run, runs_dir=RUNS):
    rd = runs_dir / run
    with np.load(rd / "results.npz", allow_pickle=False) as f:
        r = {k: f[k] for k in f.files}
    r["split_names"] = [str(s) for s in r["split_names"]]
    r["pred"] = r["pred"].astype(np.float32)
    r["config"] = _json(rd / "config.json", {})
    r["summary"] = _json(rd / "summary.json", {})
    r["history"] = _json(rd / "history.json", [])
    r["run"] = run
    r["is_demo"] = bool(r["config"].get("demo"))
    return r


def _json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def split_mask(r, split):
    if split not in r["split_names"]:              # e.g. graphene runs have no cu111 set
        return np.zeros(len(r["split"]), bool)
    return r["split"] == r["split_names"].index(split)


def default_split(r):
    """Position of the set the dashboard opens on: 'test', else the first one
    (a material sweep from `python -m ml apply` has only 'sweep')."""
    names = list(r["split_names"])
    return names.index("test") if "test" in names else 0


def is_circles(r):
    """True for circle (parabolic) runs. Other datasets (graphene) have no k_F, so the
    circle-only radius metrics are NaN and are hidden."""
    return "kF" in r and bool(np.isfinite(r["kF"]).any())


def dataset_name(r):
    return r["config"].get("ml", {}).get("dataset", "parabolic")


def size_key(r):
    """What samples are ordered by: k_F for circles, energy otherwise."""
    return r["kF"] if is_circles(r) else r["E"]


def sample_order(r, split, sort):
    """Indices (into the results arrays) of one split, sorted for the slider."""
    idx = np.flatnonzero(split_mask(r, split))
    if sort == "worst radius error":
        return idx[np.argsort(-np.abs(r["m_radius_err"][idx]))]
    if sort == "worst contour overlap":
        return idx[np.argsort(r["m_iou"][idx])]
    if sort == "most drift":
        return idx[np.argsort(-r["m_drift_px"][idx])]
    return idx[np.argsort(size_key(r)[idx])]                  # k_F (or energy), small to large


def summary_table(r):
    """Rows of headline numbers per split (physics-first wording)."""
    rows = []
    for s in r["split_names"]:
        m = split_mask(r, s)
        if not m.any():
            continue
        if not is_circles(r):
            rows.append({
                "split": SPLIT_LABELS.get(s, s), "samples": int(m.sum()),
                "energy range (eV)": f"{r['E'][m].min():.2f} – {r['E'][m].max():.2f}",
                "median overlap (IoU)": f"{np.median(r['m_iou'][m]):.3f}",
                "median drift": f"{np.median(r['m_drift_px'][m]):.1f} px",
                "median IoU, drift undone": f"{np.median(r['m_iou_aligned'][m]):.3f}",
                "median QPI consistency": f"{np.median(r['m_consistency'][m]):.1e}",
            })
            continue
        err = np.abs(r["m_radius_err"][m]) * 100
        row = {
            "split": SPLIT_LABELS.get(s, s), "samples": int(m.sum()),
            "k_F range (1/Å)": f"{r['kF'][m].min():.3f} – {r['kF'][m].max():.3f}",
            "median radius error": f"{np.median(err):.2f} %",
        }
        if "m_radius_err_floor" in r:          # older results files don't have it
            floor = np.abs(r["m_radius_err_floor"][m]) * 100
            row["measurement limit (true slice)"] = f"{np.median(floor):.2f} %"
        row["worst 10% radius error"] = f"{np.percentile(err, 90):.2f} %"
        row["median contour overlap"] = f"{np.median(r['m_iou'][m]):.3f}"
        rows.append(row)
    return rows


def train_range(r):
    if not is_circles(r):
        return None
    tr = r["kF"][split_mask(r, "train")]
    return (float(tr.min()), float(tr.max())) if len(tr) else None


def common_indices(ra, rb, split):
    """Dataset indices present in both runs for a split, as (rows_in_a, rows_in_b)."""
    ia = np.flatnonzero(split_mask(ra, split))
    ib = np.flatnonzero(split_mask(rb, split))
    da = dict(zip(ra["index"][ia], ia))
    db = dict(zip(rb["index"][ib], ib))
    key = size_key(ra)
    shared = sorted(set(da) & set(db), key=lambda d: key[da[d]])
    return np.array([da[d] for d in shared], int), np.array([db[d] for d in shared], int)


def list_pipeline_datasets():
    """Materials that have been run through the forward pipeline (data/<name>.npz)."""
    return sorted(p.stem for p in DATA.glob("*.npz")) if DATA.exists() else []


def animation_files(name):
    """(mp4 path or None, gif path or None) for a material's pipeline animation."""
    mp4, gif = OUTPUTS / f"{name}.mp4", OUTPUTS / f"{name}.gif"
    return (mp4 if mp4.exists() else None), (gif if gif.exists() else None)


def viz_settings(name):
    """k_view / same_scale for a material, from config.yaml (defaults if unknown)."""
    from qpipe import load_config, material_config
    try:
        return material_config(load_config(), name).get("viz", {})
    except KeyError:
        return {}


def load_cu111():
    """Forward-pipeline Cu(111) dataset; built on the fly if not run yet."""
    from qpipe import load_dataset, load_config
    path = DATA / "Parabolic_Cu111.npz"
    if path.exists():
        return load_dataset(path)
    from qpipe.pipeline import build_dataset
    return build_dataset(load_config(), "Parabolic_Cu111", verbose=False)
