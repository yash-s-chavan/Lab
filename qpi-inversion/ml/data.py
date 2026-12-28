"""Synthetic training data (numpy only). Datasets, chosen by ml.dataset / --dataset:
    parabolic   circles about k = 0 (Cu(111)-like), below
    graphene    six pockets at the zone corners K/K' (GrapheneGenerator; no circle, no
                single centre), the first test that the method is not circle-specific
    bands       random tight-binding bands on random lattices, random zoom (ml/bands.py):
                varied on purpose, to learn the general QPI -> contour rule
    mixed       the train + val samples of BOTH sets, for one model that knows both
                shapes. Training only: a mixed run is evaluated on each set's own
                test splits (see evaluate.py), so it compares sample-by-sample with
                the single-shape runs.

Each sample is one (QPI map, slice) pair from the parabolic band
    E(k) = E0 + (hbar^2/2m*) k^2
with random m*, E0, line width eta, and circle radius kF. The pair is made with the
SAME qpipe code as the main pipeline (material model -> Lorentzian slice ->
zero-padded autocorrelation), on a fine grid, then block-averaged to the ML size.

Grid note: the slice spans +-k_half and the QPI spans +-2 k_half, both on n_out pixels,
so a circle of radius r pixels in the slice gives its 2kF ring at r pixels in the QPI.
Input and target features line up spatially, which suits a U-Net.

Splits (by kF, so the test of generalisation is explicit):
    train / val / test   kF inside kF_train
    ood_small            circles smaller than anything trained on
    ood_large            circles larger than anything trained on
    cu111                the real Cu(111) parameters at the pipeline's energies
"""
from pathlib import Path
import json
import numpy as np

from qpipe import get_material, make_grid, load_config, material_config
from qpipe.materials import HB2M, k_fermi_parabolic
from qpipe.slicing import lorentzian
from qpipe.qpi import autocorrelate, block_average, downsample_axis, q_axis

SPLITS = ("train", "val", "test", "ood_small", "ood_large", "cu111")
PARAMS = ("kF", "m_eff", "E0", "E", "eta", "t",   # NaN where a dataset has no such parameter
          "k_half", "lattice", "n_bands")         # bands set only


def ml_settings(cfg=None):
    cfg = cfg or load_config()
    if "ml" not in cfg:
        raise KeyError("config.yaml has no `ml:` section")
    return cfg["ml"], cfg


def dataset_path(cfg):
    """data/ml/<ml.dataset>.npz (set ml.dataset, or pass --dataset, to switch)."""
    ml, _ = ml_settings(cfg)
    return cfg["_paths"]["data"] / "ml" / f"{ml['dataset']}.npz"


class ParabolicGenerator:
    def __init__(self, d):
        self.mat = get_material("Parabolic_Cu111")
        self.n_calc, self.n_out = int(d["n_calc"]), int(d["n_out"])
        if self.n_calc % self.n_out:
            raise ValueError("n_calc must be a multiple of n_out")
        self.grid = make_grid(self.mat, self.n_calc, d["k_half"])
        self.KX, self.KY = self.grid.KX, self.grid.KY
        self.k_axis = downsample_axis(self.grid.k, self.n_out)             # 1/Å
        self.q_axis = downsample_axis(q_axis(self.grid.k), self.n_out)     # 1/Å

    def pair(self, kF, m_eff, E0, eta):
        """One (x = QPI, y = slice) pair at ML size. x has C(q=0) = 1, y has max 1."""
        E = E0 + HB2M / m_eff * kF ** 2
        Ek, _ = self.mat.evaluate(self.KX, self.KY, m_eff=m_eff, E0=E0)
        A = lorentzian(Ek - E, eta)
        C = autocorrelate(A)
        C /= C[self.n_calc, self.n_calc]
        x = block_average(C, self.n_out)
        y = block_average(A, self.n_out)
        y /= y.max()
        return x, y, E

    def random_split(self, count, kF_range, d, rng):
        kF = rng.uniform(*kF_range, count)
        m = rng.uniform(*d["m_eff"], count)
        E0 = rng.uniform(*d["E0"], count)
        eta = rng.uniform(*d["eta"], count)
        return self._build(kF, m, E0, eta)

    def cu111_split(self, cfg):
        """Real Cu(111) parameters at every energy of the pipeline's sweep."""
        mc = material_config(cfg, "Parabolic_Cu111")
        p = mc["params"]
        E = mc["energies"]
        kF = k_fermi_parabolic(E, **p)
        keep = kF > 0
        n = keep.sum()
        return self._build(kF[keep], np.full(n, p["m_eff"]), np.full(n, p["E0"]),
                           np.full(n, mc["slicing"]["width"]))

    def _build(self, kF, m, E0, eta):
        n = len(kF)
        x = np.empty((n, self.n_out, self.n_out), np.float16)
        y = np.empty_like(x)
        E = np.empty(n)
        for i in range(n):
            xi, yi, E[i] = self.pair(kF[i], m[i], E0[i], eta[i])
            x[i], y[i] = xi, yi
        return x, y, {"kF": kF, "m_eff": m, "E0": E0, "E": E, "eta": eta}


class GrapheneGenerator:
    """Graphene conduction band: at energy E the slice is six small pockets at the zone
    corners K/K' (round at low E, triangular as E grows). Random hopping t, energy E and
    Lorentzian width eta; splits by energy (so pocket size), like kF for the circles.

    Computed in k·a (graphene's native unit) and saved in 1/Å like the parabolic set.
    Window +-k_half k·a holds the whole first zone (corners at |K| = 4.19); the next copies
    of the pockets start at 2|K| = 8.4, outside even the window's corners.
    No circle about k = 0, so kF (and the circle-only radius metrics) are NaN here."""
    splits = ("train", "val", "test", "ood_small", "ood_large")

    def __init__(self, d):
        self.mat = get_material("Graphene")
        self.n_calc, self.n_out = int(d["n_calc"]), int(d["n_out"])
        if self.n_calc % self.n_out:
            raise ValueError("n_calc must be a multiple of n_out")
        self.grid = make_grid(self.mat, self.n_calc, d["k_half"])
        self.KX, self.KY = self.grid.KX, self.grid.KY
        k = self.grid.k_invA
        self.k_axis = downsample_axis(k, self.n_out)                       # 1/Å
        self.q_axis = downsample_axis(q_axis(k), self.n_out)               # 1/Å

    def pair(self, E, t, eta):
        Ec, _ = self.mat.evaluate(self.KX, self.KY, t=t)
        A = lorentzian(Ec - E, eta)
        C = autocorrelate(A)
        C /= C[self.n_calc, self.n_calc]
        x = block_average(C, self.n_out)
        y = block_average(A, self.n_out)
        y /= y.max()
        return x, y

    def split(self, name, d, rng):
        E_range = d["E_train"] if name in ("train", "val", "test") else d[f"E_{name}"]
        n = int(d["n"][name])
        E = rng.uniform(*E_range, n)
        t = rng.uniform(*d["t"], n)
        eta = rng.uniform(*d["eta"], n)
        x = np.empty((n, self.n_out, self.n_out), np.float16)
        y = np.empty_like(x)
        for i in range(n):
            x[i], y[i] = self.pair(E[i], t[i], eta[i])
        nan = np.full(n, np.nan)
        return x, y, {"kF": nan, "m_eff": nan, "E0": nan, "E": E, "eta": eta, "t": t}


def _parabolic_splits(ml, cfg, rng):
    d = ml["data"]
    gen = ParabolicGenerator(d)
    ranges = {"train": d["kF_train"], "val": d["kF_train"], "test": d["kF_train"],
              "ood_small": d["kF_ood_small"], "ood_large": d["kF_ood_large"]}
    for s in SPLITS:
        if s == "cu111":
            x, y, prm = gen.cu111_split(cfg)
        else:
            x, y, prm = gen.random_split(int(d["n"][s]), ranges[s], d, rng)
        prm["t"] = np.full(len(x), np.nan)
        yield s, x, y, prm
    yield gen, d


def _graphene_splits(ml, cfg, rng):
    d = ml["data_graphene"]
    gen = GrapheneGenerator(d)
    for s in gen.splits:
        x, y, prm = gen.split(s, d, rng)
        yield s, x, y, prm
    yield gen, d


def _bands_splits(ml, cfg, rng):
    from .bands import BandsGenerator
    d = ml["data_bands"]
    gen = BandsGenerator(d)
    for s in gen.splits:
        x, y, prm = gen.split(s, d, rng)
        yield s, x, y, prm
    yield gen, d


DATASETS = {"parabolic": _parabolic_splits, "graphene": _graphene_splits, "bands": _bands_splits}
MIXED = ("parabolic", "graphene")     # the sets combined by ml.dataset: mixed


def component_path(cfg, name):
    """data/ml/<name>.npz for one of the sets (whatever ml.dataset currently says)."""
    return cfg["_paths"]["data"] / "ml" / f"{name}.npz"


def make_mixed_dataset(cfg, verbose=True):
    """Concatenate the train and val splits of every set in MIXED (made first if missing).
    Both sets use the same pixel grid layout, so k = 0 sits at the same sub-pixel spot
    (the symmetric output layer needs that); the circles' k_axis is stored."""
    parts = []
    for name in MIXED:
        path = component_path(cfg, name)
        if not path.exists():
            sub = dict(cfg, ml=dict(cfg["ml"], dataset=name))
            make_dataset(sub, verbose=verbose)
        parts.append(load_ml_data(path))
    deltas = {round(float((len(d["k_axis"]) - 1) + 2 * d["k_axis"][0] / (d["k_axis"][1] - d["k_axis"][0])), 6)
              for d in parts}
    if len(deltas) != 1:
        raise ValueError("the mixed sets put k = 0 at different sub-pixel spots")
    names = ["train", "val"]
    idx = [np.concatenate([split_index(d, s) for s in names]) for d in parts]
    label = [np.array([names.index(d["split_names"][j]) for j in d["split"][i]], np.int8)
             for d, i in zip(parts, idx)]
    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, x=np.concatenate([d["x"][i] for d, i in zip(parts, idx)]),
        y=np.concatenate([d["y"][i] for d, i in zip(parts, idx)]),
        split=np.concatenate(label), split_names=np.array(names),
        k_axis=parts[0]["k_axis"], q_axis=parts[0]["q_axis"],
        meta_json=np.array(json.dumps({"dataset": "mixed", "components": list(MIXED)})),
        **{p: np.concatenate([d[p][i] if p in d else np.full(len(i), np.nan)    # older files lack t
                              for d, i in zip(parts, idx)]) for p in PARAMS})
    if verbose:
        for s in names:
            n = [int((d["split"][i] == d["split_names"].index(s)).sum()) for d, i in zip(parts, idx)]
            print(f"  {s:10s} " + " + ".join(f"{k} {name}" for k, name in zip(n, MIXED)))
        print(f"  saved {out}")
    return out


def make_dataset(cfg=None, verbose=True):
    ml, cfg = ml_settings(cfg)
    name = ml["dataset"]
    if name == "mixed":
        return make_mixed_dataset(cfg, verbose)
    if name not in DATASETS:
        raise KeyError(f"unknown ml.dataset {name!r}; choose from {sorted(DATASETS)}")
    seed = (ml["data"] if name == "parabolic" else ml[f"data_{name}"]).get("seed", 0)
    rng = np.random.default_rng(seed)

    names, xs, ys, labels, params = [], [], [], [], {p: [] for p in PARAMS}
    for item in DATASETS[name](ml, cfg, rng):
        if len(item) == 2:                      # last item: the generator and its settings
            gen, d = item
            break
        s, x, y, prm = item
        names.append(s)
        xs.append(x); ys.append(y); labels.append(np.full(len(x), len(names) - 1, np.int8))
        for p in PARAMS:
            params[p].append(prm[p] if p in prm else np.full(len(x), np.nan))
        if verbose:
            size = (f"kF {prm['kF'].min():.3f}..{prm['kF'].max():.3f} 1/Å" if name == "parabolic"
                    else f"E {prm['E'].min():.2f}..{prm['E'].max():.2f} eV")
            print(f"  {s:10s} {len(x):5d} samples   {size}")

    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, x=np.concatenate(xs), y=np.concatenate(ys), split=np.concatenate(labels),
        split_names=np.array(names), k_axis=gen.k_axis, q_axis=gen.q_axis,
        meta_json=np.array(json.dumps({"dataset": name, "data": d, "units": "1/Angstrom"})),
        **{p: np.concatenate(v) for p, v in params.items()})
    if verbose:
        print(f"  saved {out}")
    return out


def load_ml_data(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d["meta"] = json.loads(str(d.pop("meta_json")))
    d["split_names"] = [str(s) for s in d["split_names"]]
    return d


def split_index(data, name):
    return np.flatnonzero(data["split"] == data["split_names"].index(name))


def transform_input(x, kind="sqrt"):
    """Compress the QPI dynamic range (the q = 0 peak dwarfs the rings).
    Works on numpy arrays and torch tensors."""
    if kind == "none":
        return x
    if kind == "sqrt":
        # floor at 1e-8 (not 0): sqrt has an infinite slope at 0, which would give NaN
        # gradients in the physics loss. Same floor in numpy and torch so they match.
        return x.clip(1e-8) ** 0.5
    if kind == "log":
        try:
            import torch
            if isinstance(x, torch.Tensor):
                return (torch.log10(x.clamp_min(0) + 1e-3) + 3) / 3
        except ImportError:
            pass
        return (np.log10(np.clip(x, 0, None) + 1e-3) + 3) / 3
    raise ValueError(f"unknown input_transform {kind!r}")
