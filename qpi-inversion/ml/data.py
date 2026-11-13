"""Synthetic training data for the parabolic stage (numpy only).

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
PARAMS = ("kF", "m_eff", "E0", "E", "eta")


def ml_settings(cfg=None):
    cfg = cfg or load_config()
    if "ml" not in cfg:
        raise KeyError("config.yaml has no `ml:` section")
    return cfg["ml"], cfg


def dataset_path(cfg):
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


def make_dataset(cfg=None, verbose=True):
    ml, cfg = ml_settings(cfg)
    d = ml["data"]
    gen = ParabolicGenerator(d)
    rng = np.random.default_rng(d.get("seed", 0))
    ranges = {"train": d["kF_train"], "val": d["kF_train"], "test": d["kF_train"],
              "ood_small": d["kF_ood_small"], "ood_large": d["kF_ood_large"]}

    xs, ys, labels, params = [], [], [], {p: [] for p in PARAMS}
    for s in SPLITS:
        if s == "cu111":
            x, y, prm = gen.cu111_split(cfg)
        else:
            x, y, prm = gen.random_split(int(d["n"][s]), ranges[s], d, rng)
        xs.append(x); ys.append(y); labels.append(np.full(len(x), SPLITS.index(s), np.int8))
        for p in PARAMS:
            params[p].append(prm[p])
        if verbose:
            print(f"  {s:10s} {len(x):5d} samples   kF {prm['kF'].min():.3f}..{prm['kF'].max():.3f} 1/Å")

    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, x=np.concatenate(xs), y=np.concatenate(ys), split=np.concatenate(labels),
        split_names=np.array(SPLITS), k_axis=gen.k_axis, q_axis=gen.q_axis,
        meta_json=np.array(json.dumps({"dataset": ml["dataset"], "data": d,
                                       "units": "1/Angstrom"})),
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
