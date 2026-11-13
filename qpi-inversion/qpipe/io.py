"""One standard dataset file per material run:  data/<material>.npz

Arrays
    energies (n_E,)          slice energies, eV
    k_ka, k_invA (n,)        k axis in both units
    q_ka, q_invA (m,)        q axis of the stored QPI maps, both units
    E_band (n, n)            band that was sliced (native-unit grid)
    slices (n_E, n, n)       peak-normalised slices
    qpi (n_E, m, m)          QPI maps, C(q=0) = 1
Metadata (JSON): material, native_unit, a_A, lattice, band, lineshape, width, params,
resolved config, qpipe version, creation time.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

ARRAYS = ("energies", "k_ka", "k_invA", "q_ka", "q_invA", "E_band", "slices", "qpi")
FORMAT_VERSION = 1


@dataclass
class Dataset:
    material: str
    native_unit: str
    a_A: float
    lattice: str
    band: str
    lineshape: str
    width: float
    energies: np.ndarray
    k_ka: np.ndarray
    k_invA: np.ndarray
    q_ka: np.ndarray
    q_invA: np.ndarray
    E_band: np.ndarray
    slices: np.ndarray
    qpi: np.ndarray
    params: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def k(self, unit=None):
        return self.k_ka if (unit or self.native_unit) == "ka" else self.k_invA

    def q(self, unit=None):
        return self.q_ka if (unit or self.native_unit) == "ka" else self.q_invA

    def summary(self):
        return (f"{self.material}: {len(self.energies)} energies "
                f"[{self.energies[0]:+.3f}, {self.energies[-1]:+.3f}] eV, slices "
                f"{self.slices.shape[1]}x{self.slices.shape[2]}, QPI "
                f"{self.qpi.shape[1]}x{self.qpi.shape[2]}, {self.lineshape} {self.width} eV")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_dataset(ds, path):
    from . import __version__
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format_version": FORMAT_VERSION, "qpipe_version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "material": ds.material, "native_unit": ds.native_unit, "a_A": ds.a_A,
        "lattice": ds.lattice, "band": ds.band, "lineshape": ds.lineshape, "width": ds.width,
        "params": _jsonable(ds.params), "config": _jsonable(ds.config),
    }
    arrays = {name: getattr(ds, name) for name in ARRAYS}
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta)), **arrays)
    return path


def load_dataset(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
        arrays = {name: d[name] for name in ARRAYS}
    return Dataset(
        material=meta["material"], native_unit=meta["native_unit"], a_A=meta["a_A"],
        lattice=meta["lattice"], band=meta["band"], lineshape=meta["lineshape"],
        width=meta["width"], params=meta["params"], config=meta["config"], meta=meta,
        **arrays)
