"""Load config.yaml and resolve the settings for one material."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import yaml

from .materials import get_material

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
SECTIONS = ("grid", "slicing", "qpi", "viz")


def deep_merge(base, override):
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(
            f"config file not found: {path}\n"
            f"config.yaml should sit in the project root (next to the qpipe/ folder), "
            f"or pass one explicitly:  python -m qpipe --config path/to/config.yaml <command>")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("defaults", {})
    cfg.setdefault("materials", {})
    cfg.setdefault("run", [])
    base = path.resolve().parent
    paths = cfg.get("paths", {})
    cfg["_paths"] = {"data": base / paths.get("data", "data"),
                     "outputs": base / paths.get("outputs", "outputs")}
    cfg["_source"] = str(path.resolve())
    return cfg


def material_config(cfg, name):
    """Fully resolved settings for one material: defaults <- material overrides,
    plus model params and the energy list."""
    mat = get_material(name)
    override = cfg["materials"].get(name) or {}
    unknown = set(override) - set(SECTIONS) - {"params", "energies"}
    if unknown:
        raise KeyError(f"config for {name}: unknown key(s) {sorted(unknown)}")

    mc = {sec: deep_merge(cfg["defaults"].get(sec, {}), override.get(sec)) for sec in SECTIONS}
    mc["params"] = {**mat.params, **(override.get("params") or {})}
    e = {**mat.energies, **(override.get("energies") or {})}
    mc["energies_spec"] = e
    mc["energies"] = np.round(np.arange(e["start"], e["stop"] + e["step"] / 2, e["step"]), 6)
    mc["name"] = name
    return mc
