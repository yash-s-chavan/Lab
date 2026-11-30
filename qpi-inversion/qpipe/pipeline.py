
"""The forward pipeline:  material -> grid -> bands -> slices -> QPI -> dataset file (+ plots).

    from qpipe import load_config
    from qpipe.pipeline import build_dataset, run
    ds = build_dataset(load_config(), "Graphene")        # in memory, nothing saved
    run(load_config(), ["Graphene"])                     # saves data/Graphene.npz + GIF
"""
import time
import numpy as np

from .config import material_config
from .grid import make_grid, to_ka, to_invA
from .io import Dataset, save_dataset
from .lattice import inside_bz
from .materials import get_material
from .qpi import compute_qpi, q_axis, downsample_axis
from .slicing import make_slices, select_band, contour_thickness_px


def build_dataset(cfg, name, verbose=True):
    mat = get_material(name)
    mc = material_config(cfg, name)
    g_cfg, s_cfg, q_cfg = mc["grid"], mc["slicing"], mc["qpi"]
    energies = mc["energies"]
    band = mc["energies_spec"]["band"]

    grid = make_grid(mat, g_cfg["n"], g_cfg["k_half"])
    E_cond, E_val = mat.evaluate(grid.KX, grid.KY, **mc["params"])
    E_band = select_band(mat, E_cond, E_val, band)

    # resolution check: is the contour at least ~1 pixel thick?
    thick = np.array([contour_thickness_px(E_band, E, grid.dk, s_cfg["width"]) for E in energies])
    thin = energies[np.nan_to_num(thick, nan=np.inf) < 1.0]
    if verbose and len(thin):
        print(f"  note: contour thinner than a pixel at {len(thin)} energies "
              f"({thin[0]:+.3f}..{thin[-1]:+.3f} eV); may look beaded. "
              f"Raise grid.n, lower grid.k_half, or raise slicing.width.")
    empty = energies[np.isnan(thick)]
    if verbose and len(empty):
        print(f"  note: no states on the grid at {len(empty)} energies (blank frames)")

    slices = make_slices(E_band, energies, s_cfg["shape"], s_cfg["width"])

    mask = None
    if q_cfg.get("mask_bz") and mat.lattice != "free":
        KXa, KYa = np.meshgrid(grid.k_ka, grid.k_ka)
        mask = inside_bz(KXa, KYa, mat.lattice)
    size = q_cfg.get("save_size") or 2 * grid.n
    qpi = compute_qpi(slices, save_size=size, mask=mask)
    q_native = downsample_axis(q_axis(grid.k), size)

    config_record = {k: v for k, v in mc.items() if k != "energies"}
    return Dataset(
        material=name, native_unit=mat.native_unit, a_A=mat.a_A, lattice=mat.lattice,
        band=band, lineshape=s_cfg["shape"], width=float(s_cfg["width"]),
        energies=energies, k_ka=grid.k_ka, k_invA=grid.k_invA,
        q_ka=to_ka(q_native, mat.native_unit, mat.a_A),
        q_invA=to_invA(q_native, mat.native_unit, mat.a_A),
        E_band=E_band.astype(np.float32), slices=slices, qpi=qpi,
        params=mc["params"], config=config_record)


def run_material(cfg, name, plots=True, verbose=True):
    t0 = time.time()
    if verbose:
        print(f"[{name}]")
    ds = build_dataset(cfg, name, verbose)
    path = save_dataset(ds, cfg["_paths"]["data"] / f"{name}.npz")
    if verbose:
        print(f"  {ds.summary()}")
        print(f"  saved {path}")
    if plots:
        from .viz import animate
        v = material_config(cfg, name).get("viz", {})
        files = animate(ds, cfg["_paths"]["outputs"] / name, fps=v.get("fps", 8),
                        k_view=v.get("k_view"), same_scale=v.get("same_scale", True))
        if verbose:
            print("  animation: " + ", ".join(str(f) for f in files))
    if verbose:
        print(f"  done in {time.time() - t0:.1f} s")
    return path


def run(cfg, names, plots=True, verbose=True):
    return [run_material(cfg, n, plots, verbose) for n in names]

