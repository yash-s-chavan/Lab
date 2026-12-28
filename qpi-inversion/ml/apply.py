"""Apply a trained model to a material it has never seen.  python -m ml apply --run R --material M

The material's band model (qpipe/materials.py) is sliced across its energy sweep on the ML
grid (slice window +-k_half, QPI window +-2 k_half, n_out pixels), each slice turned into its
QPI, and only the QPI is given to the model. The true slices are kept for scoring.
Then HIO (ml/refine.py) cleans up the predictions.

Writes two normal run folders (one set, 'sweep', ordered by energy), so the dashboard shows them:
    runs/<run>_on_<material>/        network alone
    runs/<run>_on_<material>_hio/    network + HIO

k_half (native unit, k·a for lattice materials) sets how big the contours look in pixels.
The defaults place features roughly where the training sets put them.
"""
import json
import numpy as np

from qpipe import get_material, make_grid, material_config
from qpipe.qpi import autocorrelate, block_average, downsample_axis, q_axis
from qpipe.slicing import lorentzian
from .data import ml_settings, PARAMS
from .bands import contour_slope

# default window per lattice: the graphene training window for lattice materials (so pockets
# have similar pixel sizes and stay inside), the circles training window for free electrons
K_HALF = {"square": 5.5, "honeycomb": 5.5, "free": 0.5}
ETA = None          # Lorentzian width, eV. None = per energy, lines ~2 ML pixels thick
LINE_PX = 2.0       # (fine pixels x slope on the contour), the same rule as the bands set
N_CALC, N_OUT = 256, 128


def material_sweep(cfg, name, k_half, eta):
    """(x, y, E, eta, k_axis, q_axis) for every energy of the material's sweep, at ML size.
    The sweep's band (materials.py / config) is cond, val, or both: every contour of both
    bands at that energy, as in a real measurement."""
    mat = get_material(name)
    mc = material_config(cfg, name)
    grid = make_grid(mat, N_CALC, k_half)
    Ec, Ev = mat.evaluate(grid.KX, grid.KY, **mc["params"])
    band = mc["energies_spec"]["band"]
    bands = {"cond": [Ec], "val": [Ev], "both": [Ec, Ev]}[band]
    energies = np.asarray(mc["energies"], float)
    x = np.empty((len(energies), N_OUT, N_OUT), np.float32)
    y = np.empty_like(x)
    etas = np.empty(len(energies))
    for i, E in enumerate(energies):
        A = np.zeros_like(grid.KX)
        for Eband in bands:
            w = eta if eta else LINE_PX * grid.dk * contour_slope(Eband, E, grid.dk)
            A += lorentzian(Eband - E, w)
        etas[i] = w
        C = autocorrelate(A)
        C /= C[N_CALC, N_CALC]
        x[i] = block_average(C, N_OUT)
        y[i] = block_average(A, N_OUT)
        y[i] /= y[i].max()
    k = grid.k_invA                                         # ML files are in 1/Å
    return x, y, energies, etas, downsample_axis(k, N_OUT), downsample_axis(q_axis(k), N_OUT)


def apply(cfg=None, run=None, material="Silicon", k_half=None, eta=ETA, hio_iters=None,
          name=None, label=None, verbose=True):
    """name: output folder (default <run>_on_<material>); HIO goes to <name>_hio.
    label: title shown in the dashboard instead of the folder name (HIO adds " + HIO")."""
    import torch
    from .evaluate import load_model, predict
    from .metrics import per_sample, summarise
    from .refine import refine, ITERS
    from .train import run_dir
    from .data import transform_input

    ml, cfg = ml_settings(cfg)
    run = run or ml["run_name"]
    mat = get_material(material)
    k_half = k_half or K_HALF[mat.lattice]
    x, y, E, etas, k_axis, q_ax = material_sweep(cfg, material, k_half, eta)

    model, rcfg, device = load_model(cfg, run, k_axis)
    transform = rcfg["ml"]["input_transform"]
    pred = predict(model, transform_input(torch.from_numpy(x)[:, None], transform), device)

    n = len(E)
    nan = np.full(n, np.nan)
    metrics = per_sample(pred, y, x, nan, k_axis, transform)
    split = np.zeros(n, np.int8)
    params = {p: nan for p in PARAMS}
    params.update(E=E, eta=etas)

    out_name = name or f"{run}_on_{material}"
    rd = run_dir(cfg, out_name)
    rd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rd / "results.npz", index=np.arange(n), split=split, split_names=np.array(["sweep"]),
        x=x, y=y, pred=pred.astype(np.float16), k_axis=k_axis, q_axis=q_ax,
        **params, **{f"m_{k}": v for k, v in metrics.items()})
    (rd / "summary.json").write_text(json.dumps(
        {"run": out_name, "splits": {"sweep": {"n": n, **summarise(metrics)}}}, indent=2))
    ecfg = dict(rcfg, run=out_name, evaluated_from=run, unseen_material=material,
                window={"k_half": k_half, "unit": mat.native_unit},
                **({"label": label} if label else {}),
                eta=eta if eta else f"auto, {LINE_PX} fine px")
    ecfg["ml"] = dict(rcfg["ml"], dataset=material)
    (rd / "config.json").write_text(json.dumps(ecfg, indent=2))
    hist = run_dir(cfg, run) / "history.json"
    if hist.exists():
        (rd / "history.json").write_text(hist.read_text())
    if verbose:
        print(f"'{run}' on {material}: {n} energies {E[0]:.3f}..{E[-1]:.3f} eV, "
              f"window +-{k_half} {mat.native_unit}, eta {etas.min():.3f}..{etas.max():.3f} eV -> {rd}")
    return refine(cfg, run=out_name, splits=("sweep",), iters=hio_iters or ITERS, verbose=verbose)
