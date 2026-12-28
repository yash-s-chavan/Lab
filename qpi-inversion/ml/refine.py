"""Refine a run's predictions with Fienup's HIO.  python -m ml refine --run NAME

The network's slice is used as the starting guess for classic phase retrieval:
    1. Fourier step   keep the guess's Fourier PHASES, swap in the AMPLITUDES the QPI gives
                      (QPI = IFFT(|F|^2), so |F| = sqrt(FFT(QPI)))
    2. real-space step  the slice must be real, >= 0, zero in the padding, and symmetric
                      (p(k) = p(-k)). HIO (hybrid input-output) does not just clip pixels
                      that break these rules: it pushes them the other way (by beta), which
                      lets it climb out of the dead ends a plain clip-and-repeat gets stuck in.
Every few iterations the current answer is scored with the physics loss (the same number as
the "consistency" metric); the best one is kept, so a sample can only get better or stay put.

Needs no true slice, so it works on real data too. Reads runs/<run>/results.npz and writes
runs/<run>_hio/ (results.npz + summary.json, same format: the dashboard shows it as a run).

The stored QPI is block-averaged 2x2, so only the lower half of the Fourier amplitudes can be
recovered from it; the upper half is left free.
"""
import json
import time
import numpy as np

from .data import ml_settings, transform_input
from .metrics import flip_through_zero, per_sample, qpi_of_slice, summarise

ITERS = 500
BETA = 0.5
CHECK_EVERY = 10


def run_dir(cfg, run):              # same as ml.train.run_dir, without importing torch
    return cfg["_paths"]["data"].parent / "runs" / run


def fourier_target(x):
    """Fourier amplitudes |F| of the (2n x 2n zero-padded) slice, from its n x n QPI map x.

    x is the 2n x 2n autocorrelation averaged over 2x2 blocks. At low frequencies that average
    just multiplies each Fourier component by cos(pi u / 2n) per axis, so divide it out.
    Returns (amplitudes, known): `known` marks the frequencies we could recover."""
    n = x.shape[0]
    N = 2 * n
    u = np.round(np.fft.fftfreq(n) * n).astype(int)        # coarse-grid frequencies
    low = np.where(np.abs(u) < n // 2)[0]
    box = np.abs(np.cos(np.pi * u[low] / N))                # 2x2 block-average response
    power = np.abs(np.fft.fft2(x))[np.ix_(low, low)] / np.outer(box, box)
    amp = np.zeros((N, N))
    known = np.zeros((N, N), bool)
    fine = u[low] % N                                       # same frequencies on the fine grid
    amp[np.ix_(fine, fine)] = np.sqrt(power)
    known[np.ix_(fine, fine)] = True
    return amp, known


def physics_loss(s, x, transform="sqrt"):
    return float(np.mean((transform_input(qpi_of_slice(s), transform)
                          - transform_input(x, transform)) ** 2))


def hio(start, x, k_axis, iters=ITERS, beta=BETA, transform="sqrt"):
    """Refine one slice. start, x: (n, n). Returns (best slice, its physics loss)."""
    n = start.shape[0]
    amp, known = fourier_target(x)
    inside = np.zeros((2 * n, 2 * n), bool)
    inside[:n, :n] = True                                   # the slice; the rest is padding

    def to_slice(g):
        s = np.clip(g[:n, :n], 0, None)
        return s / max(s.max(), 1e-12)

    g = np.zeros((2 * n, 2 * n))
    g[:n, :n] = start
    best, best_loss = start, physics_loss(start, x, transform)
    for it in range(iters):
        # 1. Fourier step: phases from the guess, amplitudes from the QPI (scaled to the guess,
        #    since overall brightness is not in the normalised QPI)
        G = np.fft.fft2(g)
        a = np.abs(G[known])
        scale = (a * amp[known]).sum() / max((amp[known] ** 2).sum(), 1e-30)
        G[known] = scale * amp[known] * np.exp(1j * np.angle(G[known]))
        gp = np.fft.ifft2(G).real
        gp[:n, :n] = 0.5 * (gp[:n, :n] + flip_through_zero(gp[:n, :n], k_axis))   # symmetric
        # 2. real-space step (HIO): keep pixels that obey the rules, push back the others
        ok = inside & (gp >= 0)
        g = np.where(ok, gp, g - beta * gp)
        if (it + 1) % CHECK_EVERY == 0:
            s = to_slice(np.where(ok, gp, 0))
            loss = physics_loss(s, x, transform)
            if loss < best_loss:
                best, best_loss = s, loss
    return best, best_loss


def refine(cfg=None, run=None, splits=("test",), iters=ITERS, beta=BETA, verbose=True):
    """HIO on every sample of `splits` in runs/<run>/results.npz -> runs/<run>_hio/."""
    ml, cfg = ml_settings(cfg)
    run = run or ml["run_name"]
    src = run_dir(cfg, run)
    r = np.load(src / "results.npz", allow_pickle=True)
    rcfg = json.loads((src / "config.json").read_text())
    transform = rcfg["ml"]["input_transform"]
    names = list(r["split_names"])
    wanted = [names.index(s) for s in splits if s in names]
    rows = np.where(np.isin(r["split"], wanted))[0]
    if not len(rows):
        raise SystemExit(f"run '{run}' has none of the splits {list(splits)} (has {names})")

    k_axis = r["k_axis"]
    xs, ys = r["x"][rows].astype(np.float64), r["y"][rows].astype(np.float64)
    before = r["pred"][rows].astype(np.float64)
    after = np.empty_like(before)
    t0 = time.time()
    for j in range(len(rows)):
        after[j], _ = hio(before[j], xs[j], k_axis, iters, beta, transform)
        if verbose and (j + 1) % 50 == 0:
            print(f"  {j + 1}/{len(rows)}  ({time.time() - t0:.0f} s)")

    kF = r["kF"][rows] if "kF" in r.files else np.full(len(rows), np.nan)
    metrics = per_sample(after, ys, xs, kF, k_axis, transform)
    split = r["split"][rows]
    summary = {"run": f"{run}_hio", "refined_from": run, "iters": iters, "beta": beta, "splits": {}}
    for k, s in enumerate(names):
        m = split == k
        if m.any():
            summary["splits"][s] = {"n": int(m.sum()), **summarise(metrics, m)}

    out = run_dir(cfg, f"{run}_hio")
    out.mkdir(parents=True, exist_ok=True)
    keep = {f: r[f][rows] for f in r.files
            if f not in ("x", "y", "pred", "split", "split_names", "k_axis", "q_axis")
            and not f.startswith("m_") and r[f].shape[:1] == r["split"].shape}
    np.savez_compressed(out / "results.npz", split=split, split_names=r["split_names"],
                        x=xs.astype(np.float32), y=ys.astype(np.float32),
                        pred=after.astype(np.float16), k_axis=k_axis, q_axis=r["q_axis"],
                        **keep, **{f"m_{k}": v for k, v in metrics.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "config.json").write_text(json.dumps(
        dict(rcfg, run=out.name, refined_from=run, hio={"iters": iters, "beta": beta},
             **({"label": rcfg["label"] + " + HIO"} if rcfg.get("label") else {})), indent=2))
    if (src / "history.json").exists():
        (out / "history.json").write_text((src / "history.json").read_text())

    if verbose:
        old = per_sample(before, ys, xs, kF, k_axis, transform)
        print(f"run '{run}' -> '{out.name}'  (HIO, {iters} iterations, beta {beta})")
        print("                  physics loss (true slice)       IoU aligned     lit ratio   improved")
        for k, s in enumerate(names):
            m = split == k
            if not m.any():
                continue
            med = lambda d, name: float(np.median(d[name][m]))
            better = int((metrics["consistency"][m] < old["consistency"][m] - 1e-12).sum())
            print(f"  {s:10s} n={m.sum():4d}  {med(old, 'consistency'):.1e} -> "
                  f"{med(metrics, 'consistency'):.1e} ({med(metrics, 'consistency_floor'):.1e})   "
                  f"{med(old, 'iou_aligned'):.2f} -> {med(metrics, 'iou_aligned'):.2f}   "
                  f"{med(old, 'lit_ratio'):.2f} -> {med(metrics, 'lit_ratio'):.2f}   "
                  f"{better}/{m.sum()}")
        print(f"saved {out / 'results.npz'}")
    return out
