"""Every dashboard figure, as plain matplotlib functions returning a Figure.

Kept separate from Streamlit so each figure can be made and checked on its own
(e.g. in a notebook or for slides):  fig = inspector_row(r, i); fig.savefig(...)
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from qpipe.qpi import radial_profile
from qpipe.materials import k_fermi_parabolic
from ml.data import transform_input
from .loaders import SPLIT_LABELS, split_mask, train_range, is_circles, size_key


def _size_label(r, i):
    return f"k$_F$ = {r['kF'][i]:.3f}" if is_circles(r) else f"E = {r['E'][i]:.2f} eV"

CMAP = "magma"
ERR_CMAP = "RdBu_r"
SPLIT_COLORS = {"train": "#9aa3b2", "val": "#6b7a90", "test": "#2b6cb0",
                "ood_small": "#d97706", "ood_large": "#c0262d", "cu111": "#0f9d76"}
TRAIN_SHADE = "#2b6cb0"


def _edges(a):
    d = a[1] - a[0]
    return [a[0] - d / 2, a[-1] + d / 2] * 2


def _circle(ax, r, **kw):
    t = np.linspace(0, 2 * np.pi, 240)
    ax.plot(r * np.cos(t), r * np.sin(t), **kw)


def _image(ax, img, axis, title, unit_label, cmap=CMAP, **kw):
    im = ax.imshow(img, origin="lower", extent=_edges(axis), cmap=cmap, **kw)
    # beyond the image's own window (when axes are widened), use the colormap's "zero" colour
    if cmap == CMAP:
        ax.set_facecolor("black")
    elif cmap == ERR_CMAP:
        ax.set_facecolor(plt.get_cmap(ERR_CMAP)(0.5))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f"{unit_label}$_x$ (1/Å)", fontsize=9)
    ax.set_ylabel(f"{unit_label}$_y$ (1/Å)", fontsize=9)
    ax.tick_params(labelsize=8)
    return im


# ------------------------------------------------------------ tab 1: the problem
def problem_figure(ds, energy):
    """Cu(111): slice -> QPI at one energy, with k_F / 2k_F, plus radial profile."""
    i = int(np.argmin(np.abs(ds.energies - energy)))
    E = ds.energies[i]
    kF = float(k_fermi_parabolic(E, **ds.params))
    k, q = ds.k("invA"), ds.q("invA")
    lim = 0.9                      # SAME axis range on both panels: the QPI ring looks 2x the circle

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    _image(ax[0], ds.slices[i], k, f"constant-energy slice at E = {E:+.2f} eV", "k", vmin=0, vmax=1)
    _circle(ax[0], kF, color="cyan", ls="--", lw=1)
    ax[0].set_facecolor("black")

    shown = transform_input(ds.qpi[i].astype(float))
    _image(ax[1], shown, q, "QPI map", "q")
    _circle(ax[1], 2 * kF, color="cyan", ls="--", lw=1)
    _circle(ax[1], kF, color="white", ls=":", lw=1, alpha=0.7)
    for a in ax[:2]:
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)

    c, p = radial_profile(ds.qpi[i].astype(float), q, max_q=lim)
    sel = c > 0.02
    ax[2].plot(c[sel], p[sel] / p[sel].max(), color="#3b4a63", lw=2)
    ax[2].axvline(2 * kF, color="#0f9d76", ls="--", lw=1.5, label=f"2k$_F$ = {2 * kF:.3f} 1/Å")
    ax[2].axvline(kF, color="#9aa3b2", ls=":", lw=1.5, label=f"k$_F$ = {kF:.3f} 1/Å")
    ax[2].set_xlabel("|q| (1/Å)"); ax[2].set_ylabel("QPI intensity (radial average, scaled)")
    ax[2].set_title("QPI radial profile", fontsize=11)
    ax[2].legend(frameon=False); ax[2].set_ylim(0, 1.1)
    for s in ("top", "right"):
        ax[2].spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ tab 2: the data
def kf_histogram(r):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    rng = train_range(r)
    if rng:
        ax.axvspan(*rng, color=TRAIN_SHADE, alpha=0.08, lw=0)
        ax.text(np.mean(rng), 1.02, "training range", transform=ax.get_xaxis_transform(),
                ha="center", color=TRAIN_SHADE, fontsize=9)
    v = size_key(r)
    bins = np.linspace(v.min() * 0.9, v.max() * 1.02, 45)
    for s in r["split_names"]:
        m = split_mask(r, s)
        if m.any():
            ax.hist(v[m], bins=bins, histtype="stepfilled", alpha=0.55,
                    color=SPLIT_COLORS.get(s), label=f"{SPLIT_LABELS.get(s, s)} ({m.sum()})")
    ax.set_xlabel("circle radius k$_F$ (1/Å)" if is_circles(r) else "energy E (eV)")
    ax.set_ylabel("samples")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def example_pairs(r, rows):
    """A few (QPI input, true slice) pairs side by side. rows: indices into r.
    QPI and slice share the same axes, so the QPI disk is visibly twice the circle."""
    fig, ax = plt.subplots(2, len(rows), figsize=(3.2 * len(rows), 6.4))
    ax = np.atleast_2d(ax).reshape(2, len(rows))
    lim = float(np.abs(r["q_axis"]).max())
    for j, i in enumerate(rows):
        s = r["split_names"][r["split"][i]]
        _image(ax[0, j], transform_input(r["x"][i].astype(float)), r["q_axis"],
               f"QPI input\n{SPLIT_LABELS.get(s, s)}", "q")
        _image(ax[1, j], r["y"][i].astype(float), r["k_axis"],
               f"true slice, {_size_label(r, i)}", "k", vmin=0, vmax=1)
        for a in ax[:, j]:
            a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ tab 3: accuracy vs size
def accuracy_figure(r, splits=None):
    splits = splits or [s for s in r["split_names"] if s != "train"]
    rng = train_range(r)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for a in ax:
        if rng:
            a.axvspan(*rng, color=TRAIN_SHADE, alpha=0.08, lw=0)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    lo, hi = r["kF"].min(), r["kF"].max()
    ax[0].plot([lo, hi], [lo, hi], color="#9aa3b2", lw=1, ls="--", label="perfect")
    if "m_radius_err_floor" in r:
        m = np.zeros(len(r["kF"]), bool)
        for s in splits:
            m |= split_mask(r, s)
        ax[1].scatter(r["kF"][m], 100 * r["m_radius_err_floor"][m], s=14, marker="x",
                      color="#c4cad4", lw=0.8, zorder=0,
                      label="measurement limit (true slice)")
        ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    for s in splits:
        m = split_mask(r, s)
        if not m.any():
            continue
        c = SPLIT_COLORS.get(s)
        ax[0].scatter(r["kF"][m], r["m_radius_pred"][m], s=10, alpha=0.6, color=c,
                      label=SPLIT_LABELS.get(s, s))
        ax[1].scatter(r["kF"][m], 100 * r["m_radius_err"][m], s=10, alpha=0.6, color=c)
    ax[1].axhline(0, color="#9aa3b2", lw=1, ls="--")
    ax[0].set_xlabel("true k$_F$ (1/Å)"); ax[0].set_ylabel("predicted k$_F$ (1/Å)")
    ax[0].set_title("predicted vs true circle radius", fontsize=11)
    ax[1].set_xlabel("true k$_F$ (1/Å)"); ax[1].set_ylabel("radius error (%)")
    ax[1].set_title("radius error vs k$_F$ (shaded: training range)", fontsize=11)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def binned_error(r, split_list, bins=12):
    """Median |radius error| (%) in k_F bins over the given splits."""
    m = np.zeros(len(r["kF"]), bool)
    for s in split_list:
        m |= split_mask(r, s)
    k, e = r["kF"][m], np.abs(r["m_radius_err"][m]) * 100
    edges = np.linspace(k.min(), k.max(), bins + 1)
    centres, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (k >= a) & (k <= b)
        if sel.any():
            centres.append((a + b) / 2); med.append(np.median(e[sel]))
    return np.array(centres), np.array(med)


# ------------------------------------------------------------ tab 4: inspector
def inspector_row(r, i):
    """QPI input | true slice | predicted slice | error map for one sample."""
    x, y, p = r["x"][i].astype(float), r["y"][i].astype(float), r["pred"][i].astype(float)
    k, q = r["k_axis"], r["q_axis"]
    circles = is_circles(r)
    kF, kp = float(r["kF"][i]), float(r["m_radius_pred"][i])
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
    _image(ax[0], transform_input(x), q, "QPI input", "q")
    _image(ax[1], y, k, f"true slice ({_size_label(r, i)})", "k", vmin=0, vmax=1)
    _image(ax[2], p, k, f"predicted slice (k$_F$ = {kp:.3f})" if circles else
           f"predicted slice (drift {r['m_drift_px'][i]:.1f} px)", "k", vmin=0, vmax=1)
    if circles:
        _circle(ax[0], 2 * kF, color="cyan", ls="--", lw=0.8)
        _circle(ax[2], kF, color="cyan", ls="--", lw=0.8)
    lim = max(np.abs(p - y).max(), 1e-3)
    im = _image(ax[3], p - y, k, "error: predicted − true", "k", cmap=ERR_CMAP, vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax[3], fraction=0.046, pad=0.04).ax.tick_params(labelsize=8)
    # one zoom for all four panels (sized to the QPI's 2kF ring), so the slice circle
    # visibly comes out half the size of the QPI ring
    half = min(float(np.abs(q).max()), max(2.6 * 2 * kF, 0.15)) if circles else float(np.abs(q).max())
    for a in ax:
        a.set_xlim(-half, half); a.set_ylim(-half, half)
    fig.tight_layout()
    return fig


def profile_figure(r, i):
    """Radial profile of true vs predicted slice, with k_F marked."""
    k = r["k_axis"]
    kF, kp = float(r["kF"][i]), float(r["m_radius_pred"][i])
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for img, lab, c in ((r["y"][i], "true slice", "#3b4a63"), (r["pred"][i], "prediction", "#d97706")):
        cc, pp = radial_profile(img.astype(float), k, max_q=np.abs(k).max())
        ax.plot(cc, pp, color=c, lw=2, label=lab)
    ax.axvline(kF, color="#3b4a63", ls="--", lw=1, label=f"true k$_F$ {kF:.3f}")
    ax.axvline(kp, color="#d97706", ls=":", lw=1.5, label=f"predicted k$_F$ {kp:.3f}")
    ax.set_xlim(0, min(abs(k[0]), 2.5 * kF + 0.05))
    ax.set_xlabel("|k| (1/Å)"); ax.set_ylabel("brightness (radial average)")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ tab 5: compare runs
def compare_rows(ra, ia, rb, ib):
    """Same sample, two runs: true slice | run A | run B | A error | B error."""
    y = ra["y"][ia].astype(float)
    k = ra["k_axis"]
    kF = float(ra["kF"][ia])
    circles = is_circles(ra)
    pa, pb = ra["pred"][ia].astype(float), rb["pred"][ib].astype(float)
    lim = max(np.abs(pa - y).max(), np.abs(pb - y).max(), 1e-3)
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    _image(ax[0], y, k, f"true slice ({_size_label(ra, ia)})", "k", vmin=0, vmax=1)
    for a, r, j in ((ax[1], ra, ia), (ax[2], rb, ib)):
        sub = (f"k$_F$ = {r['m_radius_pred'][j]:.3f}" if circles
               else f"drift {r['m_drift_px'][j]:.1f} px")
        _image(a, r["pred"][j].astype(float), k, f"{r['run']}\n{sub}", "k", vmin=0, vmax=1)
    _image(ax[3], pa - y, k, f"{ra['run']} error", "k", cmap=ERR_CMAP, vmin=-lim, vmax=lim)
    _image(ax[4], pb - y, k, f"{rb['run']} error", "k", cmap=ERR_CMAP, vmin=-lim, vmax=lim)
    half = min(abs(k[0]), 2.6 * kF + 0.05) if circles else abs(k[0])
    for a in ax:
        a.set_xlim(-half, half); a.set_ylim(-half, half)
    fig.tight_layout()
    return fig


def compare_error_curves(ra, rb, splits):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    rng = train_range(ra)
    if rng:
        ax.axvspan(*rng, color=TRAIN_SHADE, alpha=0.08, lw=0)
    for r, c in ((ra, "#2b6cb0"), (rb, "#d97706")):
        x, y = binned_error(r, splits)
        ax.plot(x, y, "o-", color=c, lw=2, ms=4, label=r["run"])
    ax.set_xlabel("true k$_F$ (1/Å)"); ax.set_ylabel("median |radius error| (%)")
    ax.set_title("median radius error vs k$_F$ (shaded: training range)", fontsize=11)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ model details
def training_curves(history):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    if not history:
        ax.text(0.5, 0.5, "no training history", ha="center", va="center", transform=ax.transAxes)
        return fig
    ep = [h["epoch"] for h in history]
    ax.plot(ep, [h["train_loss"] for h in history], color="#2b6cb0", lw=2, label="training")
    ax.plot(ep, [h["val_loss"] for h in history], color="#d97706", lw=2, label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_yscale("log")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig