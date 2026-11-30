"""Plots and animations for datasets (slice | QPI side by side).

    animate(ds, "outputs/Graphene.gif")      # whole energy sweep
    fig = plot_frame(ds, energy=1.5)         # one frame, e.g. in a notebook
"""
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from .grid import UNIT_LABELS
from .lattice import bz_polygon, high_symmetry_points, scattering_vectors
from .materials import MATERIALS

CMAP = "magma"
DISPLAY_PCT = 99.5     # QPI colour scale: this percentile of each frame ...
CENTER_PX = 3          # ... ignoring this many pixels around the huge q = 0 peak


def _edges(axis):
    d = axis[1] - axis[0]
    return [axis[0] - d / 2, axis[-1] + d / 2]


def _qpi_vmax(img, q, q_view):
    QX, QY = np.meshgrid(q, q)
    dq = q[1] - q[0]
    sel = (np.hypot(QX, QY) > CENTER_PX * dq)
    if q_view:
        sel &= (np.abs(QX) <= q_view) & (np.abs(QY) <= q_view)
    v = np.percentile(img[sel], DISPLAY_PCT) if sel.any() else 0
    return v if v > 0 else 1.0


def _setup(ds, k_view=None, same_scale=True):
    """Build the two-panel figure. Returns (fig, update(i)).

    same_scale=True (default): both panels use the SAME axis range (the QPI's), so the
    2kF ring visibly comes out twice the size of the kF circle. False: the slice panel
    is zoomed to half the QPI range, which makes the two look the same size.
    """
    mat = MATERIALS.get(ds.material)
    unit = ds.native_unit
    k, q = ds.k(), ds.q()
    to_native = 1.0 if unit == "ka" else 1.0 / ds.a_A          # lattice geometry is in k·a
    q_view = 2 * k_view if k_view else None

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    im0 = a0.imshow(ds.slices[0], origin="lower", extent=_edges(k) * 2, cmap=CMAP, vmin=0, vmax=1)
    im1 = a1.imshow(ds.qpi[0], origin="lower", extent=_edges(q) * 2, cmap=CMAP, vmin=0,
                    vmax=_qpi_vmax(ds.qpi[0], q, q_view))

    poly = bz_polygon(ds.lattice)
    if poly is not None:
        a0.plot(poly[:, 0] * to_native, poly[:, 1] * to_native, color="cyan", lw=1, alpha=0.6)
        for lab, (x, y) in high_symmetry_points(ds.lattice).items():
            a0.plot(x * to_native, y * to_native, "o", color="cyan", ms=3)
            a0.text(x * to_native, y * to_native, f" {lab}", color="cyan", fontsize=10, va="bottom")
    sv = scattering_vectors(ds.lattice) * to_native
    if len(sv):
        a1.plot(sv[:, 0], sv[:, 1], "o", mfc="none", mec="cyan", ms=7, alpha=0.7,
                label="zone-corner vectors (K–K′)")

    t = np.linspace(0, 2 * np.pi, 240)
    rings = None
    if mat is not None and mat.fermi_radius is not None:
        (r0,) = a0.plot([], [], "c--", lw=1, label=r"$k_F$ (analytic)")
        (r1,) = a1.plot([], [], "c--", lw=1, label=r"$2k_F$ (analytic)")
        rings = [r0, r1]
        if same_scale:      # the kF circle on the QPI panel too, for direct comparison
            (r2,) = a1.plot([], [], ":", color="white", lw=1, alpha=0.7,
                            label=r"$k_F$ (for comparison)")
            rings.append(r2)
        a0.legend(loc="upper right", fontsize=8)
    if len(sv) or rings:
        a1.legend(loc="upper right", fontsize=8)

    if same_scale:
        lim = q_view or np.abs(q).max()
        for a in (a0, a1):
            a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a0.set_facecolor("black")         # area outside the k window, same as empty slice
    elif k_view:
        a0.set_xlim(-k_view, k_view); a0.set_ylim(-k_view, k_view)
        a1.set_xlim(-q_view, q_view); a1.set_ylim(-q_view, q_view)
    lab = UNIT_LABELS[unit]
    a0.set_xlabel(f"$k_x$ ({lab})"); a0.set_ylabel(f"$k_y$ ({lab})")
    a1.set_xlabel(f"$q_x$ ({lab})"); a1.set_ylabel(f"$q_y$ ({lab})")
    a0.set_title("slice  A(k, E)"); a1.set_title("QPI  C(q, E)")
    sup = fig.suptitle("")

    def update(i):
        E = ds.energies[i]
        im0.set_data(ds.slices[i])
        im1.set_data(ds.qpi[i]); im1.set_clim(0, _qpi_vmax(ds.qpi[i], q, q_view))
        if rings:
            kF = float(mat.fermi_radius(E, **ds.params))
            rings[0].set_data(kF * np.cos(t), kF * np.sin(t))
            rings[1].set_data(2 * kF * np.cos(t), 2 * kF * np.sin(t))
            if len(rings) > 2:
                rings[2].set_data(kF * np.cos(t), kF * np.sin(t))
        sup.set_text(f"{ds.material}   E = {E:+.3f} eV   ({ds.lineshape}, width {ds.width} eV)")
        return im0, im1, sup

    update(0)
    return fig, update


def plot_frame(ds, energy=None, index=None, k_view=None, same_scale=True):
    """One slice | QPI frame, chosen by energy (nearest) or index."""
    if index is None:
        index = int(np.argmin(np.abs(ds.energies - (energy if energy is not None else 0.0))))
    fig, update = _setup(ds, k_view, same_scale)
    update(index)
    return fig


def animate(ds, path, fps=8, k_view=None, same_scale=True):
    """Save the full energy sweep as a GIF (and an MP4 alongside if ffmpeg exists)."""
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
        plt.switch_backend("Agg")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, update = _setup(ds, k_view, same_scale)
    anim = FuncAnimation(fig, update, frames=len(ds.energies), blit=False)
    anim.save(path.with_suffix(".gif"), writer=PillowWriter(fps=fps))
    written = [path.with_suffix(".gif")]
    if FFMpegWriter.isAvailable():
        anim.save(path.with_suffix(".mp4"), writer=FFMpegWriter(
            fps=fps, codec="libx264", extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]))
        written.append(path.with_suffix(".mp4"))
    plt.close(fig)
    return written