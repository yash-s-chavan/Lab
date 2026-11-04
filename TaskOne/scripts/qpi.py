import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.path import Path as MplPath

from slice_bands import hex_bz

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------- settings ----------------
MASK_BZ = False       # True: zero the slice outside the first BZ before correlating
SAVE_SIZE = 256       # stored QPI maps are block-averaged to SAVE_SIZE x SAVE_SIZE (matches slices)
DISPLAY_PCT = 99.5    # colour scale = this percentile of each frame (display only)
CENTER_HIDE = 0.3     # hide |q| < this when picking the colour scale (q=0 peak is huge)
HONEYCOMB = ("Graphene", "h-BN", "MoS2_1L")


# ---------------- core ----------------
def autocorrelate(A):
    """C(q) = sum_k A(k) A(k+q). Zero-padded to 2x size -> no wrap-around.
    Output shape (2*n0, 2*n1), with q = 0 at index (n0, n1)."""
    n0, n1 = A.shape
    F = np.fft.rfft2(A, s=(2 * n0, 2 * n1))
    C = np.fft.irfft2(np.abs(F) ** 2, s=(2 * n0, 2 * n1))
    return np.fft.fftshift(C)


def q_axes(kx, ky):
    n1, n0 = len(kx), len(ky)
    qx = (np.arange(2 * n1) - n1) * (kx[1] - kx[0])
    qy = (np.arange(2 * n0) - n0) * (ky[1] - ky[0])
    return qx, qy


def block_average(C, size):
    f0, f1 = C.shape[0] // size, C.shape[1] // size
    assert C.shape == (size * f0, size * f1), "SAVE_SIZE must divide the padded grid size"
    return C.reshape(size, f0, size, f1).mean(axis=(1, 3))


def bz_mask(kx, ky):
    KX, KY = np.meshgrid(kx, ky)
    inside = MplPath(hex_bz()).contains_points(np.c_[KX.ravel(), KY.ravel()], radius=1e-9)
    return inside.reshape(KX.shape)


def k_point_q_vectors():
    """All q connecting two different BZ corners (K-K, K-K'): where inter-valley rings appear."""
    c = hex_bz()[:-1]
    d = (c[:, None, :] - c[None, :, :]).reshape(-1, 2)
    d = d[np.hypot(d[:, 0], d[:, 1]) > 1e-6]
    return np.unique(np.round(d, 6), axis=0)


def display_vmax(img, qx, qy):
    QX, QY = np.meshgrid(qx, qy)
    vals = img[np.hypot(QX, QY) >= CENTER_HIDE]
    v = np.percentile(vals, DISPLAY_PCT)
    return v if v > 0 else 1.0


# ---------------- sanity check: circle -> ring at 2k ----------------
def circle_test(k0=1.0, n=256, half=4.5, sigma=0.05):
    k = np.linspace(-half, half, n)
    KX, KY = np.meshgrid(k, k)
    A = np.exp(-(np.hypot(KX, KY) - k0) ** 2 / (2 * sigma ** 2))

    C = autocorrelate(A)
    qx, qy = q_axes(k, k)
    QX, QY = np.meshgrid(qx, qy)
    Q = np.hypot(QX, QY)

    dq = k[1] - k[0]
    bins = np.arange(0, 3 * k0 + dq, dq)
    sums, _ = np.histogram(Q, bins, weights=C)
    counts, _ = np.histogram(Q, bins)
    prof = sums / np.maximum(counts, 1)
    centers = 0.5 * (bins[1:] + bins[:-1])

    search = centers > 1.2 * k0                 # skip the trivial q = 0 peak
    q_peak = centers[search][np.argmax(prof[search])]
    ok = abs(q_peak - 2 * k0) < 3 * sigma + dq
    print(f"[circle test] k0 = {k0:.3f}  ->  ring found at |q| = {q_peak:.3f}  "
          f"(expected 2k0 = {2*k0:.3f})  {'PASS' if ok else 'FAIL'}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(A, origin="lower", extent=[k[0], k[-1], k[0], k[-1]], cmap="magma")
    ax[0].set_title(f"slice: circle, k0 = {k0}"); ax[0].set_xlabel("kx"); ax[0].set_ylabel("ky")
    ax[1].imshow(C, origin="lower", extent=[qx[0], qx[-1], qy[0], qy[-1]], cmap="magma",
                 vmax=display_vmax(C, qx, qy))
    t = np.linspace(0, 2 * np.pi, 200)
    ax[1].plot(2 * k0 * np.cos(t), 2 * k0 * np.sin(t), "c--", lw=1, label="|q| = 2k0")
    ax[1].set_xlim(-3 * k0, 3 * k0); ax[1].set_ylim(-3 * k0, 3 * k0)
    ax[1].set_title("QPI (autocorrelation)"); ax[1].set_xlabel("qx"); ax[1].set_ylabel("qy")
    ax[1].legend(loc="upper right")
    ax[2].plot(centers, prof / prof[search].max(), "k")
    ax[2].axvline(2 * k0, color="c", ls="--", label="2k0")
    ax[2].axvline(q_peak, color="r", ls=":", label=f"peak {q_peak:.2f}")
    ax[2].set_ylim(0, 1.5); ax[2].set_xlabel("|q|"); ax[2].set_ylabel("radial average (norm.)")
    ax[2].set_title("radial profile"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "circle_test.png", dpi=110)
    plt.close(fig)
    return ok


# ---------------- full material ----------------
def qpi_stack(material):
    d = np.load(DATA / f"{material}_slices.npz")
    energies, kx, ky = d["energies"], d["kx"], d["ky"]
    slices = d["slices"].astype(np.float64)
    if MASK_BZ and material in HONEYCOMB:
        slices = slices * bz_mask(kx, ky)[None]

    qx_full, qy_full = q_axes(kx, ky)
    f = 2 * len(kx) // SAVE_SIZE
    qx = qx_full.reshape(SAVE_SIZE, f).mean(axis=1)
    qy = qy_full.reshape(SAVE_SIZE, f).mean(axis=1)

    qpi = np.zeros((len(energies), SAVE_SIZE, SAVE_SIZE), dtype=np.float32)
    for i, A in enumerate(slices):
        C = autocorrelate(A)
        peak = C.max()
        if peak > 0:            # energy with no states (e.g. inside a gap) stays all-zero
            C = C / peak        # normalise: q = 0 value = 1
        qpi[i] = block_average(C, SAVE_SIZE)

    np.savez_compressed(DATA / f"{material}_qpi.npz", energies=energies, qx=qx, qy=qy,
                        qpi=qpi, mask_bz=MASK_BZ)
    print(f"{material}: {len(energies)} QPI maps, {SAVE_SIZE}x{SAVE_SIZE}, "
          f"q range +-{qx.max():.2f}")
    return energies, kx, ky, d["slices"], qx, qy, qpi


def animate(material, energies, kx, ky, slices, qx, qy, qpi):
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    im0 = a0.imshow(slices[0], origin="lower", extent=[kx[0], kx[-1], ky[0], ky[-1]],
                    cmap="magma", vmin=0, vmax=1)
    im1 = a1.imshow(qpi[0], origin="lower", extent=[qx[0], qx[-1], qy[0], qy[-1]],
                    cmap="magma", vmin=0, vmax=display_vmax(qpi[0], qx, qy))
    if material in HONEYCOMB:
        bz = hex_bz()
        a0.plot(bz[:, 0], bz[:, 1], color="cyan", lw=1, alpha=0.6)
        qv = k_point_q_vectors()
        a1.plot(qv[:, 0], qv[:, 1], "o", mfc="none", mec="cyan", ms=6, alpha=0.7,
                label="K-K / K-K' vectors")
        a1.legend(loc="upper right", fontsize=8)
    a0.set_xlabel(r"$k_x a$"); a0.set_ylabel(r"$k_y a$"); a0.set_title("slice  A(k, E)")
    a1.set_xlabel(r"$q_x a$"); a1.set_ylabel(r"$q_y a$"); a1.set_title("QPI  C(q, E)")
    sup = fig.suptitle("")

    def update(i):
        im0.set_data(slices[i])
        im1.set_data(qpi[i])
        im1.set_clim(0, display_vmax(qpi[i], qx, qy))
        sup.set_text(f"{material}   E = {energies[i]:.2f} eV")
        return im0, im1, sup

    anim = FuncAnimation(fig, update, frames=len(energies), blit=False)
    anim.save(OUT / f"{material}_qpi.gif", writer=PillowWriter(fps=8))
    if FFMpegWriter.isAvailable():
        anim.save(OUT / f"{material}_qpi.mp4", writer=FFMpegWriter(fps=8, codec="libx264",
                  extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]))
    else:
        print("ffmpeg not found - saved GIF only")
    plt.close(fig)


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "Graphene"
    circle_test()
    if target == "test":
        return
    animate(target, *qpi_stack(target))


if __name__ == "__main__":
    main()