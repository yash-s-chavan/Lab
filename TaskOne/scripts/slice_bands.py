import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from load_bands import load_bands

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------- settings ----------------
N = 512                # uniform grid size
SIGMA = 0.05            # eV, "crisp" broadening
ENERGY_RANGE = {        # (E_min, E_max, step) per material, conduction band
    "Graphene": (0.05, 3.50, 0.05),
}


def resample_uniform(m, n=N):
    """Linear interpolation of E_cond onto a uniform n x n grid over the same window."""
    interp = RegularGridInterpolator((m["ky"], m["kx"]), m["E_cond"], method="linear")
    kx = np.linspace(m["kx"].min(), m["kx"].max(), n)
    ky = np.linspace(m["ky"].min(), m["ky"].max(), n)
    KX, KY = np.meshgrid(kx, ky)
    E = interp(np.stack([KY.ravel(), KX.ravel()], axis=-1)).reshape(n, n)
    return kx, ky, E


def make_slices(E_grid, energies, sigma=SIGMA):
    return np.exp(-((E_grid[None] - energies[:, None, None]) ** 2) / (2 * sigma**2)).astype(np.float32)


def hex_bz():
    """Honeycomb BZ (Saito convention, k in units of 1/a): vertices = K points."""
    s3 = np.sqrt(3)
    v = np.array([(0, 4*np.pi/3), (2*np.pi/s3, 2*np.pi/3), (2*np.pi/s3, -2*np.pi/3),
                  (0, -4*np.pi/3), (-2*np.pi/s3, -2*np.pi/3), (-2*np.pi/s3, 2*np.pi/3)])
    return np.vstack([v, v[:1]])


def animate(material, kx, ky, energies, slices, overlay_bz=True):
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ext = [kx[0], kx[-1], ky[0], ky[-1]]
    im = ax.imshow(slices[0], origin="lower", extent=ext, cmap="magma", vmin=0, vmax=1)
    if overlay_bz:
        bz = hex_bz()
        ax.plot(bz[:, 0], bz[:, 1], color="cyan", lw=1, alpha=0.7)
        s3 = np.sqrt(3)
        for (x, y, lab) in [(0, 0, "Γ"), (2*np.pi/s3, 2*np.pi/3, "K"),
                            (0, 4*np.pi/3, "K'"), (2*np.pi/s3, 0, "M")]:
            ax.plot(x, y, "o", color="cyan", ms=3)
            ax.text(x + 0.12, y + 0.12, lab, color="cyan", fontsize=10)
    ax.set_xlabel(r"$k_x a$"); ax.set_ylabel(r"$k_y a$")
    title = ax.set_title("")

    def update(i):
        im.set_data(slices[i])
        title.set_text(f"{material}  constant-energy slice   E = {energies[i]:.2f} eV")
        return im, title

    anim = FuncAnimation(fig, update, frames=len(energies), blit=False)
    anim.save(OUT / f"{material}_slices.gif", writer=PillowWriter(fps=8))
    if FFMpegWriter.isAvailable():   # MP4 only if ffmpeg is installed
        anim.save(OUT / f"{material}_slices.mp4", writer=FFMpegWriter(fps=8, codec="libx264",
                  extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]))
    else:
        print("ffmpeg not found - saved GIF only")
    plt.close(fig)


def main(material="Graphene"):
    m = load_bands()[material]
    kx, ky, E_grid = resample_uniform(m)
    e0, e1, de = ENERGY_RANGE[material]
    energies = np.round(np.arange(e0, e1 + de / 2, de), 4)
    slices = make_slices(E_grid, energies)

    np.savez_compressed(DATA / f"{material}_slices.npz", energies=energies, kx=kx, ky=ky,
                        slices=slices, E_grid=E_grid, sigma=SIGMA)
    animate(material, kx, ky, energies, slices, overlay_bz=material in ("Graphene", "h-BN", "MoS2_1L"))
    print(f"{material}: {len(energies)} slices, grid {N}x{N}, sigma={SIGMA} eV")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Graphene")