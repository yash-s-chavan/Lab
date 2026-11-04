"""Simplest QPI system: a single parabolic (free-electron) band -> circular slices.

Model (from postdoc):  E(k) = E0 + (hbar^2 / 2m*) k^2,  m* = 0.4 m_e,  E0 = -0.45 eV
These are the Cu(111) Shockley surface-state parameters (the "quantum corral" system).
Slice = Lorentzian spectral function A(k,E) = (eta/pi) / ((E - E_k)^2 + eta^2)
QPI   = autocorrelation of the slice, C = IFFT(|FFT(A)|^2)   (Wiener-Khinchin)
Units are real: k in 1/Angstrom, E in eV.

Usage:  python parabolic_qpi.py
Outputs:
  data/Parabolic_slices.npz   energies, kx, ky, slices (n_E, N, N), peak-normalised to 1
  data/Parabolic_qpi.npz      energies, qx, qy, qpi (n_E, SAVE_SIZE, SAVE_SIZE), C(0) = 1
  outputs/Parabolic_qpi.gif (+ .mp4 if ffmpeg is installed)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)

# ---------------- model (postdoc's values) ----------------
HB2M = 3.81                  # hbar^2 / 2 m_e  (eV * A^2)
M_EFF, E0, ETA = 0.4, -0.45, 0.02

# ---------------- grid ----------------
# Postdoc used L = 2.0. At N = 512 that gives 0.0078 1/A pixels, but the Lorentzian line is
# only ~ETA/|dE/dk| ~ 0.005 1/A wide, i.e. thinner than a pixel -> beaded ring.
# L = 1.0 halves the pixel size; the biggest circle (0.32) and QPI ring (0.63) still fit easily.
N, L = 512, 1.0
k = np.linspace(-L, L, N, endpoint=False)
KX, KY = np.meshgrid(k, k)
EK = E0 + HB2M / M_EFF * (KX**2 + KY**2)

# ---------------- sweep / output settings ----------------
ENERGIES = np.round(np.arange(-0.40, 0.5001, 0.02), 4)   # from just above band bottom to +0.5 eV
SAVE_SIZE = 256        # stored QPI maps block-averaged to this size (must divide 2N)
K_VIEW = 0.45          # animation zoom: slices shown in +-K_VIEW, QPI in +-2*K_VIEW


def k_fermi(E):
    """Circle radius at energy E (0 below the band bottom)."""
    return np.sqrt(np.maximum(E - E0, 0.0) * M_EFF / HB2M)


def spectral(E, eta=ETA):
    """Lorentzian spectral function: bright where the band crosses E."""
    return (eta / np.pi) / ((E - EK) ** 2 + eta ** 2)


def autocorr_postdoc(A):
    """Postdoc's original line: no zero-padding (long q-vectors wrap around)."""
    return np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(A)) ** 2)))


def autocorr_padded(A):
    """Zero-padded to 2N x 2N so nothing wraps. q = 0 at index (N, N)."""
    n0, n1 = A.shape
    F = np.fft.rfft2(A, s=(2 * n0, 2 * n1))
    return np.fft.fftshift(np.fft.irfft2(np.abs(F) ** 2, s=(2 * n0, 2 * n1)))


dk = k[1] - k[0]
q = (np.arange(2 * N) - N) * dk          # q axis of the padded map


def ring_radius(C, kF):
    """Radius of the brightest ring beyond the q = 0 peak (radial average)."""
    QX, QY = np.meshgrid(q, q)
    Q = np.hypot(QX, QY)
    bins = np.arange(0, 3 * kF + dk, dk)
    s, _ = np.histogram(Q, bins, weights=C)
    c, _ = np.histogram(Q, bins)
    prof = s / np.maximum(c, 1)
    centers = 0.5 * (bins[1:] + bins[:-1])
    m = centers > 1.2 * kF
    return centers[m][np.argmax(prof[m])]


def check_at_fermi_level():
    """E = 0 checks: ring at 2kF, real-space period, padded vs postdoc's version."""
    E = 0.0
    kF = k_fermi(E)
    A = spectral(E)
    Cp = autocorr_padded(A)
    q_ring = ring_radius(Cp, kF)
    print(f"[E = 0] kF = {kF:.4f} 1/A   expected 2kF = {2*kF:.4f}   measured ring = {q_ring:.4f}")
    print(f"        standing-wave period pi/kF = {np.pi/kF:.1f} A  (Cu(111) experiment: ~15 A)")
    width = ETA / (2 * HB2M / M_EFF * kF)
    print(f"        line width ~{width:.4f} 1/A vs pixel {dk:.4f} 1/A "
          f"({'OK' if width >= 0.6 * dk else 'under-resolved: lower L or raise N'})")
    # postdoc's unpadded version vs ours, compared on the central N x N block
    Co = autocorr_postdoc(A)
    Cp_centre = Cp[N // 2: N // 2 + N, N // 2: N // 2 + N]
    rel = np.abs(Co - Cp_centre).max() / Cp.max()
    print(f"        postdoc (no padding) vs padded, max diff = {rel:.2e} of peak "
          f"(small here: the ring is far from the window edge)")


def main():
    check_at_fermi_level()

    slices = np.zeros((len(ENERGIES), N, N), dtype=np.float32)
    qpi = np.zeros((len(ENERGIES), SAVE_SIZE, SAVE_SIZE), dtype=np.float32)
    f = 2 * N // SAVE_SIZE
    for i, E in enumerate(ENERGIES):
        A = spectral(E)
        slices[i] = A * np.pi * ETA                     # peak value -> 1 (same scale as Gaussian slices)
        C = autocorr_padded(A)
        C /= C.max()                                    # q = 0 value -> 1
        qpi[i] = C.reshape(SAVE_SIZE, f, SAVE_SIZE, f).mean(axis=(1, 3))
    qs = q.reshape(SAVE_SIZE, f).mean(axis=1)

    np.savez_compressed(DATA / "Parabolic_slices.npz", energies=ENERGIES, kx=k, ky=k,
                        slices=slices, m_eff=M_EFF, E0=E0, eta=ETA)
    np.savez_compressed(DATA / "Parabolic_qpi.npz", energies=ENERGIES, qx=qs, qy=qs, qpi=qpi)
    print(f"Saved {len(ENERGIES)} slices ({N}x{N}) and QPI maps ({SAVE_SIZE}x{SAVE_SIZE})")
    animate(slices, qs, qpi)


def animate(slices, qs, qpi):
    t = np.linspace(0, 2 * np.pi, 200)
    QX, QY = np.meshgrid(qs, qs)
    view = (np.abs(QX) <= 2 * K_VIEW) & (np.abs(QY) <= 2 * K_VIEW)

    def vmax(img):
        vals = img[view & (np.hypot(QX, QY) > 0.05)]
        v = np.percentile(vals, 99.5)
        return v if v > 0 else 1.0

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    im0 = a0.imshow(slices[0], origin="lower", extent=[k[0], k[-1], k[0], k[-1]],
                    cmap="magma", vmin=0, vmax=1)
    im1 = a1.imshow(qpi[0], origin="lower", extent=[qs[0], qs[-1], qs[0], qs[-1]],
                    cmap="magma", vmin=0, vmax=vmax(qpi[0]))
    (c0,) = a0.plot([], [], "c--", lw=1, label=r"$k_F$ (analytic)")
    (c1,) = a1.plot([], [], "c--", lw=1, label=r"$2k_F$ (analytic)")
    a0.set_xlim(-K_VIEW, K_VIEW); a0.set_ylim(-K_VIEW, K_VIEW)
    a1.set_xlim(-2 * K_VIEW, 2 * K_VIEW); a1.set_ylim(-2 * K_VIEW, 2 * K_VIEW)
    a0.set_xlabel(r"$k_x$ (1/Å)"); a0.set_ylabel(r"$k_y$ (1/Å)"); a0.set_title("slice  A(k, E)")
    a1.set_xlabel(r"$q_x$ (1/Å)"); a1.set_ylabel(r"$q_y$ (1/Å)"); a1.set_title("QPI  C(q, E)")
    a0.legend(loc="upper right", fontsize=8); a1.legend(loc="upper right", fontsize=8)
    sup = fig.suptitle("")

    def update(i):
        E = ENERGIES[i]; kF = k_fermi(E)
        im0.set_data(slices[i])
        im1.set_data(qpi[i]); im1.set_clim(0, vmax(qpi[i]))
        c0.set_data(kF * np.cos(t), kF * np.sin(t))
        c1.set_data(2 * kF * np.cos(t), 2 * kF * np.sin(t))
        sup.set_text(f"Parabolic band (Cu(111)-like)   E = {E:+.2f} eV   "
                     f"$k_F$ = {kF:.3f} 1/Å")
        return im0, im1, c0, c1, sup

    anim = FuncAnimation(fig, update, frames=len(ENERGIES), blit=False)
    anim.save(OUT / "Parabolic_qpi.gif", writer=PillowWriter(fps=6))
    if FFMpegWriter.isAvailable():
        anim.save(OUT / "Parabolic_qpi.mp4", writer=FFMpegWriter(fps=6, codec="libx264",
                  extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"]))
    else:
        print("ffmpeg not found - saved GIF only")
    plt.close(fig)


if __name__ == "__main__":
    main()