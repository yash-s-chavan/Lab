"""HIO refinement (ml/refine.py): numpy only, no torch needed."""
import numpy as np

from ml.metrics import qpi_of_slice
from ml.refine import fourier_target, hio, physics_loss

N = 64
K = np.linspace(-1, 1, N, endpoint=False) + 1.0 / N      # k = 0 exactly mid-grid


def ring(r=0.4, w=0.04):
    kx, ky = np.meshgrid(K, K)
    s = np.exp(-((np.hypot(kx, ky) - r) / w) ** 2)
    return s / s.max()


def test_fourier_target_matches_true_amplitudes():
    s = ring()
    amp, known = fourier_target(qpi_of_slice(s))
    true = np.abs(np.fft.fft2(s, s=(2 * N, 2 * N)))[known]
    scale = (amp[known] * true).sum() / (amp[known] ** 2).sum()
    assert np.linalg.norm(scale * amp[known] - true) / np.linalg.norm(true) < 0.1


def test_hio_never_worse_and_fixes_a_filled_disk():
    s = ring()
    x = qpi_of_slice(s)
    kx, ky = np.meshgrid(K, K)
    blob = (np.hypot(kx, ky) < 0.4).astype(float)           # filled disk: the "blob" mistake
    out, loss = hio(blob, x, K, iters=300)
    assert loss <= physics_loss(blob, x)
    assert loss < 0.5 * physics_loss(blob, x)
