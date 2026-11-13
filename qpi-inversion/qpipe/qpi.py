"""Slices -> QPI maps.

The QPI map is the autocorrelation of the slice:
    C(q) = sum_k A(k) A(k + q)
i.e. every pair of bright points adds weight at the vector q joining them, weighted by
brightness x brightness. Computed with the Wiener-Khinchin theorem,
    C = IFFT( |FFT(A)|^2 ),
zero-padded to 2n x 2n so long q-vectors don't wrap around. q-space therefore spans
twice the k window, on the same spacing dk, with q = 0 at index n.
"""
import numpy as np


def autocorrelate(A):
    """Zero-padded autocorrelation of a 2D image. Output (2n0, 2n1), q = 0 at (n0, n1)."""
    n0, n1 = A.shape
    F = np.fft.rfft2(A, s=(2 * n0, 2 * n1))
    return np.fft.fftshift(np.fft.irfft2(np.abs(F) ** 2, s=(2 * n0, 2 * n1)))


def q_axis(k):
    """q axis (same units as k) for the padded autocorrelation of a grid with axis k."""
    n, dk = len(k), k[1] - k[0]
    return (np.arange(2 * n) - n) * dk


def block_average(C, size):
    f0, f1 = C.shape[0] // size, C.shape[1] // size
    if C.shape != (size * f0, size * f1):
        raise ValueError(f"save_size {size} must divide the QPI grid {C.shape}")
    return C.reshape(size, f0, size, f1).mean(axis=(1, 3))


def downsample_axis(q, size):
    return q.reshape(size, len(q) // size).mean(axis=1)


def compute_qpi(slices, save_size=None, mask=None, dtype=np.float32):
    """QPI stack for a slice stack (n_E, n, n).

    Each map is normalised so C(q = 0) = 1 (an energy with no states stays all zero),
    then block-averaged to save_size x save_size (None = keep the full 2n x 2n).
    `mask` (n, n bool), if given, zeroes the slice outside it first (e.g. the first BZ).
    """
    n_E, n0, n1 = slices.shape
    size = save_size or 2 * n0
    out = np.zeros((n_E, size, size), dtype=dtype)
    for i, A in enumerate(slices):
        A = A.astype(np.float64)
        if mask is not None:
            A = A * mask
        C = autocorrelate(A)
        c0 = C[n0, n1]
        if c0 > 0:
            C /= c0
        out[i] = C if size == 2 * n0 else block_average(C, size)
    return out


def radial_profile(C, q, max_q=None):
    """Azimuthal average of a centred map C on axis q. Returns (q_centres, profile)."""
    QX, QY = np.meshgrid(q, q)
    Q = np.hypot(QX, QY)
    dq = q[1] - q[0]
    bins = np.arange(0, (max_q or Q.max()) + dq, dq)
    s, _ = np.histogram(Q, bins, weights=C)
    c, _ = np.histogram(Q, bins)
    return 0.5 * (bins[1:] + bins[:-1]), s / np.maximum(c, 1)


def ring_radius(C, q, q_min, q_max):
    """Radius of the brightest ring of C between q_min and q_max (radial average)."""
    centres, prof = radial_profile(C, q, max_q=q_max)
    m = centres > q_min
    return centres[m][np.argmax(prof[m])]
