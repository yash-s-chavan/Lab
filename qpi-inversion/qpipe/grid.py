"""Uniform k-space grids, with k available in both k·a and 1/Å.

The grid is FFT-friendly:  k = (i - n/2) * dk,  i = 0..n-1,  dk = 2*k_half/n
so k = 0 sits exactly on a pixel (index n/2) and every q-lag is an exact multiple of dk.
Bands are analytic, so they are evaluated directly on this grid (no interpolation).
"""
from dataclasses import dataclass, field
import numpy as np

UNIT_LABELS = {"ka": "k·a", "invA": "1/Å"}


def to_ka(k, native_unit, a_A):
    return np.asarray(k) if native_unit == "ka" else np.asarray(k) * a_A


def to_invA(k, native_unit, a_A):
    return np.asarray(k) if native_unit == "invA" else np.asarray(k) / a_A


@dataclass
class KGrid:
    n: int
    k_half: float          # half-width in native units
    native_unit: str       # "ka" or "invA"
    a_A: float
    k: np.ndarray = field(init=False, repr=False)   # 1D axis, native units

    def __post_init__(self):
        self.k = (np.arange(self.n) - self.n // 2) * self.dk

    @property
    def dk(self):
        return 2.0 * self.k_half / self.n

    @property
    def k_ka(self):
        return to_ka(self.k, self.native_unit, self.a_A)

    @property
    def k_invA(self):
        return to_invA(self.k, self.native_unit, self.a_A)

    @property
    def KX(self):
        return np.meshgrid(self.k, self.k)[0]

    @property
    def KY(self):
        return np.meshgrid(self.k, self.k)[1]

    @property
    def extent(self):
        """imshow extent (native units), pixel-edge aligned."""
        lo, hi = self.k[0] - self.dk / 2, self.k[-1] + self.dk / 2
        return [lo, hi, lo, hi]

    def axes(self):
        """Both unit versions of the 1D axis, for saving."""
        return {"k_ka": self.k_ka, "k_invA": self.k_invA}


def make_grid(material, n, k_half):
    """Uniform n x n grid over [-k_half, k_half) in the material's native unit."""
    if n % 2:
        raise ValueError("n must be even")
    if n % 128:
        print(f"warning: n = {n} is not a multiple of 128; QPI downsampling may fail")
    return KGrid(n=int(n), k_half=float(k_half), native_unit=material.native_unit,
                 a_A=material.a_A)
