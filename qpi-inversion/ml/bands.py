"""Random band structures: the 'bands' training set (varied on purpose, so it can't be memorised).

Each sample is a made-up 2D material:
    lattice     square, rectangular or triangular (hexagonal), randomly rotated
    band        E(k) = sum over neighbour shells j of t_j * sum_R cos(k . R)
                (random tight binding, up to 3rd neighbours). cos(k.R) is even in k, so every
                band obeys E(k) = E(-k) automatically, like any non-magnetic material.
    energy      a random point in the band (random quantile of E over the window), so
                contours can be small pockets, big rings, merged shapes, hole pockets ...
    zoom        random window +-k_half (k in units of 1/a): the same kind of contour shows
                up at many pixel sizes; wide windows also show the next zones' copies
    line width  random, set so the contour is ~1-3 ML pixels thick whatever the band slope
    two bands   sometimes a second random band on the same lattice (nested contours)

Deliberately NOT used, so they stay unseen for `python -m ml apply`: the material models in
qpipe/materials.py. Note GaAs and Cu_Metal are nearest-neighbour square cosine bands, a
special case of this family (t2 = t3 = 0); Silicon (valley model) and MoS2 (honeycomb) are not.

Slices are made exactly like the other sets: Lorentzian line -> zero-padded autocorrelation
on the fine grid -> block-average to n_out.
"""
import numpy as np

from qpipe.slicing import lorentzian
from qpipe.qpi import autocorrelate, block_average, downsample_axis, q_axis

LATTICES = ("square", "rectangular", "triangular")


def primitive_vectors(lattice, rng):
    if lattice == "square":
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    if lattice == "rectangular":
        ratio = rng.choice([rng.uniform(0.6, 0.85), rng.uniform(1.2, 1.6)])
        return np.array([1.0, 0.0]), np.array([0.0, ratio])
    return np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])          # triangular


def neighbour_shells(a1, a2, n_shells=3):
    """Lattice vectors R grouped by length: [shell1 vectors, shell2 vectors, ...]."""
    R = np.array([m * a1 + n * a2 for m in range(-4, 5) for n in range(-4, 5) if m or n])
    lengths = np.round(np.hypot(R[:, 0], R[:, 1]), 6)
    return [R[lengths == L] for L in np.unique(lengths)[:n_shells]]


def random_band(KX, KY, shells, rng):
    """One random tight-binding band on the (rotated) grid."""
    t = [rng.choice([-1.0, 1.0]), rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3)]
    E = np.zeros_like(KX)
    for tj, Rs in zip(t, shells):
        for R in Rs:
            E += tj * np.cos(KX * R[0] + KY * R[1])
    return E


def contour_slope(E, E0, dk):
    """Typical band slope |dE/dk| on the E0 contour (median over the 1% closest pixels)."""
    gy, gx = np.gradient(E, dk)
    slope = np.hypot(gx, gy)
    near = np.abs(E - E0) <= np.quantile(np.abs(E - E0), 0.01)
    return float(np.median(slope[near]))


def line_width(E, E0, dk, rng):
    """Lorentzian width giving a contour ~1-3 ML pixels thick: width (energy) = pixels x
    pixel size (k) x band slope on the contour."""
    return rng.uniform(1.0, 3.0) * dk * contour_slope(E, E0, dk)


class BandsGenerator:
    splits = ("train", "val", "test")

    def __init__(self, d):
        self.n_calc, self.n_out = int(d["n_calc"]), int(d["n_out"])
        if self.n_calc % self.n_out:
            raise ValueError("n_calc must be a multiple of n_out")
        self.d = d
        # every sample has its own window; the stored axes are for a unit window (k_half = 1),
        # i.e. k as a fraction of the window. Pixel layout (k = 0 position) matches the other sets.
        k = (np.arange(self.n_calc) - self.n_calc // 2) * (2.0 / self.n_calc)
        self.k_axis = downsample_axis(k, self.n_out)
        self.q_axis = downsample_axis(q_axis(k), self.n_out)

    def sample(self, rng):
        """One (x = QPI, y = slice, params) at ML size, or None if the contour is unusable."""
        d, n = self.d, self.n_calc
        k_half = rng.uniform(*d["k_half"])
        dk = 2.0 * k_half / n
        k = (np.arange(n) - n // 2) * dk
        KX, KY = np.meshgrid(k, k)
        th = rng.uniform(0, np.pi)                                      # rotate the lattice
        KXr, KYr = np.cos(th) * KX + np.sin(th) * KY, -np.sin(th) * KX + np.cos(th) * KY
        lattice = LATTICES[rng.integers(len(LATTICES))]
        shells = neighbour_shells(*primitive_vectors(lattice, rng))

        bands = [random_band(KXr, KYr, shells, rng)]
        if rng.random() < d["p_two_bands"]:
            bands.append(random_band(KXr, KYr, shells, rng) + rng.uniform(-1.5, 1.5))
        E0 = np.quantile(bands[0], rng.uniform(*d["quantile"]))
        A = np.zeros((n, n))
        etas = []
        for E in bands:
            eta = line_width(E, E0, dk, rng)
            etas.append(eta)
            A += lorentzian(E - E0, eta)

        y = block_average(A, self.n_out)
        y /= y.max()
        lit = float((y > 0.5).mean())
        if not d["lit_fraction"][0] <= lit <= d["lit_fraction"][1]:
            return None                                                 # no contour / too filled
        C = autocorrelate(A)
        C /= C[n, n]
        x = block_average(C, self.n_out)
        return x, y, {"E": E0, "eta": etas[0], "k_half": k_half,
                      "lattice": LATTICES.index(lattice), "n_bands": len(bands)}

    def split(self, name, d, rng):
        count = int(d["n"][name])
        x = np.empty((count, self.n_out, self.n_out), np.float16)
        y = np.empty_like(x)
        prm = {p: np.empty(count) for p in ("E", "eta", "k_half", "lattice", "n_bands")}
        i = 0
        while i < count:
            s = self.sample(rng)
            if s is None:
                continue
            x[i], y[i] = s[0], s[1]
            for p, v in s[2].items():
                prm[p][i] = v
            i += 1
        nan = np.full(count, np.nan)
        prm.update(kF=nan, m_eff=nan, E0=nan, t=nan)
        return x, y, prm
