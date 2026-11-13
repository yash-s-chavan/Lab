"""Lattice geometry in k·a units: Brillouin zones, high-symmetry points, scattering vectors.

Used for BZ masking (qpi.py) and plot overlays (viz.py). Free-electron materials
(lattice = "free") have no zone, so these return None / empty.
"""
import numpy as np
from matplotlib.path import Path as MplPath

SQRT3 = np.sqrt(3.0)


def bz_polygon(lattice):
    """Closed polygon (k·a) of the first Brillouin zone, or None."""
    if lattice == "honeycomb":       # vertices are the K / K' points (Saito convention)
        v = np.array([(0, 4*np.pi/3), (2*np.pi/SQRT3, 2*np.pi/3), (2*np.pi/SQRT3, -2*np.pi/3),
                      (0, -4*np.pi/3), (-2*np.pi/SQRT3, -2*np.pi/3), (-2*np.pi/SQRT3, 2*np.pi/3)])
    elif lattice == "square":
        v = np.array([(np.pi, np.pi), (np.pi, -np.pi), (-np.pi, -np.pi), (-np.pi, np.pi)])
    else:
        return None
    return np.vstack([v, v[:1]])


def high_symmetry_points(lattice):
    """{label: (kx, ky)} in k·a."""
    if lattice == "honeycomb":
        return {"Γ": (0.0, 0.0), "K": (2*np.pi/SQRT3, 2*np.pi/3),
                "K'": (0.0, 4*np.pi/3), "M": (2*np.pi/SQRT3, 0.0)}
    if lattice == "square":
        return {"Γ": (0.0, 0.0), "X": (np.pi, 0.0), "M": (np.pi, np.pi)}
    return {"Γ": (0.0, 0.0)}


def scattering_vectors(lattice):
    """q vectors (k·a) joining distinct zone corners, e.g. K-K' in graphene. (m, 2) array."""
    poly = bz_polygon(lattice)
    if poly is None or lattice != "honeycomb":
        return np.zeros((0, 2))
    c = poly[:-1]
    d = (c[:, None, :] - c[None, :, :]).reshape(-1, 2)
    d = d[np.hypot(d[:, 0], d[:, 1]) > 1e-9]
    return np.unique(np.round(d, 9), axis=0)


def inside_bz(KX_ka, KY_ka, lattice):
    """Boolean mask: True inside the first BZ (all True for lattice = 'free')."""
    poly = bz_polygon(lattice)
    if poly is None:
        return np.ones_like(KX_ka, dtype=bool)
    pts = np.c_[KX_ka.ravel(), KY_ka.ravel()]
    return MplPath(poly).contains_points(pts, radius=1e-9).reshape(KX_ka.shape)
