"""Band -> constant-energy slices.

A slice is a spectral-weight image: bright where the band crosses energy E, fading away
from the contour. All line shapes are peak-normalised (value 1 exactly on the contour),
so slices from different line shapes and materials share one scale.

    gaussian    exp(-(E_k - E)^2 / (2 width^2))       width = sigma (eV)
    lorentzian  width^2 / ((E_k - E)^2 + width^2)      width = eta (eV), = pi*eta*A_Lorentz
"""
import numpy as np


def gaussian(dE, width):
    return np.exp(-dE ** 2 / (2.0 * width ** 2))


def lorentzian(dE, width):
    return width ** 2 / (dE ** 2 + width ** 2)


LINESHAPES = {"gaussian": gaussian, "lorentzian": lorentzian}


def select_band(material, E_cond, E_val, band):
    if band == "cond":
        return E_cond
    if band == "val":
        if E_val is None:
            raise ValueError(f"{material.name} has no valence band in this model")
        return E_val
    if band == "both":
        raise ValueError(f"{material.name} sweeps both bands at once; the pipeline slices one "
                         "band (set energies.band to cond or val), `python -m ml apply` does both")
    raise ValueError(f"band must be 'cond' or 'val', got {band!r}")


def make_slices(E_band, energies, shape="gaussian", width=0.05, dtype=np.float32):
    """Stack of slices, shape (len(energies), *E_band.shape)."""
    try:
        f = LINESHAPES[shape]
    except KeyError:
        raise ValueError(f"unknown line shape {shape!r}; options: {list(LINESHAPES)}") from None
    if width <= 0:
        raise ValueError("width must be > 0")
    out = np.empty((len(energies), *E_band.shape), dtype=dtype)
    for i, E in enumerate(energies):
        out[i] = f(E_band - E, width)
    return out


def contour_thickness_px(E_band, E, dk, width):
    """Typical full thickness of the contour line in pixels at energy E:
    2 * width / |grad E| / dk, median over pixels within `width` of the contour.
    Below ~1 the line is thinner than a pixel and will look beaded.
    NaN if E has no states on the grid."""
    near = np.abs(E_band - E) < width
    if not near.any():
        return np.nan
    gy, gx = np.gradient(E_band, dk)
    g = np.hypot(gx, gy)[near]
    return float(np.median(2.0 * width / np.maximum(g, 1e-12) / dk))
