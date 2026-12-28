"""Random band-structure training set (ml/bands.py)."""
import numpy as np

from ml.bands import BandsGenerator, neighbour_shells, primitive_vectors
from ml.metrics import qpi_of_slice, symmetry_err

D = {"n_out": 64, "n_calc": 128, "k_half": [2.0, 6.5], "quantile": [0.03, 0.97],
     "p_two_bands": 0.3, "lit_fraction": [0.0015, 0.2], "n": {"test": 5}}


def test_shells_square():
    s1, s2, s3 = neighbour_shells(*primitive_vectors("square", np.random.default_rng(0)))
    assert len(s1) == 4 and len(s2) == 4 and len(s3) == 4          # (1,0) / (1,1) / (2,0) families


def test_samples_are_valid_pairs():
    gen = BandsGenerator(D)
    x, y, prm = gen.split("test", D, np.random.default_rng(0))
    assert x.shape == y.shape == (5, 64, 64)
    for xi, yi in zip(x.astype(float), y.astype(float)):
        assert np.isclose(yi.max(), 1.0, atol=1e-3)
        assert np.isclose(xi[32, 32], xi.max(), rtol=1e-2)           # brightest at q = 0
        assert np.abs(qpi_of_slice(yi) - xi).mean() < 5e-3          # x is y's QPI (up to the
                                                                     # fine -> coarse pixel floor)
        # E(k) = E(-k). Mean, not max: the sub-pixel flip rings a little where a contour
        # runs off the window edge, so single pixels can be off even for a symmetric slice
        assert symmetry_err(yi, gen.k_axis) < 2e-3
    assert np.all((prm["k_half"] >= 2.0) & (prm["k_half"] <= 6.5))
