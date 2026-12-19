"""Checks for the ML data generator and metrics (numpy only, no PyTorch needed)."""
import numpy as np
import pytest

from qpipe import load_config
from ml.data import ParabolicGenerator, make_dataset, load_ml_data, split_index, transform_input
from ml.metrics import (per_sample, radius_from_slice, qpi_of_slice, iou, centred, symmetry_err,
                        best_shift, slide)
from qpipe.qpi import ring_radius


@pytest.fixture(scope="module")
def gen():
    return ParabolicGenerator(load_config()["ml"]["data"])


@pytest.mark.parametrize("kF", [0.05, 0.15, 0.30, 0.38])
def test_target_circle_has_radius_kF(gen, kF):
    x, y, E = gen.pair(kF, m_eff=0.4, E0=-0.45, eta=0.02)
    assert y.max() == pytest.approx(1.0)
    assert 0 < x.max() <= 1.0                  # C(0) = 1 before block-averaging the centre pixel
    dk = gen.k_axis[1] - gen.k_axis[0]
    assert radius_from_slice(y, gen.k_axis) == pytest.approx(kF, abs=0.5 * dk)


def test_input_ring_at_2kF_and_same_pixel_radius(gen):
    kF = 0.2
    x, y, _ = gen.pair(kF, m_eff=0.4, E0=-0.45, eta=0.02)
    dq = gen.q_axis[1] - gen.q_axis[0]
    r = ring_radius(x, gen.q_axis, q_min=1.2 * kF, q_max=2.5 * kF)
    assert r == pytest.approx(2 * kF, abs=1.5 * dq)
    # same pixel radius in input and target (what makes a U-Net a good fit)
    dk = gen.k_axis[1] - gen.k_axis[0]
    assert r / dq == pytest.approx(kF / dk, abs=1.5)


def test_E_is_consistent(gen):
    _, _, E = gen.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.02)
    assert E == pytest.approx(-0.45 + 3.81 / 0.4 * 0.04)


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    cfg = load_config()
    cfg["ml"]["data"]["n"] = {"train": 12, "val": 4, "test": 4, "ood_small": 3, "ood_large": 3}
    cfg["_paths"] = {"data": tmp_path_factory.mktemp("d") / "data", "outputs": None}
    return load_ml_data(make_dataset(cfg, verbose=False))


def test_dataset_splits(small_dataset):
    d = small_dataset
    assert d["x"].shape == d["y"].shape and d["x"].shape[1:] == (128, 128)
    tr, ood_s, ood_l = (d["kF"][split_index(d, s)] for s in ("train", "ood_small", "ood_large"))
    lo, hi = load_config()["ml"]["data"]["kF_train"]
    assert tr.min() >= lo and tr.max() <= hi
    assert ood_s.max() <= lo and ood_l.min() >= hi
    assert len(split_index(d, "cu111")) == 46             # every pipeline energy has states


def test_perfect_prediction_metrics(small_dataset):
    d = small_dataset
    i = split_index(d, "test")
    m = per_sample(d["y"][i], d["y"][i], d["x"][i], d["kF"][i], d["k_axis"])
    assert np.allclose(m["mse"], 0) and np.allclose(m["iou"], 1)
    assert np.all(np.abs(m["radius_err"]) < 0.06)
    # a perfect prediction is exactly as good as the resolution floor
    np.testing.assert_allclose(m["radius_err"], m["radius_err_floor"])
    np.testing.assert_allclose(m["consistency"], m["consistency_floor"])
    assert np.allclose(m["lit_ratio"], 1) and np.allclose(m["tv_ratio"], 1)


def test_lit_and_tv_ratio_see_thick_and_dotted_rings(small_dataset):
    d = small_dataset
    i = split_index(d, "test")
    y = d["y"][i].astype(np.float64)
    thick = np.maximum(y, np.roll(y, 2, axis=-1))           # ring smeared sideways
    dotted = y.copy()
    dotted[..., ::4, :] = 0                                  # rows knocked out -> gaps
    mt = per_sample(thick, y, d["x"][i], d["kF"][i], d["k_axis"])
    md = per_sample(dotted, y, d["x"][i], d["kF"][i], d["k_axis"])
    assert np.all(mt["lit_ratio"] > 1)
    assert np.all(md["tv_ratio"] > 1)


def test_bad_prediction_scores_badly(small_dataset):
    d = small_dataset
    i = split_index(d, "test")
    blank = np.zeros_like(d["y"][i], dtype=np.float32)
    shifted = np.roll(d["y"][i], 6, axis=-1)             # right size, wrong place
    mb = per_sample(blank, d["y"][i], d["x"][i], d["kF"][i], d["k_axis"])
    ms = per_sample(shifted, d["y"][i], d["x"][i], d["kF"][i], d["k_axis"])
    assert np.all(mb["iou"] == 0) and np.all(ms["iou"] < 0.5)
    # a shifted circle has the SAME autocorrelation: the phase problem, visible in the metrics
    np.testing.assert_allclose(ms["consistency"], ms["consistency_floor"], rtol=0.05, atol=1e-6)


def test_qpi_of_slice_matches_generator(gen):
    """The metric's QPI of a TRUE slice should be close to the generator's input map."""
    x, y, _ = gen.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.03)
    c = qpi_of_slice(y.astype(np.float64))
    assert np.mean((transform_input(c) - transform_input(x.astype(np.float64))) ** 2) < 2e-3
    assert iou(y, y) == 1.0


def test_centred_radius_ignores_shift(gen):
    """A ring of the right size in the wrong place: the plain ruler is fooled, the centred one isn't."""
    kF = 0.2
    _, y, _ = gen.pair(kF, m_eff=0.4, E0=-0.45, eta=0.02)
    moved = np.roll(y, (7, -5), axis=(0, 1))
    dk = gen.k_axis[1] - gen.k_axis[0]
    assert abs(radius_from_slice(moved, gen.k_axis) - kF) > 2 * dk
    assert radius_from_slice(centred(moved), gen.k_axis) == pytest.approx(kF, abs=dk)


def _shapes(gen):
    """Slices of different shapes, all obeying E(k) = E(-k): ring, ellipse, two pockets
    at +K and -K (graphene-like, nothing at the centre)."""
    KX, KY = np.meshgrid(gen.k_axis, gen.k_axis, indexing="xy")
    ellipse = 0.05 ** 2 / ((np.sqrt((KX / 0.3) ** 2 + (KY / 0.15) ** 2) - 1) ** 2 + 0.05 ** 2)
    pockets = (np.exp(-((KX - 0.25) ** 2 + (KY - 0.1) ** 2) / 0.03 ** 2)
               + np.exp(-((KX + 0.25) ** 2 + (KY + 0.1) ** 2) / 0.03 ** 2))
    ring = gen.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.02)[1]
    return {"ring": ring, "ellipse": ellipse / ellipse.max(), "pockets": pockets / pockets.max()}


@pytest.mark.parametrize("name", ["ring", "ellipse", "pockets"])
def test_symmetry_small_for_true_shapes_large_when_shifted(gen, name):
    y = _shapes(gen)[name]
    moved = np.roll(y, (5, -3), axis=(0, 1))
    assert symmetry_err(y, gen.k_axis) < 0.05 * symmetry_err(moved, gen.k_axis)


def test_symmetry_exact_for_smooth_pattern(gen):
    """Smooth pattern (no pixel-scale detail): the flip through k = 0 is exact."""
    assert symmetry_err(_shapes(gen)["pockets"], gen.k_axis) < 1e-12


def test_single_off_centre_pocket_breaks_symmetry(gen):
    KX, KY = np.meshgrid(gen.k_axis, gen.k_axis, indexing="xy")
    one = np.exp(-((KX - 0.25) ** 2 + (KY - 0.1) ** 2) / 0.03 ** 2)
    assert symmetry_err(one, gen.k_axis) > 1e-3


@pytest.mark.parametrize("name", ["ring", "ellipse", "pockets"])
def test_drift_and_aligned_iou_any_shape(gen, name):
    y = _shapes(gen)[name]
    moved = slide(y, 6, -4)
    assert best_shift(moved, y) == (-6, 4)
    assert iou(slide(moved, *best_shift(moved, y)), y) == pytest.approx(1.0)


def test_graphene_dataset(tmp_path):
    """Graphene: six pockets at K/K' (nothing at k = 0), symmetric under k -> -k,
    QPI normalised like the parabolic set, splits by energy."""
    cfg = load_config()
    cfg["ml"]["dataset"] = "graphene"
    cfg["ml"]["data_graphene"]["n"] = {"train": 4, "val": 2, "test": 2, "ood_small": 2, "ood_large": 2}
    cfg["_paths"] = {"data": tmp_path / "data", "outputs": None}
    d = load_ml_data(make_dataset(cfg, verbose=False))
    assert d["split_names"] == ["train", "val", "test", "ood_small", "ood_large"]
    assert np.isnan(d["kF"]).all()                         # no circle radius for graphene
    y, x = d["y"].astype(float), d["x"].astype(float)
    n = y.shape[1]
    assert np.allclose(y.max(axis=(1, 2)), 1, atol=1e-3)
    peak = x.reshape(len(x), -1).argmax(axis=1)             # brightest QPI pixel: q = 0
    assert (peak == (n // 2) * n + n // 2).all() and x.max() <= 1
    assert y[:, n//2 - 4:n//2 + 4, n//2 - 4:n//2 + 4].max() < 0.05   # empty zone centre
    tr = split_index(d, "train")
    for i in tr:
        assert symmetry_err(y[i], d["k_axis"]) < 1e-3       # a 2 px drift gives ~3e-2
    E_lo, E_hi = cfg["ml"]["data_graphene"]["E_train"]
    assert (d["E"][tr] >= E_lo).all() and (d["E"][tr] <= E_hi).all()
