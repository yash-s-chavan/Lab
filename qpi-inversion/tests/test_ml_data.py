"""Checks for the ML data generator and metrics (numpy only, no PyTorch needed)."""
import numpy as np
import pytest

from qpipe import load_config
from ml.data import ParabolicGenerator, make_dataset, load_ml_data, split_index, transform_input
from ml.metrics import per_sample, radius_from_slice, qpi_of_slice, iou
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
