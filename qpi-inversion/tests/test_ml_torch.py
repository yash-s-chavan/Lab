"""Checks for the PyTorch parts (model, losses, training). Skipped if torch isn't installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qpipe import load_config
from ml.model import UNet, count_parameters
from ml.losses import (autocorr_normalised, compute_loss, dice_loss, sparsity_penalty,
                       peak_penalty, tv_penalty, support_penalty,
                       symmetry_penalty)
from ml.metrics import qpi_of_slice


def test_unet_shapes():
    m = UNet(base_channels=8, depth=4)
    out = m(torch.zeros(2, 1, 128, 128))
    assert out.shape == (2, 1, 128, 128)
    assert count_parameters(m) > 0
    with pytest.raises(ValueError):
        m(torch.zeros(1, 1, 100, 100))                 # not divisible by 16


def test_torch_autocorr_matches_numpy():
    img = np.random.default_rng(0).random((32, 32))
    t = autocorr_normalised(torch.tensor(img)[None, None])[0, 0].numpy()
    np.testing.assert_allclose(t, qpi_of_slice(img), atol=1e-8)


def test_losses_finite_with_gradients():
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    y = torch.rand(2, 1, 32, 32)
    x_raw = autocorr_normalised(y).detach()
    for w in ({"bce": 1, "dice": 1, "physics": 0}, {"bce": 0, "dice": 0, "physics": 1}):
        loss, parts = compute_loss(logits, y, x_raw, w)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
        logits.grad = None
    # soft Dice is exactly 0 for a perfect match only on a binary (0/1) image
    mask = (y > 0.5).float()
    assert dice_loss(mask, mask).item() == pytest.approx(0, abs=1e-6)


def test_physics_loss_zero_for_true_slice():
    y = torch.rand(1, 1, 32, 32)
    x_raw = autocorr_normalised(y)
    logits = torch.logit(y.clamp(1e-4, 1 - 1e-4))
    _, parts = compute_loss(logits, y, x_raw, {"physics": 1})
    assert parts["physics"].item() < 1e-6


def test_penalties_zero_on_ideal_input_positive_otherwise():
    zeros, ones = torch.zeros(2, 1, 16, 16), torch.ones(2, 1, 16, 16)
    noisy = torch.rand(2, 1, 16, 16, generator=torch.Generator().manual_seed(0))
    assert sparsity_penalty(zeros).item() == 0 and sparsity_penalty(noisy).item() > 0
    peaked = zeros.clone(); peaked[..., 8, 8] = 1
    assert peak_penalty(peaked).item() == 0 and peak_penalty(0.5 * peaked).item() > 0
    assert tv_penalty(0.3 * ones).item() == 0 and tv_penalty(noisy).item() > 0
    x_raw = zeros.clone(); x_raw[..., 4:12, 4:12] = 1       # QPI lit only in the middle
    inside = zeros.clone(); inside[..., 6:10, 6:10] = 1
    assert support_penalty(inside, x_raw).item() == 0
    assert support_penalty(ones, x_raw).item() > 0


def test_all_penalties_have_gradients():
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    y = torch.rand(2, 1, 32, 32)
    w = {"physics": 1, "sparsity": 1e-3, "peak": 1e-3, "tv": 1e-3, "support": 1e-3, "symmetry": 1e-3}
    k_axis = np.linspace(-0.5, 0.5, 32, endpoint=False) + 1 / 128
    loss, parts = compute_loss(logits, y, autocorr_normalised(y).detach(), w, k_axis=k_axis)
    loss.backward()
    assert set(parts) == set(w) and torch.isfinite(logits.grad).all()


def test_default_physics_weights_match_old_physics_mode():
    from ml.train import loss_weights
    t = load_config()["ml"]["train"]
    w = loss_weights(dict(t, mode="physics"))
    assert {k: v for k, v in w.items() if v} == {"physics": 1.0}
    assert loss_weights(dict(t, mode="physics"), {"tv": 0.01})["tv"] == 0.01
    assert loss_weights(dict(t, mode="supervised")) == t["loss_weights"]


def test_torch_symmetry_matches_numpy():
    from ml.data import ParabolicGenerator
    from ml.metrics import symmetry_err
    g = ParabolicGenerator(load_config()["ml"]["data"])
    y = g.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.02)[1]
    for img in (y, np.roll(y, (5, -3), axis=(0, 1))):
        t = symmetry_penalty(torch.tensor(img.copy(), dtype=torch.float64)[None, None], g.k_axis)
        assert t.item() == pytest.approx(symmetry_err(img, g.k_axis), rel=1e-4)


@pytest.fixture(scope="module")
def tiny_cfg(tmp_path_factory):
    from ml.data import make_dataset
    cfg = load_config()
    cfg["ml"]["data"]["n"] = {"train": 16, "val": 4, "test": 4, "ood_small": 2, "ood_large": 2}
    cfg["ml"]["model"]["base_channels"] = 4
    cfg["ml"]["train"].update(batch_size=4, device="cpu")
    cfg["_paths"] = {"data": tmp_path_factory.mktemp("p") / "data", "outputs": None}
    make_dataset(cfg, verbose=False)
    return cfg


@pytest.mark.parametrize("mode", ["supervised", "physics"])
def test_train_and_evaluate_end_to_end(tiny_cfg, mode):
    import json
    from ml.train import train
    from ml.evaluate import evaluate
    rd = train(tiny_cfg, run=f"t_{mode}", epochs=1, mode=mode, verbose=False)
    assert (rd / "model.pt").exists() and (rd / "history.json").exists()
    evaluate(tiny_cfg, run=f"t_{mode}", verbose=False)
    r = np.load(rd / "results.npz")
    assert r["pred"].shape == r["y"].shape and np.isfinite(r["m_mse"]).all()
    s = json.loads((rd / "summary.json").read_text())
    assert set(s["splits"]) == {"train", "val", "test", "ood_small", "ood_large", "cu111"}


def test_train_physics_with_penalties(tiny_cfg):
    import json
    from ml.train import train
    w = {"sparsity": 1e-3, "peak": 1e-3, "tv": 1e-3, "support": 1e-3, "symmetry": 1e-3}
    rd = train(tiny_cfg, run="t_pen", epochs=1, mode="physics", weights=w, verbose=False)
    h = json.loads((rd / "history.json").read_text())[-1]
    assert all(np.isfinite(h[f"val_{k}"]) for k in w)


def test_probe_gives_finite_pulls(tmp_path):
    """Smoke model -> probe returns finite gradient sizes and weight suggestions."""
    from ml.data import make_dataset
    from ml.train import train
    from ml.probe import probe
    cfg = load_config()
    cfg["_paths"] = {"data": tmp_path / "data", "outputs": None}
    cfg["ml"]["data"]["n"] = {"train": 16, "val": 8, "test": 4, "ood_small": 2, "ood_large": 2}
    make_dataset(cfg, verbose=False)
    train(cfg, run="probe_smoke", epochs=1, mode="physics", limit=16, verbose=False)
    out = probe(cfg, run="probe_smoke", term="tv", verbose=False)
    assert all(np.isfinite(v) and v > 0 for v in out["grad"].values())
    assert all(np.isfinite(v) and v > 0 for v in out["suggest"].values())
