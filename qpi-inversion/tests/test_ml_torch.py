"""Checks for the PyTorch parts (model, losses, training). Skipped if torch isn't installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qpipe import load_config
from ml.model import UNet, count_parameters, flip_through_zero, to_slice
from ml.losses import autocorr_normalised, compute_loss, dice_loss
from ml.metrics import qpi_of_slice, flip_shift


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


def test_default_physics_weights_match_old_physics_mode():
    from ml.train import loss_weights
    t = load_config()["ml"]["train"]
    w = loss_weights(dict(t, mode="physics"))
    assert w == {"physics": 1.0}
    assert loss_weights(dict(t, mode="physics"), {"bce": 0.5})["bce"] == 0.5
    assert loss_weights(dict(t, mode="supervised")) == t["loss_weights"]


def test_torch_flip_matches_numpy():
    from ml.data import ParabolicGenerator
    from ml.metrics import flip_through_zero as flip_np
    g = ParabolicGenerator(load_config()["ml"]["data"])
    img = np.roll(g.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.02)[1], (5, -3), axis=(0, 1))
    t = flip_through_zero(torch.tensor(img.copy())[None, None], flip_shift(g.k_axis))[0, 0]
    np.testing.assert_allclose(t.numpy(), flip_np(img, g.k_axis), atol=1e-10)


def test_symmetrising_removes_drift():
    """avg(f, f flipped through k = 0) of a drifted ring scores as symmetric as the true,
    centred slice (the metric's floor: a half-pixel slide of a sharp ring isn't exact)."""
    from ml.data import ParabolicGenerator
    from ml.metrics import symmetry_err
    g = ParabolicGenerator(load_config()["ml"]["data"])
    y = g.pair(0.2, m_eff=0.4, E0=-0.45, eta=0.02)[1]
    f = torch.logit(torch.tensor(np.roll(y, (5, -3), axis=(0, 1)).copy()).clamp(1e-4, 1 - 1e-4))
    sym = 0.5 * (f + flip_through_zero(f, flip_shift(g.k_axis)))
    before = symmetry_err(torch.sigmoid(f).numpy(), g.k_axis)
    after = symmetry_err(torch.sigmoid(sym).numpy(), g.k_axis)
    floor = symmetry_err(y, g.k_axis)
    assert after < 1.5 * floor and after < 0.02 * before


def test_symmetric_switch_in_model():
    from ml.data import GrapheneGenerator
    from ml.metrics import symmetry_err
    g = GrapheneGenerator(load_config()["ml"]["data_graphene"])
    x = torch.rand(1, 1, 128, 128, generator=torch.Generator().manual_seed(0))
    err = {}
    for sym in (True, False):
        torch.manual_seed(0)
        m = UNet(base_channels=4, symmetric=sym, flip_delta=flip_shift(g.k_axis)).eval()
        err[sym] = symmetry_err(to_slice(m(x))[0, 0].detach().double().numpy(), g.k_axis)
    assert err[True] < 1e-2 * err[False]


def test_peak_normalised_slice_peaks_at_one():
    p = to_slice(torch.randn(3, 1, 16, 16) - 4, peak_normalise=True)
    np.testing.assert_allclose(p.amax(dim=(-2, -1)).numpy(), 1.0, atol=1e-6)
    assert to_slice(torch.full((1, 1, 4, 4), -4.0)).max() < 0.1      # off: plain sigmoid


def test_old_run_config_still_loads():
    """Runs saved before the built-in constraints have no symmetric/peak_normalise keys."""
    old = UNet(base_channels=4, depth=4)
    new = UNet(**{"base_channels": 4, "depth": 4}, flip_delta=-0.5)
    new.load_state_dict(old.state_dict())
    assert not new.symmetric and not new.peak_normalise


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


def test_mixed_run_trains_and_evaluates_per_set(tmp_path):
    """mixed = train/val of both sets; evaluation lands in <run>_on_parabolic / _on_graphene."""
    import copy, json
    from ml.data import make_dataset, load_ml_data, dataset_path
    from ml.train import train
    from ml.evaluate import evaluate
    cfg = copy.deepcopy(load_config())
    small = {"train": 8, "val": 4, "test": 4, "ood_small": 2, "ood_large": 2}
    cfg["ml"]["data"]["n"] = dict(small)
    cfg["ml"]["data_graphene"]["n"] = dict(small)
    cfg["ml"]["model"]["base_channels"] = 4
    cfg["ml"]["train"].update(batch_size=4, device="cpu")
    cfg["ml"]["dataset"] = "mixed"
    cfg["_paths"] = {"data": tmp_path / "data", "outputs": None}
    make_dataset(cfg, verbose=False)
    d = load_ml_data(dataset_path(cfg))
    assert d["split_names"] == ["train", "val"] and len(d["x"]) == 2 * (8 + 4)
    assert np.isfinite(d["kF"]).sum() == 12 and np.isfinite(d["t"]).sum() == 12   # 12 circles, 12 graphene
    train(cfg, run="t_mixed", epochs=1, mode="physics", verbose=False)
    evaluate(cfg, run="t_mixed", verbose=False)
    for name in ("parabolic", "graphene"):
        rd = tmp_path / "runs" / f"t_mixed_on_{name}"
        s = json.loads((rd / "summary.json").read_text())
        assert "test" in s["splits"]
        assert json.loads((rd / "config.json").read_text())["ml"]["dataset"] == name
