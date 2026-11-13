"""Checks for the PyTorch parts (model, losses, training). Skipped if torch isn't installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qpipe import load_config
from ml.model import UNet, count_parameters
from ml.losses import autocorr_normalised, compute_loss, dice_loss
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
