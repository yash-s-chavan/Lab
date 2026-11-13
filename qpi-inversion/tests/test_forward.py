"""Checks for the forward pipeline: slicing, QPI, dataset files, end-to-end runs.

Run from the project folder:   python -m pytest -v
"""
import numpy as np
import pytest

from qpipe import get_material, make_grid, load_config, save_dataset, load_dataset
from qpipe.slicing import make_slices, gaussian, lorentzian, select_band, contour_thickness_px
from qpipe.qpi import autocorrelate, q_axis, compute_qpi, ring_radius, block_average
from qpipe.lattice import scattering_vectors, inside_bz, bz_polygon
from qpipe.materials import k_fermi_parabolic
from qpipe.pipeline import build_dataset


# ---------- slicing ----------
def test_lineshapes_peak_normalised():
    assert gaussian(0.0, 0.05) == 1.0 and lorentzian(0.0, 0.02) == 1.0
    assert gaussian(0.05, 0.05) == pytest.approx(np.exp(-0.5))     # 0.61 at one sigma
    assert lorentzian(0.02, 0.02) == pytest.approx(0.5)            # half max at eta


def test_make_slices_shape_and_errors():
    E = np.linspace(-1, 1, 16).reshape(4, 4)
    s = make_slices(E, [0.0, 0.5], "lorentzian", 0.1)
    assert s.shape == (2, 4, 4) and s.dtype == np.float32
    with pytest.raises(ValueError):
        make_slices(E, [0.0], "triangle", 0.1)
    with pytest.raises(ValueError):
        select_band(get_material("Cu_Metal"), E, None, "val")      # Cu has no valence band


def test_contour_thickness():
    m = get_material("Parabolic_Cu111")
    g = make_grid(m, 512, 1.0)
    Ec, _ = m.evaluate(g.KX, g.KY)
    assert np.isnan(contour_thickness_px(Ec, -1.0, g.dk, 0.02))     # below band bottom
    assert contour_thickness_px(Ec, 0.0, g.dk, 0.02) > 1.0          # resolved at E = 0


# ---------- QPI core ----------
def brute_force_autocorrelation(A):
    """Literal pair counting: every pair of points adds A1*A2 at their offset."""
    n = A.shape[0]
    C = np.zeros((2 * n, 2 * n))
    for i1 in range(n):
        for j1 in range(n):
            for i2 in range(n):
                for j2 in range(n):
                    C[i2 - i1 + n, j2 - j1 + n] += A[i1, j1] * A[i2, j2]
    return C


@pytest.mark.parametrize("seed", [0, 1])
def test_fft_equals_pair_counting(seed):
    A = np.random.default_rng(seed).random((10, 10))
    np.testing.assert_allclose(autocorrelate(A), brute_force_autocorrelation(A), atol=1e-9)


def test_qpi_inversion_symmetry():
    A = np.random.default_rng(2).random((32, 32))
    C = autocorrelate(A)
    n = 32                                   # C(q) = C(-q): flip about the q = 0 pixel
    np.testing.assert_allclose(C[1:, 1:], C[1:, 1:][::-1, ::-1], atol=1e-9)
    assert C[n, n] == pytest.approx((A ** 2).sum())


def test_circle_gives_ring_at_2k():
    k = (np.arange(256) - 128) * (9.0 / 256)
    KX, KY = np.meshgrid(k, k)
    k0 = 1.0
    A = gaussian(np.hypot(KX, KY) - k0, 0.05)
    C = autocorrelate(A)
    r = ring_radius(C, q_axis(k), q_min=1.2 * k0, q_max=3 * k0)
    assert r == pytest.approx(2 * k0, abs=2 * (k[1] - k[0]))


def test_compute_qpi_normalised_and_downsampled():
    s = np.random.default_rng(3).random((2, 64, 64)).astype(np.float32)
    s[1] = 0                                              # an energy with no states
    out = compute_qpi(s, save_size=32)
    assert out.shape == (2, 32, 32)
    full = compute_qpi(s[:1], save_size=None)
    assert full[0, 64, 64] == pytest.approx(1.0)          # C(0) = 1
    assert not out[1].any()                               # empty slice stays zero
    with pytest.raises(ValueError):
        block_average(np.zeros((100, 100)), 30)


# ---------- lattice geometry ----------
def test_bz_mask():
    k = np.linspace(-6, 6, 121)
    KX, KY = np.meshgrid(k, k)
    m = inside_bz(KX, KY, "honeycomb")
    assert m[60, 60] and not m[0, 0]                      # Gamma inside, corner outside
    assert inside_bz(KX, KY, "free").all() and bz_polygon("free") is None
    assert len(scattering_vectors("honeycomb")) == 18


# ---------- physics: real materials ----------
def test_graphene_spots_at_K_vectors():
    """Low-energy graphene: QPI weight sits exactly on the K-K' vectors, nothing in between."""
    m = get_material("Graphene")
    g = make_grid(m, 512, 9.0)
    Ec, _ = m.evaluate(g.KX, g.KY)
    C = compute_qpi(make_slices(Ec, [0.3]), save_size=None)[0]
    q = q_axis(g.k)
    idx = lambda v: int(np.argmin(np.abs(q - v)))
    for qx, qy in scattering_vectors("honeycomb"):
        assert C[idx(qy), idx(qx)] > 0.1
    for qx, qy in [(1.0, 0.5), (2.0, 2.0), (1.0, -1.9)]:  # not a K-K' vector
        assert C[idx(qy), idx(qx)] < 1e-3


@pytest.mark.parametrize("E", [-0.2, 0.0, 0.3])
def test_parabolic_ring_tracks_2kF(E):
    m = get_material("Parabolic_Cu111")
    g = make_grid(m, 512, 1.0)
    Ec, _ = m.evaluate(g.KX, g.KY)
    C = compute_qpi(make_slices(Ec, [E], "lorentzian", 0.02), save_size=None)[0]
    kF = k_fermi_parabolic(E)
    r = ring_radius(C, q_axis(g.k), q_min=1.2 * kF, q_max=3 * kF)
    assert r == pytest.approx(2 * kF, abs=3 * g.dk)


# ---------- dataset files and end-to-end ----------
@pytest.fixture
def small_cfg(tmp_path):
    """The real config, shrunk so the end-to-end runs take a second."""
    cfg = load_config()
    cfg["defaults"]["grid"]["n"] = 128
    cfg["defaults"]["qpi"]["save_size"] = 64
    cfg["materials"]["Parabolic_Cu111"]["grid"]["n"] = 128
    cfg["materials"]["Graphene"] = {"energies": {"start": 0.5, "stop": 1.0, "step": 0.25}}
    cfg["_paths"] = {"data": tmp_path / "data", "outputs": tmp_path / "outputs"}
    return cfg


@pytest.mark.parametrize("name", ["Graphene", "Parabolic_Cu111"])
def test_build_dataset(small_cfg, name):
    ds = build_dataset(small_cfg, name, verbose=False)
    n_E = len(ds.energies)
    assert ds.slices.shape == (n_E, 128, 128) and ds.qpi.shape == (n_E, 64, 64)
    np.testing.assert_allclose(ds.k_invA * ds.a_A, ds.k_ka)          # both units stored
    np.testing.assert_allclose(ds.q_invA * ds.a_A, ds.q_ka)
    assert ds.q().max() == pytest.approx(2 * ds.k().max(), rel=0.05)  # q window = 2x k window
    assert ds.slices.max() <= 1.0 + 1e-6


def test_save_load_roundtrip(small_cfg, tmp_path):
    ds = build_dataset(small_cfg, "Graphene", verbose=False)
    path = save_dataset(ds, tmp_path / "g.npz")
    back = load_dataset(path)
    for name in ("energies", "k_ka", "k_invA", "q_ka", "q_invA", "E_band", "slices", "qpi"):
        np.testing.assert_array_equal(getattr(back, name), getattr(ds, name))
    assert back.material == "Graphene" and back.lineshape == "gaussian"
    assert back.params == {"t": 2.7} and back.meta["format_version"] == 1


def test_run_writes_files(small_cfg):
    from qpipe.pipeline import run
    paths = run(small_cfg, ["Parabolic_Cu111"], plots=True, verbose=False)
    assert paths[0].exists()
    assert (small_cfg["_paths"]["outputs"] / "Parabolic_Cu111.gif").exists()
