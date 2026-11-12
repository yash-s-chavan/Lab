"""Checks for qpipe.materials, qpipe.grid and qpipe.config.

Run from the TaskOne folder:   python -m pytest -v
"""
from pathlib import Path
import numpy as np
import pytest

from qpipe import get_material, material_names, make_grid, load_config, material_config
from qpipe.materials import k_fermi_parabolic, SQRT3

# Band data saved by the ORIGINAL scripts (TaskOne, tag taskone-v0-baseline), kept as a
# permanent reference so we can always prove the refactor didn't change the physics.
OLD_BANDS = Path(__file__).resolve().parent / "fixtures" / "band_structures_v0.npz"
K = (2 * np.pi / SQRT3, 2 * np.pi / 3)          # a graphene K point (k·a)


# ---------- 1. the refactor did not change the physics ----------
@pytest.mark.skipif(not OLD_BANDS.exists(), reason="tests/fixtures/band_structures_v0.npz missing")
@pytest.mark.parametrize("name", ["Graphene", "h-BN", "MoS2_1L", "GaAs", "Silicon", "Cu_Metal"])
def test_matches_old_pipeline(name):
    """New models evaluated on the OLD grid reproduce the OLD saved energies exactly."""
    d = np.load(OLD_BANDS)
    i = list(d["materials"]).index(name)
    KX, KY = np.meshgrid(d["kx"], d["ky"])
    Ec, Ev = get_material(name).evaluate(KX, KY)
    np.testing.assert_allclose(Ec, d["E_cond"][i], atol=1e-12)
    if Ev is not None:
        np.testing.assert_allclose(Ev, d["E_val"][i], atol=1e-12)


# ---------- 2. physics sanity at known k-points ----------
def test_graphene_dirac_point():
    Ec, Ev = get_material("Graphene").evaluate(np.array(K[0]), np.array(K[1]))
    assert abs(Ec) < 1e-9 and abs(Ev) < 1e-9


@pytest.mark.parametrize("name", ["h-BN", "MoS2_1L"])
def test_honeycomb_gap_at_K(name):
    m = get_material(name)
    Ec, Ev = m.evaluate(np.array(K[0]), np.array(K[1]))
    assert Ec - Ev == pytest.approx(m.nominal_gap(), abs=1e-9)


def test_gaas_direct_gap_at_gamma():
    Ec, Ev = get_material("GaAs").evaluate(np.array(0.0), np.array(0.0))
    assert Ec - Ev == pytest.approx(1.42)


def test_silicon_indirect_gap():
    m = get_material("Silicon")
    Ec, _ = m.evaluate(np.array(0.85 * np.pi), np.array(0.0))     # CBM in a valley
    _, Ev = m.evaluate(np.array(0.0), np.array(0.0))               # VBM at Gamma
    assert Ec - Ev == pytest.approx(1.12)


def test_parabolic_fermi_circle():
    m = get_material("Parabolic_Cu111")
    for E in (-0.3, 0.0, 0.4):
        kF = k_fermi_parabolic(E)
        Ec, _ = m.evaluate(np.array(kF), np.array(0.0))
        assert Ec == pytest.approx(E, abs=1e-12)
    assert k_fermi_parabolic(0.0) == pytest.approx(0.2174, abs=1e-4)


def test_parameter_override():
    m = get_material("Graphene")
    Ec1, _ = m.evaluate(np.array(0.0), np.array(0.0))
    Ec2, _ = m.evaluate(np.array(0.0), np.array(0.0), t=1.0)
    assert Ec1 == pytest.approx(3 * 2.7) and Ec2 == pytest.approx(3.0)
    with pytest.raises(KeyError):
        m.evaluate(np.array(0.0), np.array(0.0), not_a_param=1)


# ---------- 3. grid and units ----------
def test_grid_layout():
    g = make_grid(get_material("Graphene"), n=512, k_half=9.0)
    assert g.k.shape == (512,)
    assert g.k[256] == 0.0                              # k = 0 on a pixel
    assert g.dk == pytest.approx(18 / 512)
    assert np.allclose(np.diff(g.k), g.dk)               # uniform


@pytest.mark.parametrize("name", material_names())
def test_units_both_ways(name):
    m = get_material(name)
    g = make_grid(m, n=256, k_half=2.0)
    np.testing.assert_allclose(g.k_invA * m.a_A, g.k_ka)
    native = g.k_ka if m.native_unit == "ka" else g.k_invA
    np.testing.assert_allclose(native, g.k)


# ---------- 4. config ----------
def test_config_resolution():
    cfg = load_config()
    gr = material_config(cfg, "Graphene")
    pb = material_config(cfg, "Parabolic_Cu111")
    assert gr["slicing"]["shape"] == "gaussian" and gr["grid"]["k_half"] == 9.0
    assert pb["slicing"]["shape"] == "lorentzian" and pb["grid"]["k_half"] == 1.0
    assert pb["grid"]["n"] == gr["grid"]["n"]            # inherited from defaults
    assert len(gr["energies"]) == 70
    assert gr["energies"][0] == pytest.approx(0.05) and gr["energies"][-1] == pytest.approx(3.5)
    for name in cfg["run"]:
        material_config(cfg, name)                        # every run entry resolves
