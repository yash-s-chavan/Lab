"""Band-structure models: one registry for every material.

Each material is a function  bands(KX, KY, **params) -> (E_cond, E_val or None)
with k in the material's NATIVE unit ("ka" for lattice models, "invA" for free-electron
models) and energies in eV. Default parameter values come from the function signature,
so they can be overridden from config.yaml or randomised by the ML data generator.

Adding a material:
    @register("MyMaterial", native_unit="ka", a_A=3.0, lattice="square",
              energies=dict(band="cond", start=0.1, stop=2.0, step=0.05))
    def my_material(KX, KY, t=1.0):
        E = -2 * t * (np.cos(KX) + np.cos(KY))
        return E, None

Run `python -m qpipe info` for a summary of every registered material.
"""
from dataclasses import dataclass
import inspect
import numpy as np

SQRT3 = np.sqrt(3.0)
UNITS = ("ka", "invA")
MATERIALS = {}


@dataclass(frozen=True)
class Material:
    name: str
    bands: callable        # f(KX, KY, **params) -> (E_cond, E_val or None)
    native_unit: str       # "ka" or "invA"
    a_A: float             # length (Å) used to convert between k·a and 1/Å
    lattice: str           # "honeycomb", "square", or "free"
    has_valence: bool      # False -> E_val is None (no real valence band in the model)
    params: dict           # default model parameters
    energies: dict         # default sweep: band, start, stop, step
    description: str = ""
    fermi_radius: callable = None   # optional analytic contour radius kF(E, **params), native units

    def evaluate(self, KX, KY, **overrides):
        """Return (E_cond, E_val) on the given k arrays (native units)."""
        unknown = set(overrides) - set(self.params)
        if unknown:
            raise KeyError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                           f"valid: {sorted(self.params)}")
        return self.bands(KX, KY, **{**self.params, **overrides})

    def nominal_gap(self, **overrides):
        return float({**self.params, **overrides}.get("gap", 0.0))


def register(name, *, native_unit="ka", a_A, lattice, energies,
             has_valence=True, description="", fermi_radius=None):
    if native_unit not in UNITS:
        raise ValueError(f"native_unit must be one of {UNITS}")

    def deco(fn):
        sig = inspect.signature(fn)
        params = {k: v.default for k, v in sig.parameters.items()
                  if v.default is not inspect.Parameter.empty}
        MATERIALS[name] = Material(name, fn, native_unit, float(a_A), lattice,
                                   has_valence, params, dict(energies), description,
                                   fermi_radius)
        return fn
    return deco


def get_material(name):
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"Unknown material '{name}'. Registered: {material_names()}") from None


def material_names():
    return list(MATERIALS)


# ---------------- shared building blocks ----------------
def honeycomb_f2(KX, KY):
    """|f(k)|^2 for nearest-neighbour honeycomb (Saito convention, k in units of 1/a)."""
    return np.maximum(0.0, 1.0 + 4.0 * np.cos(SQRT3 * KX / 2.0) * np.cos(KY / 2.0)
                      + 4.0 * np.cos(KY / 2.0) ** 2)


def square_disp(KX, KY):
    """Square-lattice cosine dispersion, 0 at Gamma, 4 at the zone corner."""
    return (1.0 - np.cos(KX)) + (1.0 - np.cos(KY))


# ---------------- honeycomb family ----------------
@register("Graphene", a_A=2.46, lattice="honeycomb",
          energies=dict(band="cond", start=0.05, stop=3.50, step=0.05),
          description="nearest-neighbour tight binding, Dirac cones at K")
def graphene(KX, KY, t=2.7):
    E = t * np.sqrt(honeycomb_f2(KX, KY))
    return E, -E


@register("h-BN", a_A=2.50, lattice="honeycomb",
          energies=dict(band="cond", start=3.00, stop=6.00, step=0.05),
          description="gapped honeycomb (staggered sublattice)")
def hbn(KX, KY, gap=5.95, t=2.3):
    E = np.sqrt((gap / 2) ** 2 + t ** 2 * honeycomb_f2(KX, KY))
    return E, -E


@register("MoS2_1L", a_A=3.16, lattice="honeycomb",
          energies=dict(band="cond", start=0.925, stop=3.00, step=0.025),
          description="gapped honeycomb stand-in for monolayer MoS2")
def mos2(KX, KY, gap=1.80, t=1.1):
    E = np.sqrt((gap / 2) ** 2 + t ** 2 * honeycomb_f2(KX, KY))
    return E, -E


@register("Kagome", a_A=5.49, lattice="honeycomb",
          energies=dict(band="both", start=-1.95, stop=0.95, step=0.05),
          description="nearest-neighbour kagome (CsV3Sb5-like stand-in): Dirac points, two "
                      "saddle points with hexagonal contours; flat band at 2t left out")
def kagome(KX, KY, t=0.5):
    # three sublattices; bond vectors (half the lattice vectors), oriented so the zone
    # matches the honeycomb (graphene) one: corners K at |k| = 4 pi / 3
    Q = (np.cos((SQRT3 * KX + KY) / 4) ** 2 + np.cos((SQRT3 * KX - KY) / 4) ** 2
         + np.cos(KY / 2) ** 2)
    root = np.sqrt(np.maximum(4 * Q - 3, 0.0))
    return -t * (1 - root), -t * (1 + root)          # upper, lower dispersive band


# ---------------- square family ----------------
@register("GaAs", a_A=5.65, lattice="square",
          energies=dict(band="cond", start=0.75, stop=4.00, step=0.05),
          description="direct gap at Gamma, cosine bands")
def gaas(KX, KY, gap=1.42, mc=2.0, mv=0.7):
    s = square_disp(KX, KY)
    return gap / 2 + mc * s, -gap / 2 - mv * s


@register("Silicon", a_A=5.43, lattice="square",
          energies=dict(band="cond", start=0.575, stop=2.25, step=0.025),
          description="indirect gap, 4 conduction valleys at 0.85 of Gamma-X")
def silicon(KX, KY, gap=1.12, valley=0.85, wc=1.72, wv=1.08):
    k0 = valley * np.pi
    d2 = np.minimum((np.abs(KX) - k0) ** 2 + KY ** 2, KX ** 2 + (np.abs(KY) - k0) ** 2)
    Ec = gap / 2 + wc * np.sin(np.minimum(np.sqrt(d2), np.pi) / 2) ** 2
    Ev = -gap / 2 - wv * square_disp(KX, KY)
    return Ec, Ev


@register("Cu_Metal", a_A=3.61, lattice="square", has_valence=False,
          energies=dict(band="cond", start=-3.90, stop=3.90, step=0.10),
          description="single s-like band crossing E = 0 (metal)")
def cu_metal(KX, KY, t=1.0):
    return -2.0 * t * (np.cos(KX) + np.cos(KY)), None


# ---------------- free-electron family ----------------
HB2M = 3.81  # hbar^2 / 2 m_e  (eV Å^2)


def k_fermi_parabolic(E, m_eff=0.4, E0=-0.45):
    """Analytic circle radius (1/Å) of the parabolic band at energy E."""
    return np.sqrt(np.maximum(np.asarray(E) - E0, 0.0) * m_eff / HB2M)


@register("Parabolic_Cu111", native_unit="invA", a_A=2.556, lattice="free",
          has_valence=False, fermi_radius=k_fermi_parabolic,
          energies=dict(band="cond", start=-0.40, stop=0.50, step=0.02),
          description="parabolic surface state, Cu(111) parameters "
                      "(a_A = Cu(111) surface lattice constant, used for unit conversion)")
def parabolic_cu111(KX, KY, m_eff=0.4, E0=-0.45):
    return E0 + HB2M / m_eff * (KX ** 2 + KY ** 2), None


@register("Rashba_BiTeI", native_unit="invA", a_A=4.34, lattice="free",
          energies=dict(band="both", start=-0.16, stop=0.50, step=0.02),
          description="giant Rashba spin splitting (BiTeI-like): two concentric rings per "
                      "energy; below the crossing (E < 0) both rings come from the lower band")
def rashba_bitei(KX, KY, m_eff=0.19, alpha=3.8):
    k = np.hypot(KX, KY)
    free = HB2M / m_eff * k ** 2
    return free + alpha * k, free - alpha * k        # inner ring, outer ring


@register("Bi2Te3_TI", native_unit="invA", a_A=4.38, lattice="free",
          energies=dict(band="cond", start=0.04, stop=0.44, step=0.01),
          description="topological-insulator surface state: Dirac cone with hexagonal "
                      "warping (Fu 2009), a concave six-pointed snowflake at higher energy")
def bi2te3_ti(KX, KY, v=2.55, lam=250.0):
    # E^2 = (v k)^2 + (lam k^3 cos 3theta)^2, and k^3 cos 3theta = kx^3 - 3 kx ky^2
    warp = lam * (KX ** 3 - 3 * KX * KY ** 2)
    E = np.sqrt((v * np.hypot(KX, KY)) ** 2 + warp ** 2)
    return E, -E


def summary():
    """Print one line per registered material (used by `python -m qpipe info`)."""
    from .grid import make_grid
    print(f"{'material':16s} {'unit':5s} {'a(Å)':>5s} {'lattice':9s} {'gap':>5s}  "
          f"{'E_cond range':>16s}  {'default sweep'}")
    for name, m in MATERIALS.items():
        g = make_grid(m, n=256, k_half=9.0 if m.native_unit == "ka" else 1.0)
        Ec, _ = m.evaluate(g.KX, g.KY)
        e = m.energies
        print(f"{name:16s} {m.native_unit:5s} {m.a_A:5.2f} {m.lattice:9s} {m.nominal_gap():5.2f}  "
              f"[{Ec.min():6.2f},{Ec.max():6.2f}]  {e['band']} {e['start']}..{e['stop']} "
              f"step {e['step']}")
