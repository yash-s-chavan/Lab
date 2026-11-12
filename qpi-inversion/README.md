# qpi-inversion

Recover constant-energy contours (k-space slices) of a material from its
quasiparticle-interference (QPI) map, the Fourier transform of STM conductance maps.

- **Forward model** (deterministic): band structure E(k) → slice A(k, E) → QPI map C(q, E),
  where C is the autocorrelation of the slice, computed as IFFT(|FFT(A)|²) (Wiener–Khinchin).
- **Inverse problem** (ML): QPI map → slice. Autocorrelation discards Fourier phase, so this
  is a phase-retrieval problem; the model has to supply the missing information.

## Layout

```
config.yaml      every setting for a run (grid, line shape, energies, QPI options)
qpipe/           the pipeline package
  materials.py   band models in one registry (6 lattice models + parabolic Cu(111))
  grid.py        uniform FFT-ready k-grids, k stored in both k·a and 1/Å
  config.py      loads config.yaml, resolves per-material settings
  __main__.py    command line:  python -m qpipe <command>
tests/           validation (incl. exact match against the original scripts)
ml/              inversion models (next)
notebooks/       exploration and figures
data/, outputs/  generated, not tracked by git
```

## Setup

```bash
pip install -e ".[dev]"     # from this folder; makes `qpipe` importable anywhere
python -m qpipe info        # list materials and the resolved config
python -m pytest            # run all checks
```

## Adding a material

Register a band function in `qpipe/materials.py`:

```python
@register("MyMaterial", native_unit="ka", a_A=3.0, lattice="square",
          energies=dict(band="cond", start=0.1, stop=2.0, step=0.05))
def my_material(KX, KY, t=1.0):
    return -2 * t * (np.cos(KX) + np.cos(KY)), None
```

Default parameter values (here `t`) can be overridden per material in `config.yaml`.

## History

Started as `Lab/TaskOne/` (standalone scripts, git tag `taskone-v0-baseline`).
`tests/fixtures/band_structures_v0.npz` is that version's output, used to check that the
refactor reproduces it exactly.
