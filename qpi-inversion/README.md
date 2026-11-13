# qpi-inversion

Recover constant-energy contours (k-space slices) of a material from its
quasiparticle-interference (QPI) map, the Fourier transform of STM conductance maps.

- **Forward model** (deterministic): band structure E(k) → slice A(k, E) → QPI map C(q, E),
  where C is the autocorrelation of the slice, computed as IFFT(|FFT(A)|²) (Wiener–Khinchin).
- **Inverse problem** (ML): QPI map → slice. Autocorrelation discards Fourier phase, so this
  is a phase-retrieval problem; the model has to supply the missing information.

## Layout

```
config.yaml      every setting for a run (grid, line shape, energies, QPI, plots)
qpipe/           the pipeline package
  materials.py   band models in one registry (6 lattice models + parabolic Cu(111))
  grid.py        uniform FFT-ready k-grids, k available in both k·a and 1/Å
  lattice.py     Brillouin zones, high-symmetry points, K-K' vectors (k·a)
  slicing.py     band -> slices (gaussian | lorentzian, peak-normalised)
  qpi.py         slices -> QPI maps (zero-padded autocorrelation)
  io.py          the standard dataset file (save_dataset / load_dataset)
  viz.py         slice | QPI animations and single frames
  pipeline.py    runs the steps in order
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

## Running

```bash
python -m qpipe run Graphene           # -> data/Graphene.npz, outputs/Graphene.gif
python -m qpipe run all                # every material in config.yaml `run:`
python -m qpipe run all --no-plots
```

In Python / notebooks:

```python
from qpipe import load_dataset
from qpipe.viz import plot_frame
ds = load_dataset("data/Graphene.npz")
ds.slices.shape, ds.qpi.shape          # (n_E, 512, 512), (n_E, 256, 256)
ds.k("ka"), ds.k("invA")               # k axis in either unit
plot_frame(ds, energy=1.5)
```

## Machine learning (`ml/`)

Stage 1 is the parabolic band: every slice is one centred circle, so the radius can be
checked against the exact k_F. Settings live in the `ml:` section of `config.yaml`.

```bash
pip install torch                      # once
python -m ml train --smoke             # 1-minute check that everything runs
python -m ml all                       # make data -> train (30 epochs) -> evaluate
python -m ml train --mode physics --run parabolic_physics   # no true slices used
python -m ml evaluate --run parabolic_physics
```

| file | does |
|---|---|
| `ml/data.py` | synthetic (QPI, slice) pairs with random m*, E0, η, k_F; splits by k_F |
| `ml/model.py` | small U-Net |
| `ml/losses.py` | pixel losses (BCE + Dice) and the physics-consistency loss |
| `ml/train.py` | training loop; writes `runs/<run>/model.pt`, `history.json` |
| `ml/metrics.py` | pixel error, contour overlap, radius error vs k_F, QPI consistency |
| `ml/evaluate.py` | writes `runs/<run>/results.npz` + `summary.json` (read by the dashboard) |

Splits: `train/val/test` (k_F in the training range), `ood_small` / `ood_large`
(circles smaller / larger than any seen in training), `cu111` (real Cu(111) parameters).

## Dashboard (`dashboard/`)

```bash
pip install streamlit
streamlit run dashboard/app.py          # opens in the browser
python -m dashboard.demo_run            # optional: FAKE runs to preview the layout
```

Tabs: the problem (Cu(111) slice → QPI) · the data · accuracy vs circle size ·
explorer (input | truth | prediction | error for any sample) · compare two runs.
Every figure is a plain matplotlib function in `dashboard/figures.py`, so the same plots
can be saved for slides. Demo runs (`runs/DEMO_*`) are flagged in red; delete them any time.

## Dataset file

`data/<material>.npz`: `energies`, `k_ka`, `k_invA`, `q_ka`, `q_invA`, `E_band`, `slices`
(peak-normalised), `qpi` (C(q=0) = 1), plus JSON metadata recording the material, line shape,
parameters and the full resolved config used to make it.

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
