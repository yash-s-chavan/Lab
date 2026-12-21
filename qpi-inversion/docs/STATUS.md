# qpi-inversion: status and roadmap

## Current results (stage 1: parabolic / Cu(111)-like circles)

Synthetic data: 2000 train / 200 val / 200 test (k_F 0.06–0.30 Å⁻¹), ood_small
(0.03–0.06), ood_large (0.30–0.40), cu111 (46 real-parameter energies, −0.40…+0.50 eV).
"floor" = same radius measurement on the TRUE slice (pixel-grid limit).

| set | supervised `parabolic_v1` radius err (floor) | IoU | physics-only `parabolic_physics` radius err | IoU |
|---|---|---|---|---|
| test | 0.20% (0.25%) | 0.73 | 2.00% | 0.39 |
| cu111 | 0.16% (0.24%) | 0.75 | 5.54% | 0.11 |
| ood_large | 0.13% (0.18%) | 0.76 | 4.33% | 0.09 |
| ood_small | 3.23% (2.23%) | 0.77 | 42.2% | 0.57 |

Interpretation (agreed with the user):
- Supervised recovers circle size at the measurement limit; small circles are mostly a
  resolution limit (they're a few pixels wide and their QPI rim merges with the q=0 peak).
- Physics-only (self-supervised: never sees true slices; trained to make the QPI of its
  own prediction match the input) gets **size and centring** right but draws **thick,
  saturated, jagged rings**. Its QPI consistency is ~7× *better* than supervised
  (1e-4 vs 8e-4) while being less correct: the QPI is insensitive to line thickness,
  edge roughness and brightness. Centring comes free from the U-Net's translation
  equivariance.
- Supervised rings are slightly flat-topped/too bright (Dice pushes toward saturation).
- IoU depends on true ring thickness (small k_F → thick rings → easier overlap); quote
  radius error as the headline metric.

## Run names (renamed 2026-12-02)

| run | was | what it is |
|---|---|---|
| `circles_supervised` | parabolic_v1 | supervised (sees true slices), 30 epochs |
| `circles_physics` | parabolic_physics | physics-only, no penalties, 30 epochs |
| `circles_physics_sparse` | phys_sparsity_1e-2_e30 | physics + sparsity 1e-2 + peak 1e-3, 30 epochs |
| `circles_physics_sparse_sym_strong` | phys_sp1e-2_sym1e-2 | + symmetry 1e-2: collapsed to a bright centre dot |
| `circles_physics_sparse_sym_weak` | (new) | + symmetry 1e-3 |
| `graphene_physics` | (new) | physics-only, no penalties, graphene dataset, 30 epochs |

Deleted runs (sparsity sweep; test medians kept here; peak = 1e-3 in all):

| run | epochs | radius err | centred | IoU | drift px | IoU aligned |
|---|---|---|---|---|---|---|
| phys_sparsity_1e-4 | 20 | 42.3% | 8.9% | 0.06 | 11.2 | 0.44 |
| phys_sparsity_1e-3 | 20 | 34.7% | 4.2% | 0.07 | 9.5 | 0.46 |
| phys_sparsity_1e-2 | 20 | 12.6% | 3.0% | 0.11 | 4.1 | 0.48 |
| phys_sparsity_3e-3_e30 | 30 | 23.7% | 0.9% | 0.10 | 6.3 | 0.52 |

Conclusion: 20 epochs is too few for the physics-only model; sparsity 1e-2 was best.

Physics-only circles, test medians (30 epochs; peak 1e-3 wherever sparsity is on):

| run | radius err | centred | IoU | drift px | IoU aligned | lit px vs true |
|---|---|---|---|---|---|---|
| circles_physics | 2.0% | 0.5% | 0.39 | 2.0 | 0.49 | 1.85× |
| circles_physics_sparse | 10.9% | 0.7% | 0.12 | 4.0 | 0.56 | 1.34× |
| circles_physics_sparse_sym_strong | 98% | 55% | 0.00 | (dot) | 0.07 | 0.36× |
| circles_physics_sparse_sym_weak | **0.42%** | 0.33% | **0.71** | **0.0** | 0.71 | 1.22× |
| (supervised, for reference) | 0.20% | 0.2% | 0.73 | 0.0 | 0.73 | 1.36× |

Symmetry 1e-3 removes the drift completely (also cu111 0.25%, ood_large 0.11%); IoU now
matches supervised without ever seeing a true slice. 1e-2 is too strong (collapses to a dot).
Weak spots: ood_small 10% radius error (supervised 3%), large rings still dotted/broken.

graphene_physics (physics-only, no penalties) test: IoU 0.08, drift 9.5 px, IoU aligned 0.47,
lit 1.8×: right six-pocket pattern and size, but drifted and drawn as thick blobs.

### Penalties: removed 2026-12-19 (code archived at git tag `penalties-v1`)

Judged a failure overall (per-material weight tuning never converged; possibly too little
test diversity / overfitting; worth revisiting). Replaced by constraints built into the model
(`ml.model.symmetric`, `ml.model.peak_normalise`): the output is averaged with its flip
through k = 0 (exact p(k) = p(-k), so no drift, no weight) and divided by its max. Peak
normalisation hardly matters for the physics loss (already brightness-blind); symmetry
should remove the drift; thickness is not addressed. Runs: `circles_physics_sym`,
`graphene_physics_sym` (physics-only, 30 epochs). `probe`/`sweep` tools removed with the
penalties.


Test medians (physics-only, 30 epochs, symmetric + peak-normalised output):

| run | set | radius err | drift px | IoU | lit vs true | consistency |
|---|---|---|---|---|---|---|
| circles_physics_sym | circles test / ood_small / ood_large / cu111 | 0.57% / 32% / 0.23% / 0.24% | 0 | 0.53 / 0.58 / 0.62 / 0.60 | 1.87× | 7.6e-5 |
| graphene_physics_sym | graphene test / ood_small / ood_large | – | 0 | 0.55 / 0.47 / 0.52 | 1.83× | 3.6e-5 |
| mixed_physics_sym (one model, both sets) | circles test / ood_small / ood_large / cu111 | 0.79% / 14% / 0.25% / 0.31% | 0 | 0.55 / 0.63 / 0.64 / 0.56 | 1.81× | 1.1e-5 |
| mixed_physics_sym | graphene test / ood_small / ood_large | – | 5 / 0 / 10 | **0.00** / 0.53 / **0.00** | 0.98× | 1.1e-4 |

- Symmetry removes drift on both sets with no tuning; graphene IoU 0.08 -> 0.55. Rings
  still ~1.8x too thick (not addressed).
- Mixed model (`--dataset mixed`, evaluated as `<run>_on_parabolic` / `_on_graphene`, same
  samples as the single-shape runs): circles as good or better (ood_small 32% -> 14%), but
  for graphene pockets bigger than the smallest it draws a **ring through the six K points**
  (flat angular distribution at the right |k|) instead of six pockets: a circle-shaped local
  minimum with 3x worse QPI consistency. Small pockets (ood_small) still come out right.

Penalty results (kept for reference):

Graphene, physics-only, test medians:

| run | sparsity | symmetry | drift px | sym err | lit | IoU aligned |
|---|---|---|---|---|---|---|
| graphene_physics | 0 | 0 | 9.5 | 0.118 | 1.81 | 0.47 |
| graphene_physics_sparse_sym | 1e-2 | 1e-3 | **1.0** | 0.009 | 0.22 | 0.17 |
| graphene_physics_sparse_sym_cal | 2.5e-3 | 1.5e-4 | 7.2 | 0.071 | 1.20 | 0.46 |

(peak 1e-3 in all.) Circles weights anchor the pockets but draw them dim (on-ring
brightness 0.41; IoU at threshold 0.2 is 0.55 vs 0.40 unpenalised, so the shapes are
better). The peak guard is gamed by a few saturated pixels. Lower weights fix brightness
but the drift returns. Untested: sparsity 2.5e-3 + symmetry 1e-3.

- The circles model applied to graphene (never trained on it) just copies the QPI spot
  pattern (IoU aligned 0.05, consistency 150x worse): penalties shape training only.
- **TV:** not swept. Probe: large rings already have true-level TV (ood_large 0.97),
  so TV can't join the gaps in dotted rings; only small rings (1.36) have room.
- **Tools:** `python -m ml probe --run R --term T` (gradient "pull" of each term vs physics,
  term value on predictions vs true slices; no training) and `python -m ml sweep`
  (batch train + val table with a fixed pass rule). Matching the pull carried sparsity
  over sensibly; it under-weighted symmetry on graphene (measured on an already-drifted
  model). Metrics `lit_ratio`, `tv_ratio` added.

## What is general vs circle-only (audit, 2026-12-02)

Requirement: losses and metrics must work for any slice shape (ellipses, graphene's K/K'
pockets), not assume a circle or a "centre of the shape".

- **Shape-independent losses:** physics, sparsity, peak (slices are peak-normalised for every
  material), tv, support, symmetry.
- **symmetry** anchors the pattern to k = 0 (the zone centre Γ), not to the shape: with no
  magnetic field E(k) = E(-k) for every material, so p(k) = p(-k). Graphene's pockets at K and
  K' = -K pass (the flip swaps them). Implemented exactly between pixels (k = 0 sits half a
  pixel off-grid on the ML grid, so a plain image flip would be wrong). Floor on true slices:
  exactly 0 for smooth patterns, ~1 % of a 5-px-shifted value for thin rings (pixel limit).
  **Set its weight to 0 for magnetic materials** (time-reversal broken).
- **Shape-independent metrics:** drift_px (best-alignment shift by cross-correlation),
  iou_aligned / mse_aligned (shape quality ignoring position), symmetry_err (+ floor),
  consistency.
- **Circle-only (parabolic stage):** radius_err, radius_err_floor, radius_err_centred,
  centre_offset, and the training data (ParabolicGenerator). The ellipse → graphene stage is
  what actually tests generality.
- **Why physics-only models drift:** sliding a slice leaves its QPI unchanged, so the physics
  loss scores a shifted answer as well as the right one; sparsity/peak/tv are position-blind
  too. Supervised training does not drift (true slice is centred).

## Next steps (roadmap)

1. **Fienup phase retrieval (HIO)** as a no-ML baseline: benchmark, sanity check on real
   data, diagnose which constraints matter, possible hybrid (ML prediction as Fienup's
   starting guess). Support constraint can come from the data (slice extent ≈ half the
   QPI extent).
2. ~~Penalties for the physics-only loss~~: tried, removed (tag `penalties-v1`); replaced by
   built-in symmetric + peak-normalised output.
3. **Combined loss** (bce + dice + physics) as a third run.
4. **Physics-parameterised output** (predict k_F, η and render the slice) as a strong
   circle-specific comparison.
5. **Extra inputs:** QPI at neighbouring energies (cheap, genuinely new information; planned with the PI, next);
   longer term, the measured Fourier *phase* of real STM maps (phase-referenced QPI),
   which needs a realistic real-space forward model (T-matrix). Phase computed from the
   band structure is NOT a valid input (it is the answer); phase estimated from the
   amplitude adds no new information (only a better starting point).
6. **Band reconstruction:** fit E = E0 + (ħ²/2m*)k_F² to predicted k_F over the cu111
   energies → recover m* = 0.4, E0 = −0.45 eV.
7. Harder shapes: ellipses (anisotropic mass) → graphene → "train on graphene, fail on
   GaAs" demo → noise/realism → pseudospin → real STM data.