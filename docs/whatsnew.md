# What's new in 1.3

PorosityFE 1.3 is not released yet: this page describes the development
version on master (`1.3.0.dev0`), which will be the first release since
1.2.0 (2026-05-11). It is an overview; the {doc}`changelog` has every
change, with its numbers. Read
[Results that change on upgrade](#results-that-change-on-upgrade) before
you compare 1.3 results with 1.2 ones.

## Established and research methods

Every method is now in one of two sections: {doc}`established` and
{doc}`research`. The first have been compared with tests on porous laminates or
are standard theory; the second rest on an assumption about voids that has not
been tested. Most of what this page describes is new, and much of it is in the
second. `porosity-analyze --list-methods` prints both lists, and the app keeps
the research results in a tab of their own.

## The NCR summary

The nonconformance summary takes several void content readings across a panel, each
with its own suggested path, and names the loads that set the path. The bands behind
it can be your organisation's own ([NCR disposition path](research.md#ncr-disposition-path)).

## Delamination and fracture mechanics (FE)

A delamination is now an explicit crack in the FE model, alongside the
smeared porosity ({doc}`theory/delamination`):

- **`Delamination`**: a strip, rectangle or ellipse at a ply interface,
  passed as `CompositeMesh(..., delaminations=...)`. The interface's node
  plane is duplicated and tied outside the crack. Results without a
  delamination are unchanged bit for bit.
- **Crack-face contact** keeps the faces from interpenetrating.
- **VCCT energy release rates** along the front, with Benzeggagh-Kenane
  toughness. The critical load factor `fracture_load_factor` is joined by
  `interior_fracture_load_factor`, the minimum away from the mesh-dependent
  side faces.
- **Porosity-dependent toughness.** The default law's coefficients are
  uncalibrated placeholders, and every result they change carries
  `toughness_uncalibrated = True`.
- **An uncertainty band** on the load factor (opt-in).
- **Interlaminar stresses** at the ply interfaces, with stress-based onset
  criteria, and O'Brien's free-edge energy release rate.
- **The ASTM fracture specimens** DCB, ENF and MMB (`CompositeMesh.for_dcb`
  / `for_enf` / `for_mmb`, loadings `'dcb'` / `'enf'` / `'mmb'`), verified
  against the NASA benchmark reports.
- **Delamination in the app** (a Defects panel), the CLI and the NCR
  record, all opt-in.

The load factor predicts growth onset, and it takes no buckling into
account (see linear buckling below). **Delamination growth** carries on
from there by node release (`FESolver.delamination_growth`): the critical
load against the crack, stable or unstable, and fatigue growth by a Paris
law with your coefficients (`FESolver.fatigue_delamination_growth`; none
ship), through porous regions that lower the toughness. Linear, with no
cohesive zone or R-curve; in the app's Results tab and
`porosity-analyze --delam-growth`.

## Porosity

- **In-plane porosity maps**: `PorosityMap` holds the void content on an
  in-plane grid (from a CSV of a C-scan or CT, or a background with
  `PorosityPatch` zones), and `PorosityField.from_map` makes it the
  in-plane variation of the field. The FE path resolves it; the empirical
  failure load sees its mean.
- **Measured profiles**: `PorosityField.from_profile` takes a void content per ply
  or per slice through the thickness.
- **Strengths of whole plies**: `FESolver(strength_porosity='ply')` lets the ply
  strengths read the void content of the ply instead of each element's, which grows
  as the mesh is refined through a ply (opt-in).

**Open-hole coupons.** `CompositeMesh.for_open_hole` meshes the ASTM D5766 /
D6484 coupon around its hole, and `open_hole_analysis` gives the stress
concentration against Lekhnitskii's orthotropic plate and the Whitney-Nuismer
notched-strength factors (`porosity-analyze --open-hole`, an app panel; see
{doc}`theory/fe`). `progressive_failure(fiber_fracture_energy=...)` predicts the
strength of the coupon from ply properties, with no distance to fit
({doc}`theory/failure`, "Strength of a coupon with a hole").

**Hybrid laminates.** A `PlyStack` gives every ply its own material and
thickness and stands in for the material of the FE path: each element takes
its ply's stiffness, porosity micromechanics, strengths and CTEs, and the
weaker side governs at an interface between two materials
(`porosity-analyze --plies`, an app panel; see {doc}`theory/fe`). The
empirical solver takes a stack of one material and refuses a hybrid.

**Random porosity fields and FE uncertainty.** `PorosityField.random`
draws a seeded random in-plane map of void content, of a given CoV and
correlation length. `fe_porosity_uncertainty` (`porosity-analyze --fe-uq`,
an app panel) solves the FE coupon once per draw, and both uncertainty
studies rank which inputs drive each output (`sensitivity_ranking`). See
{doc}`theory/uncertainty`.

## Specimens and load cases

- **`'ilss'` is the ASTM D2344 short-beam test** on its own specimen mesh
  (`CompositeMesh.for_ilss`). It was a three-point bend of whatever coupon
  the mesh was.
- **Three- and four-point flexure** on roller supports (ASTM D7264
  procedures A and B, `CompositeMesh.for_flexure`), in the library and the
  app.
- **Thermal and cure residual stress**: optional lamina CTEs on
  `MaterialProperties`, `FESolver.solve(delta_T=...)`, and a thermal
  section in the app.

## The FE solver

- **The incompatible-mode brick `'hex8i'` is the default formulation.**
  Plain `'hex8'` stays selectable.
- **Boundary conditions are imposed exactly** by eliminating the
  prescribed degrees of freedom, not by a penalty.
- **The production mesh resolves every ply**: 30 x 10 x `n_plies`, capped
  at 48 element layers. Above the cap, thick laminates keep their stacking
  sequence where an `nz` allows it.
- **Faster solves**: assembly and stress recovery are batched, and the
  sparse LU factorizations of the last two constraint sets are cached. On
  the production mesh a first solve became about 5 times faster and a
  repeat solve about 60 times.
- **A memory budget** (`FESolver(max_memory_gb=...)`, default 80 % of
  physical memory, or of a Linux container's memory limit when that is
  smaller). Each factorization is estimated before it is built,
  and refused with the estimate and the alternatives when it does not
  fit. With `solver='cg'` nothing is factorized, the knockdown's pristine
  reference included.
- **New results**:
  - reaction forces and the effective modulus
  - the first-ply-failure load factor
  - interior failure metrics, away from the stress singularities
  - nodal stresses
  - the failure-mode maxima
- **Binary VTU export** for ParaView.
- **`refinement_study`**: a mesh-convergence study of any load case, with
  observed orders, Richardson extrapolates and a convergence flag per
  quantity. The app runs it from its Results tab.
- **An opt-in direction-aware porosity degradation**
  (`porosity_degradation='directional'`) for flat voids, recorded on the
  results and in the JSON export, and offered in the app and in
  `porosity-analyze --porosity-degradation`. It is uncalibrated.
- **A calibrated strength rule, now the default**
  (`strength_degradation='empirical'`): each ply strength follows the
  Judd-Wright law of its mode at the element's void content.
  `'stiffness'` is the 1.2 rule, the square root of a stiffness retention.
  Recorded on the results and in the JSON export, and offered in the app and
  in `porosity-analyze --strength-degradation`.

## The app, the CLI and reporting

- **The Streamlit app** gained:
  - the flexure, thermal and fracture modes
  - the Defects panel
  - the mesh-convergence check
  - uncertainty analysis
  - a PNG download per figure and a VTU download
  - a custom material loaded from a JSON file, the plate size as an input,
    and saved scenarios that restore the inputs and compare two runs
  - a fatigue and environment panel in the Results tab

  The app is now the `porosity_app` package; `streamlit run app.py` is
  unchanged.
- **`porosity-analyze`** gained `--jobs N` (parallel sweeps), `--uq`
  (uncertainty propagation) and delamination screening. It also takes the
  laminate (`--layup`, `--t-ply`), a choice of configurations
  (`--configs`), an FE solve per configuration (`--fe LOADING`), the
  allowable porosity (`--required-knockdown`), solver material cards
  (`--material-cards`), a material from a JSON file (`--material-file`)
  and the fatigue and hygrothermal knockdowns (`--cycles`,
  `--service-temperature`, `--moisture`).
- **Progressive failure (FE)**: `FESolver.progressive_failure` follows the
  ply failures after the first one to the ultimate load of the laminate, and
  `FESolver.ultimate_envelope` does it around a plane of in-plane loads. Over
  the seven tension datasets the FE error falls from 10.4 to 9.0 %. `porosity-analyze
  --progressive`, `validate_porosity --fe` and a Results-tab panel run
  it. `delta_T=` puts the cure residual stress under the load, here and in the
  first-ply envelopes. By default the stiffness a cracked ply keeps is an
  assumption;
  `matrix_cracking='density'` works it out from the crack density. See
  {doc}`theory/failure`, "Progressive failure".
- **In-situ strengths (FE, opt-in)**: a thin ply held between others cracks
  later than on its own. `in_situ_stack(material, ply_angles)` gives the
  laminate with those strengths, from the ply's measured toughness. See
  {doc}`theory/failure`, "In-situ strengths".
- **Fibre kinking (FE, opt-in)**: `failure_criterion='larc04'` runs the
  NASA LaRC04 criteria, in which the compressive strength of a porous ply
  follows from its shear strength and stiffness. From the calibrated shear
  law alone it predicts the four compression datasets to 13.0 %, where the
  compression law is 14.1 % off. See {doc}`theory/failure`, "LaRC04".
- **Combined in-plane loading and failure envelopes (FE)**:
  `FESolver.in_plane` strains the coupon by any combination of N_x, N_y
  and N_xy from three solves, and `FESolver.failure_envelope` draws the
  first-ply-failure envelope of the porous laminate beside the pristine
  one's; `porosity-analyze --envelope` and a Results-tab panel run it. See
  {doc}`theory/fe`, "Combined in-plane loading and failure envelopes", for
  what the gripped-edge model is and is not.
- **Linear buckling (FE)**: `FESolver.buckling` gives the buckling load
  factors and modes of the compression or shear coupon, with porosity in
  each element's stiffness and the sublaminate buckling over a
  delamination; `porosity-analyze --buckling` and a Results-tab panel run
  it against the void-free laminate.
- **Fatigue options** (opt-in): a Goodman mean-stress correction to the
  stress ratio, which may differ per mode, and a porosity-dependent S-N
  slope with no shipped coefficient (`FatigueModel(mean_stress=...,
  porosity_slope=...)`, `EmpiricalSolver(..., fatigue_model=...)`).
- **The NCR disposition bands are a `DispositionPolicy`.** The defaults
  are labelled illustrative: the released drawing or process
  specification governs.
- **`validate_porosity --fe`** runs the FE solver against the strength
  and modulus datasets. The FE moduli are off by 6.6 % on average and the FE
  strengths, at the ultimate load of each coupon, by 12.4 %, about what the empirical laws are
  whose coefficients they use. The 1.2
  strength rule is off by 21.4 % (`--fe-strength stiffness`). See
  {doc}`theory/failure`, "Calibrated strengths", for the limits.
- **More validation data, and what it says.** Eight strength and modulus datasets
  were added, and those of Bowles 1992, Elhajjar 2025, Jeong 1997, Liu 2006, Liu 2018, Olivier 1995 and Stamopoulos
  2016 read again from the papers; Almeida 1994, Wang 2022, Wen 2023 and Zhang 2025, which have no
  such data, were removed. Bender 2020, Costa 2001, Koushyar 2011 and Liu, Guo and Zhang 2006 add six more on
  interlaminar shear, and Liu, Zhang and Wang 2004 one on bending (32 now). None was used to fit anything. The headline error rises from 6.0 to
  10.7 %: 7.3 % up to the 5 % voids the laws are calibrated to and 17.8 % beyond. Two files
  are still not checked against their papers; the README names them.
  `validate_porosity` prints both, and writes the coefficient each study supports into its
  report. See {doc}`theory/empirical`, "What each study supports".
- **An uncertainty band for a laminate without tests**:
  `propagate_uncertainty(coef_cov='studies')` scatters the coefficient as the published
  studies do, and `--uq` and the app do so by default. See {doc}`theory/uncertainty`.
- **`fit_knockdown`** fits the coefficient of a knockdown law to coupon
  strengths against void content, with a confidence interval, ready to
  pass to `EmpiricalSolver` as an override.
- **Allowable porosity**: `EmpiricalSolver.allowable_porosity` gives the
  largest void content that still retains a required strength, the
  inverse of the knockdown laws. The NCR form takes an optional required
  retained strength and reports the governing allowable void content.
- **Material cards**: `material_cards` writes the porosity-degraded ply as
  Abaqus keywords or Nastran `MAT8` / `MAT9` entries, one material per
  distinct ply void content, with the ply table. `porosity-analyze
  --material-cards` and the app's Export tab write them too.
- **JSON exports** carry a `units` block. The results schema is at 1.3,
  with additive blocks only.
- **An `IM7_8552_epoxy` material preset** carries interlaminar toughness
  (NASA/CR-2011-217305), so the fracture features work on it without
  manual entry. Its strengths are the NCAMP qualification means. Its resin
  Poisson ratio is an assumption, flagged in the entry.

## Results that change on upgrade

These change numbers you may have recorded with 1.2. Each is explained in
the {doc}`changelog`.

- **FE knockdown**: it is now a real stiffness ratio (porous over pristine
  structural stiffness). It was a ratio of signed domain-mean stresses,
  clamped to 1.
- **Micromechanics**:
  - The Mori-Tanaka Eshelby tensor had three errors, now corrected.
  - Voids with three different radii use the general-ellipsoid tensor.
- **FE formulation and mesh**:
  - `'hex8i'` is the default element.
  - The boundary conditions are exact.
  - The production mesh has one element layer per ply.
  - Elements take the ply at their centroid exactly.
- **`'ilss'`** solves the D2344 short-beam specimen.
- **Voids are long, flat and thicken the plies.** Every modulus of a porous laminate, from the FE
  solver, lamination theory and the material cards, is now that of the laminate at
  its own thickness, about 1 % lower per 1 % voids along the fibres. A quasi-isotropic T800/epoxy
  coupon at 3 % uniform voids keeps 0.968 of its stiffness, not 0.992. **Give the
  plies the thickness of the porous laminate.** The voids run along the fibres and are three times as
  wide as high unless you say otherwise (`void_shape=`, `--void-aspect`), so they cost more
  through the thickness than in the plane. For a void-free thickness, and for the
  old numbers, use `porosity_degradation='isotropic'`. The mean error over the
  measured moduli falls from 8.1 to 6.6 %. See {doc}`theory/micromechanics`,
  "Long voids in the ply".
- **FE strengths fall much further with porosity.** Each ply strength
  now follows the calibrated law of its mode instead of the square root of
  its stiffness retention, so every failure index of a porous model rises
  and every first-ply-failure load falls. A quasi-isotropic T800/epoxy
  coupon at 3 % uniform voids kept 0.99 of its pristine first-ply-failure
  load in compression and 1.00 in tension; it now keeps 0.81 and 0.83.
  Stiffness, stresses, the knockdown and the fracture results do not depend on
  the rule.
  `strength_degradation='stiffness'` gives the old numbers, exactly. With
  `porosity_degradation='directional'` the direction-dependent strengths need
  it too: under the new default that option changes the stiffness only.
- **Voids cost less in in-plane shear and transverse tension.** The Judd-Wright
  coefficients are 6.0 and 6.6 (were 8.0 and 10.0), the highest that a checked study
  supports: at 3 % voids 0.835 and 0.820 of the strength are left, not 0.787 and 0.741.
  Both solvers use them. See {doc}`theory/empirical`, "Calibrated coefficients".
- **Failure**:
  - Hashin sees the interlaminar stresses, with a delamination mode.
  - `tsai_wu_F12` is the normalized coefficient it was documented as.
  - Geometric void elements are skipped consistently.
- **`solve('tension')`** pulls by default; it used to be a compression
  solve.
- **Iterative solves**: `solver='cg'` / `'minres'` returned wrong answers
  at the default `rtol` under the old penalty constraints.
- **Empirical layup scaling**: the binned `f_md / 0.5` rule is replaced by
  a lamination-theory energy blend. Quasi-isotropic layups are unchanged.
- **The `interface` porosity profile** is scaled to its requested mean in
  the FE.
- **Round-off only**: the sparse LU now pivots on the diagonal, which
  moves FE results within the regression gate's 1e-9 tolerance.

## Deprecations and platforms

- **Deprecations.** Ten names and paths are deprecated in 1.x and removed
  in 2.0. The warning ones emit a `DeprecationWarning` that names 2.0. See
  {doc}`deprecations`.
- **Python 3.11 to 3.14.** Python 3.10 reached end of life in October 2026.
- **Releases** publish to PyPI from a version tag through trusted
  publishing.
- **The PyQt6 desktop GUI** is no longer shipped. The supported interfaces
  are the Streamlit app, the `porosity-analyze` and `validate_porosity`
  commands, and the library.
