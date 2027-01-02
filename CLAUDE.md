# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Dev install (core + web + dev + docs)
pip install -e ".[all]"

# Tests
pytest tests/ -v                              # full suite
pytest tests/test_homogenization.py -v        # one module
pytest tests/test_fe_solver.py::TestName::test_x -v   # one test
# In Claude Code on the web containers, `pytest` is uv-isolated and
# cannot see the project deps installed by the SessionStart hook. Use
# `python -m pytest ...` there.

# Lint / type-check (matches .github/workflows/tests.yml)
ruff check .
mypy porosity_fe porosity_fe_analysis.py
# The mypy job in CI pins `numpy<2` because the type stubs were validated
# against numpy 1.x; numpy 2.x stubs surface unrelated errors (and NumPy
# 2.5's cannot be read at all with our `python_version = "3.11"`). Runtime
# stays unpinned, and SciPy needs NumPy 2 there, so the pin must live in a
# separate environment: never `pip install "numpy<2"` into the one that
# runs the tests. In Claude Code on the web containers the SessionStart
# hook builds that environment; type-check with
~/.cache/porosity-fe-lint/bin/python -m mypy porosity_fe porosity_fe_analysis.py

# Streamlit web app (requires the `web` extra)
pip install -e ".[web]"
streamlit run app.py                          # http://localhost:8501

# Batch analysis CLI (entry points from pyproject.toml [project.scripts])
porosity-analyze                              # sweep 5 Vp × 6 configs, JSON (--plots adds PNGs)
porosity-analyze --vp 0.02 --layup "[0/45/-45/90]_2s" --fe compression \
    --required-knockdown 0.9                  # laminate, FE solve, allowable porosity
validate_porosity --help                      # run vs. bundled validation datasets

# Standalone CLI executable (PyInstaller)
python -m PyInstaller ValidatePorosity.spec --noconfirm --clean

# Docs (Sphinx)
cd docs && make html                          # output under docs/_build/html

# Bit-identity fingerprint of the FE results (132 production cases; run
# both sides with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, see the script)
python scripts/fingerprint.py <repo_root> out.json [--quick]
python scripts/fingerprint.py --compare base.json out.json

# The numeric FE regression gate CI runs (job `fe_fingerprint`, 30 cases,
# rtol 1e-9). A PR that changes FE results on purpose regenerates the
# baseline single-threaded and says why in the CHANGELOG:
python scripts/fingerprint.py --check scripts/fingerprint_baseline.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/fingerprint.py --write-baseline scripts/fingerprint_baseline.json

# The numbers the documentation quotes, recomputed and compared with the
# sentences they stand in (job `doc_numbers`; about a quarter of an hour on one
# core). Run it after any change that moves a result, a default or a dataset:
OMP_NUM_THREADS=1 python scripts/doc_numbers.py --jobs 4 [--quick] [--page fe.md]
```

## Architecture

### Package layout (post #119 split)

The implementation lives in the `porosity_fe/` package. The top-level
`porosity_fe_analysis.py` is a short **compatibility shim** that re-exports
everything from `porosity_fe` so legacy `from porosity_fe_analysis import X`
callers keep working. **New code should import from `porosity_fe` directly**;
do not add new symbols to `porosity_fe_analysis.py`.

The package re-exports its full public API from `porosity_fe/__init__.py` — the
`__all__` list there is the authoritative public surface and what the Sphinx
API page documents. Adding a public symbol means adding it both to its
module and to `__init__.py` (re-export + `__all__` entry).

### Established and research methods

`porosity_fe/methods/` (`METHODS`, `Method`) is the one list of what the package
does, in two sections by evidence; the rule is in its docstring. A new method,
option or panel goes into `established.py` or `research.py` (research unless its
effect of porosity has been compared with tests on porous laminates, beats
assuming that voids do nothing and accounts for most of the measured loss), with a
section of the same title in `docs/established.md` or `docs/research.md` and a
line in the README's feature list; `tests/test_methods.py` checks all of it. The
app places a results panel in the Results or the Research tab, and the CLI marks
an option group `[research]`, from the list: never decide it at the call site.

### Porosity degradation of the stiffness

`porosity_degradation=` has four values (`homogenization.POROSITY_DEGRADATIONS`):
`'long_voids'` (the default by the owner's decision of 2026-12-31: long voids along the fibres in a
ply that is one material across them, a closed form in `Vp` and the width over height `a2/a3`
alone, `_long_void_factors`), `'diluted'` (voids in the resin, `V_f (1 - Vp)`), both of which thicken the
ply, so thicknesses and moduli are the porous laminate's own, `'isotropic'`
(the default before 1.3.0: voids replace resin, `V_f` stays) and `'directional'` (flat
voids, uncalibrated). Without a void shape (`PorosityField(void_shape=None)`, `void_shape_radii is
None`) each rule takes the one it was checked with (`_DEFAULT_VOID_SHAPES`: `'flat'`, 3 to 1, for the
default, a sphere for the others), so one keyword gives the numbers of an older default: pass
`None` on, never a sphere. The 3 is a judgement, not a fit. A result or scenario that records none used `'isotropic'`
(`_types._UNRECORDED_POROSITY_DEGRADATION`): never read it as the default, and record the rule, the
strength rule and the given shape on every new result (`recorded_void_shape`; `tests/test_result_records.py`). In `'diluted'` the matrix takes the ply's `Vp`, not
the resin's `Vp / (1 - V_f)`: a cell with every fibre meshed
(`tests/test_void_dilution.py`) says the latter overshoots. Branch on
`== 'directional'`, never on `!= 'isotropic'`.

### Documented numbers

A page quotes what today's defaults give; a table about an older option names the option right there. When a
number moves, correct it and reread the conclusion around it. The cases of `scripts/doc_number_cases/`
(one file per page; `datasets.py` for the errors against the validation datasets, on every page) hold the
sentence or table row with `{}` for each computed number, so rewording a quoted sentence means rewording its case.
A new porous number on a page gets a case. Docstring examples run in `tests/test_docstrings.py`.

### Two solver paths, one mesh

Both solvers consume the same `PorosityField` + `CompositeMesh` + `MaterialProperties`
triple but apply degradation differently. **They are designed to give
different numerical answers for the same inputs**, not the same answer:

- `EmpiricalSolver` (`porosity_fe/empirical.py`) — closed-form
  knockdown applied **once at the laminate level** using the
  specimen-average `Vp`. The distribution shape (`uniform` vs `clustered`
  vs `interface`) has **no effect** here because all are renormalized to
  the same mean. Layup enters through `_layup_scales(material, ply_angles)`
  in `porosity_fe/empirical.py` (read per mode by
  `EmpiricalSolver._layup_scale(mode)`; the CLT energy partition is in
  `porosity_fe/_layup.py`, IMPROVEMENT_PLAN 2.7): `shear` / `ilss` /
  `transverse_tension` are layup-independent, and `tension` /
  `compression` scale by `max(1, CLT-energy blend / alpha_QI)`, so QI
  layups are unchanged and a scale above 1 is flagged as unvalidated. The
  old `f_md` / `F_MD_*` constants are deprecated and drive nothing.
- `FESolver` (`porosity_fe/fe/solver.py`) — builds a hex mesh of
  incompatible-mode bricks (`formulation='hex8i'`, the default; plain
  `'hex8'` stays selectable), eliminates the Dirichlet BCs exactly, and
  applies the stiffness degradation (`porosity_degradation=`, above) **per element**
  on the local `Vp(x, y, z)`. Assembly and stress recovery
  run on batched per-element arrays (`porosity_fe/fe/batch.py`), not
  per-element `Hex8Element` objects (kept as the public reference
  implementation and tested for agreement); the assembled `K` and its LU
  factorization are cached on the assembler / solver and reused across
  solves until the mesh, material or porosity change. Every factorization
  is estimated first and refused over `FESolver(max_memory_gb=)` (default
  80 % of RAM or of a container's cgroup limit; `fe/_memory.py`, the model
  `refinement_study` plans with),
  and the knockdown's pristine reference follows `solver`, so `'cg'`
  factorizes nothing. Each ply strength follows the calibrated Judd-Wright
  law of its mode at the element's `Vp` (`strength_degradation='empirical'`,
  the default by the owner's decision of 2026-12-22;
  `EMPIRICAL_STRENGTH_MODES`; `Z_t` and `S_13` take their own mode's
  coefficient even when a stand-in fills them). `'stiffness'` (constructor,
  or `solve()` for one call) is the uncalibrated heuristic
  `strength ~ sqrt(stiffness_retention)` it replaced (`degraded_strengths` in
  `fe/failure.py`), and the only rule under which
  `porosity_degradation='directional'` touches the strengths. Only the failure
  quantities read the rule, so no cache is keyed on it. A result or scenario
  that records no rule used `'stiffness'`
  (`_types._UNRECORDED_STRENGTH_DEGRADATION`): never read it as the default.
  Which void content the strengths read is `strength_porosity=`: `'element'` (default) or `'ply'`
  (`failure.ply_porosity`, the mean through the ply, passed down as `strength_Vp`); a new failure
  evaluation takes `failure.strength_porosity_of(mesh, ...)`, and the stiffness never does.
  `failure_criterion='larc04'` (`fe/larc.py`, NASA/TM-2005-213530, linear
  shear) takes fibre compression as kinking: `phi_0`, the friction
  coefficients and `g` are the *pristine* ply's (`larc04_constants`),
  `S_12` and `G_12` the element's, and the degraded `X_c` must not enter
  (tests pin that, the reports' published numbers and Fig. 12(a)). Its load
  factor is searched numerically; `_element_load_factors(minimum_only=True)`
  prunes for callers that need only the first failure.
  The FE path **does** pick up distribution-shape differences. `solver.py` holds only the
  orchestration; the steps live in private `fe/` modules: `_load_cases`
  (loading modes, checks, BC dispatch), `_constrained_solve` (elimination,
  LU cache, CG), `_knockdown` (pristine reference, solved before the
  porous model so one factorization is alive at a time), `_thermal`
  (unit-`delta_T` solve, factorization freed once cached), `_postprocess`
  (recovery, failure metrics); `FieldResults` is in `fe/results.py`.

When changing one solver, check whether the matching behavior in the
other is intentional or needs to move in lockstep — they're independent
implementations of the same physical claim.

### Delamination and fracture mechanics (FE only)

Porosity is smeared into the stiffness; a delamination is an explicit
crack. `Delamination` (`porosity_fe/delamination.py`) is a strip,
rectangle or ellipse at interface `k` (between plies `k` and `k + 1`).
`CompositeMesh(..., delaminations=...)` duplicates that interface's node
plane, appending the duplicates after the `n_structured_nodes` structured
nodes, and ties every pair outside the delamination (`bonded_ties`,
exact master-slave elimination in `_ConstraintReduction`; a tied
duplicate is never prescribed). Structured helpers must slice
`[:n_structured_nodes]`. Every pair bonded gives the plain mesh's solution
to round-off, and the pristine reference always has every pair bonded.
On top of the solve:
- `fe/_contact.py`: frictionless crack-face contact, a primal-dual active
  set that changes only the ties (one extra LU cache entry).
- `fe/vcct.py` / `fe/_fracture.py`: VCCT energy release rates at the
  front (only the mode I product is clipped at zero; the shear products
  keep their sign), the Benzeggagh-Kenane toughness with Reeder's mode III
  term, and the critical load factor `lambda_c` (quadratic with a thermal
  prestress). The toughness at each front node is knocked down by the local
  porosity (`porosity_fe/toughness.py`, `ToughnessKnockdown`); the default
  exponential law has **uncalibrated placeholder** coefficients and every
  result it changes carries `toughness_uncalibrated = True`.
- `fe/interlaminar.py`: interface traction recovery and the stress-based
  Brewer-Lagace / Ye onset criteria (post-processing only);
  `porosity_fe/edge_delamination.py`: O'Brien's free-edge G (lamination
  theory).
- `porosity_fe/fracture_specimens.py` and `CompositeMesh.for_dcb` /
  `for_enf` / `for_mmb` with the `'dcb'` / `'enf'` / `'mmb'` loadings:
  the fracture specimens, verified against Krueger's NASA benchmarks in
  `tests/test_fracture_specimens.py` (the slow ones behind
  `POROSITY_FE_FRACTURE_BENCH=1`).

The empirical path has no delamination. The linear VCCT load factor is
growth *onset*, with no buckling in it. `fe/growth.py`
(`delamination_growth`, `fatigue_delamination_growth`, `GrowthResult`,
`ParisLaw`; `FESolver` methods of the same names) grows the crack by node
release: it releases the governing front pairs into
`CompositeMesh.released_pairs` (delaminated on top of the delaminations,
changing only the ties; the pristine reference and
`decomposition._without_delamination` clear them), re-solves, and puts the
mesh back at the end. No cohesive zone, no R-curve, and no Paris
coefficients ship. `fe/buckling.py` (`FESolver.buckling`, `linear_buckling`) is a separate
linear eigen-buckling analysis of the compression or shear coupon: the
geometric stiffness of the prebuckling Gauss-point stress, on the load
case's supports and the bonded ties (no contact; `interpenetration` flags a
mode whose delamination faces would close), reusing the cached
factorization.
`DELAMINATION_PLAN.md` holds the plan, its status and the open decisions.

### Porosity field sampling

`PorosityField` is a through-thickness profile (`_distributed_porosity(z)`)
plus discrete voids, with an optional in-plane `PorosityMap`
(`in_plane_map=`, `PorosityField.from_map`; `porosity_fe/porosity_map.py`). A measured
profile (`profile=`, `PorosityField.from_profile`) replaces the named one (`distribution` is then
`'profile'`, which the constructor does not accept by name).
Sample the distributed part with `_distributed(x, y, z)`, which applies the
map over its mean and equals the profile without one: `CompositeMesh.
_sample_porosity` and `EmpiricalSolver._local_vp_peak` do. `Vp` is the
specimen average, the map's area mean with `from_map`. Discrete voids enter the
mesh by the volume they fill (`CompositeMesh._add_discrete_voids`,
`mesh._void_fractions`: void elements from half filled, the nodes the
volume-weighted share of the elements around them): never test a void at points.

### Random porosity fields and FE uncertainty

`PorosityMap.random` / `PorosityField.random` draw a seeded lognormal random
field of in-plane void content, separable (`A_x Z A_y^T`), keeping the average
by default; `PorosityField(seed=)` is the seed of that map and the constructor
stays RNG-free. `porosity_fe/fe_uncertainty.py` (`fe_porosity_uncertainty`,
`FEUncertainty`, format `porosity-fe.fe-uq`) runs one FE solve per draw on the
coupon's in-plane load cases; the map seeds derive from the study's seed
(`SeedSequence.spawn`). `porosity_fe/sensitivity.py` (`sensitivity_ranking`)
ranks inputs by Spearman and SRRC on ranks; `propagate_uncertainty` carries it
under `sensitivity` with the draws' inputs in `samples['inputs']`. The random
field's CoV and correlation length have no defaults anywhere.

### Open-hole coupons

`porosity_fe/open_hole.py`: `CompositeMesh.for_open_hole` returns an
`OpenHoleMesh` (a `CompositeMesh` subclass) whose in-plane mesh is mapped
around the hole (`in_plane_nodes`, `in_plane_quads`, extruded layer-major), so
node / element ids are not the grid's: never index it as `(nx+1)(ny+1)` layers
(`nx`, `ny` are the edge element counts, for the lateral margins). Code that
needs the grid refuses it (`interlaminar._grid`, `viz._require_grid`,
`mid_y_section_indices`, delaminations). `open_hole_analysis` reads the
laminate-average net-section stress; the Lekhnitskii-Tan reference uses the
pristine laminate's CLT constants (`homogenization._clt_abd_full`).

### Combined in-plane loading and failure envelopes

`porosity_fe/fe/in_plane.py` (`FESolver.in_plane`, `in_plane_response`,
`InPlaneResponse`, `FailureEnvelope`, format `porosity-fe.failure-envelope`)
is a separate analysis that never goes through `solve`: all four lateral
faces follow a laminate strain (`BoundaryHandler.in_plane_bcs`, the same
constrained DOF set as `shear_bcs`, so they share a factorization), three
unit solves (and three of `_knockdown._pristine_mesh`, solved first on a
local cache so one factorization is alive at a time), and everything after
is superposition. `A = U K U^T / (L_x L_y)`. With porosity that does not
vary in the plane it is lamination theory, which the tests check to 1e-10;
keep that check when touching it. Envelope directions are spaced along the
pristine outline (never assume evenly spaced angles), the uniaxial four
always included. It refuses a delaminated mesh. With `delta_T` the residual
state (`thermal_state`) is the laminate's held flat and free of resultants, not
the free-standing one of `_thermal.unit_solution`.

### Progressive failure

`porosity_fe/fe/progressive.py` (`FESolver.progressive_failure`,
`ultimate_envelope`, format `porosity-fe.progressive-failure`) is ply discount
as a sequentially linear loop on its own `GlobalAssembler`, whose
`_ply_retention` (`(n_elem, 6)` fractions of the ply moduli, in the state key)
is the only thing that changes between steps; the caller's solver and caches
are untouched. `resultants=` is the gripped in-plane path: `_column` replaces
a mesh whose porosity does not vary in the plane by one column of elements
(exact), and `tests/test_progressive.py` checks every step against an
independent lamination-theory calculation, which must stay. `loading=` is the
coupon with free edges, where the answer depends on `PlyDiscount` and on the
element size. The stresses a failed mode carried are left out of the criterion
(`_LOST`); Hashin's `shear` slot is not a mode, and a fibre mode driven by
shear counts as matrix failure (`_FIBER_SHARE`). The discount fractions and
the criterion default (`max_stress`) rest on published work, not on a fit:
do not tune them to the datasets. `matrix_cracking='density'`
(`fe/ply_cracking.py`, opt-in) replaces the matrix fraction by crack levels
(`PlyCracks`, `_Damage.level`): the fraction kept depends on the strain over
the one at first cracking alone, and the stress-transfer constant only on the
reported density. The criterion then sees the stress midway between cracks
(`_DamagedModel.carried`), never the average; crushed plies, plies split from
the next and blocks without a neighbour of another angle still take the
discount. The default path must stay bit-identical to ply discount.
`fiber_fracture_energy=` (`fe/fiber_fracture.py`, open-hole meshes and
`max_stress` only) softens the fibres of one band of elements across the net
section (`FiberBand`, `_Damage.fiber`; the two columns of a pair share their
level) and lets no other fibres break: without the band the 0 degree softening
spreads and nothing converges. The staircase's peaks must lie on the law (an
energy-averaged step hardens on fine meshes) and the band reads the element
mean of the fibre stress. The energy has no default. The published open-hole
strengths are behind `POROSITY_FE_NOTCH_BENCH=1` (`tests/test_fiber_fracture.py`).
With `delta_T` the residual stress is solved again for every damage state and is
the prestress of the load factors; the strain reached is compared in total strain
(`released_strain` is what failed plies let go of), and
`tests/test_thermal_failure.py` checks every step against lamination theory.

### In-situ strengths

`porosity_fe/in_situ.py` (`in_situ_stack`, `in_situ_strengths`) sets
`sigma_2t_in_situ` / `tau_12_in_situ` of the plies of a `PlyStack`. Read `Y_t` and
`S_12` through `fe.failure.degraded_strengths` (or `_in_plane_matrix_strengths`),
never `material.sigma_2t`; the ply's own `sigma_2t` and `tau_12` stay the
stand-ins of `Z_t` and `S_13` and the source of the LaRC04 constants. There is no
default toughness and no default shear non-linearity.

### Hybrid laminates

`porosity_fe/ply_stack.py`: a `PlyStack` (per-ply material and thickness,
bottom to top) stands in for the material of `PorosityField`, `CompositeMesh`
and `FESolver`; the angles stay `ply_angles=`. Those keep `.material` as the
stack's `reference` (the first ply's material with the stack's `n_plies` and
mean `t_ply`) and add `.ply_stack`; read only the ply count and thickness from
`reference`. Every per-ply property comes from `stack.materials` through
`mesh.elem_material_ids` (`ply_stack.element_materials`): the batch keys its
stiffness table on the material too, failure runs each material's elements
with the others skipped (`failure._material_groups`), the thermal CTE is per
material, and a mixed interface takes the weaker side (VCCT
`_stack_load_factors`, onset `_stack_onset`). The node layers follow the
plies (`CompositeMesh._layer_z`, uniform `linspace` for one material, so a
plain mesh is unchanged), and an element layer spanning two materials is
refused. The empirical solver refuses a hybrid and weights a one-material
stack by thickness. New per-ply readers must go through the stack, never
`reference`.

### Material cards

`porosity_fe/material_cards.py` writes the degraded ply for another solver
(`material_cards`, `write_material_cards`; CLI `--material-cards`, the
app's Export tab). `degraded_ply` reads the constants from
`_degraded_composite_stiffness` and the strengths from
`fe.failure.degraded_strengths`, so the cards follow the FE path; a change
to either moves them. They take the laminate of `in_situ_stack` (one material per
strength, named on the card) and refuse any other mix of materials. Abaqus takes compressive limits as negative numbers
and the normalized `f*`; Nastran positive limits and the dimensional `F12`,
and `MAT9` orders the shears `xy, yz, zx` (`_NASTRAN_VOIGT`).

### `Vp` is always a fraction, never a percent

`PorosityField.__init__` enforces `Vp ∈ [0, 1]` and emits a percent-vs-fraction
hint when the value looks like a percent (`Vp ≥ 1.001`). Any new API that
accepts porosity input must keep that convention; plotting may multiply by
100 for display only. The only percent inputs, each labelled as such, are the
Streamlit "Void content Vp (%)" field, the CLI's `--vp-pct`, and
`reporting.recommend_disposition(Vp_percent, ...)` with its companions `disposition_loads`,
`parse_readings` and `meta["readings"]` of `build_ncr_record` (NCR convention). See "Inputs and Conventions" in README.md for the
full table.

### Ply-angle resolution

`ply_angles` is a single string sentinel (`'QI'` / `'UD'`) or an explicit
list, resolved through `porosity_fe._ply_angles._resolve_ply_angles`.
`EmpiricalSolver`, `CompositeMesh`, and `FESolver` all funnel through this
helper to avoid divergent defaults (the bug #44 item 2 fixed). Don't
re-implement sentinel handling at a call site. The layup is the mesh's: `FESolver` refuses another
one (`CompositeMesh._check_same_layup`; its default `'QI'` is not checked).

### Sweep orchestration

`porosity_fe/pipeline.py` owns the multi-config sweep. `_analyze_one` is
the parallel worker invoked by `compare_configurations` (which takes the
laminate as `ply_angles=` / `t_ply=`; the default laminate adds nothing to
the worker's task tuple); `_DEFAULT_MESH_RES
= (30, 10, None)` is the single source of truth for production mesh size:
`nz = None` means one element layer per ply, capped at `_DEFAULT_NZ_MAX`
(48, the `nz_max` of `build_empirical_pipeline`), resolved by
`_default_mesh_resolution(n_plies, ply_angles)`, which the pipeline, the
app and `refinement_study` all call (never read the tuple directly). Above
the cap it takes the largest `nz` whose element layers each cover plies of
one angle (the rule of `CompositeMesh.layup_discrepancies`), else the cap
with a warning.
`build_empirical_pipeline` is the canonical factory used by examples,
tests, and the UQ helper — when changing mesh defaults or ply-angle
handling, change it here, not at the call sites.

### Validation database

`validation/datasets/*.json` holds 40 experimental datasets (32
strength and modulus, plus 8 interlaminar-toughness ones,
`hakim_2017`, `agius_fox_2015`, `olivier_2007`, `asp_brandt_1997`,
`russell_street_1982`, `vorobyev_2020`, `carraro_2015_0deg` and
`carraro_2015_45deg`, whose MAE is reported apart from the strength
headline), schema-validated against
`validation/schemas/validation_dataset_schema.json`. Every dataset has a
fixed letter (`validation/dataset_register.json`, listed in `validation/DATASETS.md`): use the letter
whenever you report on a dataset, give a new one the next letter, and never reuse one (a dataset that leaves
keeps its entry as `'removed'`, and a paper studied but not entered is `'held back'`). The datasets are
tracked in the repository (it is where they are backed up), and CI runs
the validation tests against them. The PyInstaller spec bundles them into
the CLI executable so end users get an offline-runnable validator. `validate_porosity_cli.py` calls
`validation/validate_all.py` to run every dataset through the empirical
pipeline and emit `validation_master_report.png` + `validation_detail_report.md`,
and the parity figures `validation_parity_*.png` (`generate_parity_plots`:
predicted against measured per property; each result entry's `baseline` mask
marks the normalization anchors the MAE and the figures leave out; the README
copy in `screenshots/` is rendered at `savefig.dpi` 110).
The headline (10.72 %) counts every point; `summarize_mae_by_range` splits it at the
5 % voids the laws are calibrated to (7.30 % within, 17.77 % beyond), and
`study_coefficients` fits each study's own Judd-Wright `alpha`; its `cov` is
`Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV` (`propagate_uncertainty(coef_cov='studies')`, the default of
`--uq` and the app, not of the function, where nothing scatters unless named),
which a new dataset moves (`tests/test_study_coefficients.py`). New data never refits
the coefficients: that is the owner's decision. Those of tension and compression were fitted to an old file for E whose points are not in its
paper; those of in-plane shear and transverse tension are the highest checked study's (6.0 and 6.6,
owner's decision of 2026-12-30), and interlaminar tension (`sigma_3t`, FE only) has its own
(`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`): see `docs/theory/empirical.md`. Of one import (May 2026) two files are still
not checked (H, W), and ten of the eleven that
were compared did not: enter a dataset only from the paper's own tables or
figures, with how each value was read in `data_source` and how the voids were made in `void_origin`
(`coefficients_by_void_origin` groups the studies by it).
`validate_porosity --fe` (`run_all_datasets_fe`) also runs the FE solver
against the strength and modulus datasets, one analysis per data point, and
reports its MAE apart from the headline: 6.58 % on the moduli and 12.40 % on
the strengths (which take the empirical coefficients). A coupon strength is the ultimate load by default
(progressive failure, maximum stress), as the tests measure it; the short beam has only its first-ply failure
(Tsai-Wu). `--fe-first-ply` (`ultimate=False`) compares first-ply loads, 13.04 %: quote that number for the
established FE coupon solve, since progressive failure is a research method. Each entry records its `quantity` and criterion.
`--fe-strength stiffness` runs the old heuristic (21.37 %, 21.16 % at the first ply). The full-database numbers are pinned by tests behind
`POROSITY_FE_VALIDATION=1` (about a minute each).

### Streamlit app bootstrap

The app lives in the `porosity_app/` package (#224): `config` (sidebar
keys, defaults, cache key, labels), `scenario` (saved scenarios and the
custom-material state), `runners` (`run_analysis`, the FE solve, the
cached wrappers), `summaries` (result tables), `convergence`, `plots`,
`sections` (which tab a panel is in, from `porosity_fe.METHODS`), `sidebar`,
`tabs/` (one module per tab plus `common`; the panels of the Results and the
Research tab are all in `tabs/results.py`, `_PANELS`) and `render` (`_render`). A module imports only modules of a lower layer, in that
order (`tests/test_app_package.py`). `app.py` is the entry point
(`streamlit run app.py`): it calls `matplotlib.use("Agg")` and adjusts
`sys.path` **before** importing `porosity_fe` and `porosity_app` — this is
why `pyproject.toml` adds `E402` / `I001` to
`[tool.ruff.lint.per-file-ignores]` for `app.py`; don't reorder those
imports. A sidebar input a scenario restores is keyed and takes its
default from `_seed(key, default)`, never `value=`, and is listed in
`scenario.SCENARIO_INPUTS` with its bounds. The void shape follows the stiffness rule until the user
chooses one (`sidebar._follow_void_shape`). Full-width widgets take `**STRETCH`. The material of a config is
`config._cfg_material(cfg)` (a custom material's fields in
`cfg["material"]`, else the preset; never index `MATERIALS` with
`material_name` in the app) and its plate `config._cfg_plate(cfg)`; both
stay out of the cache key at their defaults, and `_key_to_config` inverts
the key. `app.py` re-exports every `porosity_app` name, so `app.X` keeps working;
new code imports from `porosity_app`, and a monkeypatch targets the module
that looks the name up (`porosity_app.runners.FESolver`, not `app.FESolver`,
which patches nothing). The app tests skip in the core CI matrix (no
Streamlit there) and run in the `streamlit_smoke` job.

### Test conftest layout

Tests import `porosity_fe`, `app`, `validate_porosity_cli`, and
`validation` from the installed package, so run them after
`pip install -e ".[dev]"` (CI does the same; there is no repo-root
`sys.path` shim). `tests/conftest.py` adds the `_restore_porosity_logger`
autouse fixture that undoes `_configure_cli_logging`'s
`propagate = False` between tests — required because alphabetical
collection puts `test_cli.py` first.

## Units and conventions

- **Stiffnesses and strengths: MPa. Thicknesses: mm. Energy release
  rates and toughness: N/mm (= kJ/m²).** Documented at the
  API surface; look for the `Notes` block on
  `MaterialProperties.get_stiffness_matrix`, `Hex8Element.B_matrix`,
  `FieldResults`, and `EmpiricalSolver.apply_loading` for Voigt order,
  engineering vs. tensor strain, and compression-sign conventions.
- **Tsai-Wu `F_12`**: default is Tsai's `F_12 = -0.5·√(F_11·F_22)`; users
  can override via `MaterialProperties(tsai_wu_F12=...)` (must be in
  `[-0.5, 0]`: with `F_13` mirroring `F_12` and `F*_23 = -0.5`, lower
  values open the 3-D envelope).
- **Interlaminar strengths**: optional `sigma_3t` (`Z_t`) and `tau_13`
  (`S_13`); when `None` every criterion keeps its stand-in (`sigma_2t`;
  `tau_12` in Tsai-Wu and maximum stress, `tau_ilss` in Hashin), so the
  default results do not change.
- **Calibration scope**: empirical coefficients are validated to
  `Vp ≲ 0.05`; flag extrapolations explicitly.
- **Fatigue**: the default `FatigueModel` ignores `R` (and warns); the
  opt-in `mean_stress='goodman'` and `porosity_slope=` options reach the
  solver only through `EmpiricalSolver(fatigue_model=...)`. `R=` may be a
  mapping of mode to `R` (`empirical.StressRatio`): under Goodman,
  tension-type modes take `0 <= R <= 1` and compression `R >= 1`.

## CI matrix

`.github/workflows/tests.yml` runs five jobs: `lint` (ruff + mypy on
Python 3.12 with `numpy<2`), `test` (pytest on `{ubuntu, macos, windows}` ×
`{3.11, 3.12, 3.13, 3.14}` against an editable install; the ubuntu/3.12
cell also measures statement and branch coverage with a 95 % floor
(`--cov-fail-under`), uploads `coverage.xml` as an artifact, and
runs the production-mesh FE timing guard via `POROSITY_FE_BENCHMARK=1`
and the FE validation headline via `POROSITY_FE_VALIDATION=1`),
`fe_fingerprint` (the FE regression gate of `scripts/fingerprint.py` on
ubuntu/3.12, single threaded, on the numpy / scipy recorded in the
baseline, run on the runner's BLAS kernel and again on Sandybridge's; see
Commands; a case whose fields are round-off by physics names them in
`_CASE_OPTIONS`), `doc_numbers` (every case of `scripts/doc_numbers.py`; the quick ones also run in
the test matrix), and `streamlit_smoke` (decoupled
single-OS/Python job: the `app` import and the app tests, which the core
matrix skips without Streamlit — Streamlit wheel availability on a new
Python can't be allowed to drop the whole library matrix red, see issue
#157). The floor is Python 3.11 (`requires-python`, ruff `target-version`,
mypy `python_version`; 3.10 reached end of life in October 2026, #216).
`security.yml` runs `pip-audit` weekly, and Dependabot proposes action and
pip updates (`.github/dependabot.yml`). Match the matrix when adding
version-sensitive code.

## Adding materials and empirical coefficients

- **New material preset**: add a `MaterialProperties(...)` entry to the
  `MATERIALS` dict in `porosity_fe/materials.py`. All orthotropic
  constants are required — there are no defaults. Both the FE
  micromechanics path and the empirical path read from the same dataclass,
  so populate constituent fields (`matrix_modulus`, `fiber_volume_fraction`,
  etc.) even if you only plan to exercise the empirical solver. The CTEs,
  the interlaminar strengths and the toughness (`G_Ic`, `G_IIc`,
  `G_IIIc`, `bk_eta`) are optional and default to `None`; set them only
  from a cited source.
- **New empirical correlation**: register the law function in
  `_KNOCKDOWN_LAWS` (`porosity_fe/empirical.py`), the one place every
  solver path looks strength laws up (the empirical toughness modes
  `mode_I_toughness` / `mode_II_toughness` take `ToughnessKnockdown` from
  `porosity_fe/toughness.py` instead); add its QI table to `Calibration`, its name to
  `KnockdownModel`, and a `local_sensitivities` branch. Take `Vp` as a
  fraction in `[0, 1]`, return `KD ∈ (0, 1]`. Document the calibration
  set, the regression form (`ln(KD)` vs `Vp` for Judd-Wright,
  `ln(KD)` vs `ln(1-Vp)` for power law), and the validity bound. Custom
  per-mode overrides go through the keyword-only `judd_wright_alpha=` /
  `power_law_n=` / `linear_beta=` constructor args, which layer on top of
  the QI defaults with the same layup scaling.
