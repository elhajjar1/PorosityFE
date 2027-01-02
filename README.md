# PorosityFE

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://github.com/elhajjar1/PorosityFE/actions/workflows/tests.yml/badge.svg)](https://github.com/elhajjar1/PorosityFE/actions/workflows/tests.yml)
[![Build Executables](https://github.com/elhajjar1/PorosityFE/actions/workflows/build-executables.yml/badge.svg)](https://github.com/elhajjar1/PorosityFE/actions/workflows/build-executables.yml)
[![Release](https://img.shields.io/github/v/release/elhajjar1/PorosityFE?include_prereleases)](https://github.com/elhajjar1/PorosityFE/releases)

A Streamlit web app and Python library for predicting how porosity defects degrade the strength and stiffness of fiber-reinforced composite laminates.

## Why This Tool?

Manufacturing defects like porosity are inevitable in composite structures. Engineers need to quantify how much strength is lost for a given porosity level, void morphology, and loading mode. PorosityFE provides:

- **Fast empirical screening** using calibrated Judd-Wright and power-law models
- **3D finite element analysis** with the ply stiffness degraded by the voids at each element
- **Layup-aware predictions** that account for how ply orientation affects porosity sensitivity
- **Interactive web app** for rapid parametric studies without writing code

![Empirical Knockdown Curves](screenshots/knockdown_curves.png)

## Features

Every method is in one of two sections, by what its answer rests on. `porosity-analyze --list-methods` prints them with the evidence for each, the documentation has a page for each section, and the web app keeps the research results in a tab of their own.

### Established

Compared with tests on porous laminates and closer to them than assuming that voids do nothing, or standard theory that assumes nothing further about voids and is checked against exact solutions or published benchmarks.

- **Empirical strength knockdowns**: Judd-Wright (exponential), power-law and linear laws for compression, tension, shear, ILSS and transverse tension, calibrated up to 5 % voids (`EmpiricalSolver`)
- **Ply and laminate stiffness**: the porous ply, thicker and softened by long flat voids of a width-to-height ratio you can set, and the laminate by lamination theory (`compute_degraded_clt_moduli`)
- **FE coupon solve and first-ply failure**: a 3-D solve of the tension, compression or shear coupon with every element at its own void content, and its first-ply-failure load by Tsai-Wu, Hashin or maximum stress (`FESolver`, `--fe`)
- **Short-beam shear specimen**: the interlaminar shear test of ASTM D2344 (`CompositeMesh.for_ilss`, `short_beam_shear`, `--fe ilss`)
- **Allowable porosity**: the largest void content that still retains a required strength, per mode and law, with the governing one in the NCR summary (`--required-knockdown`)
- **Coefficients fitted to your own data**: `alpha`, `n` or `beta` from your own strength-porosity data, with their uncertainty (`fit_knockdown`)
- **Thermal residual stress**: the stress a temperature change leaves in the laminate, alone or under a load (`FESolver.solve('thermal', delta_T=...)`, `--delta-t`)
- **Combined in-plane loading**: the stiffness and the ply stresses under any combination of N_x, N_y and N_xy, from three solves (`FESolver.in_plane`)
- **Open-hole stress concentration**: the ASTM D5766 / D6484 coupon meshed around its hole, against Lekhnitskii's orthotropic plate (`CompositeMesh.for_open_hole`, `open_hole_analysis`, `--open-hole`)
- **Energy release rates and fracture specimens**: an explicit delamination with its VCCT energy release rates, and the DCB, ENF and MMB specimens (`Delamination`, `CompositeMesh.for_dcb`)
- **Material cards for another solver**: the porosity-degraded ply as Abaqus keywords or Nastran `MAT8` / `MAT9` entries, one material per ply void content (`material_cards`, `--material-cards`)

### Research

The effect of voids rests on an assumption that no test here checks, or the tests do not bear it out, or the comparison was with void-free laminates only, or the coefficients are placeholders. A research method may be right, but it is not on its own a basis for accepting a part.

- **First-ply-failure envelopes**: the loads at which the first ply of the porous laminate fails under combined loads, beside the pristine one's (`FESolver.failure_envelope`, `--envelope`)
- **Progressive failure and ultimate load**: the load a laminate carries after its first ply has failed, by ply discount from the published NASA method, and the envelope of ultimate loads (`FESolver.progressive_failure`, `FESolver.ultimate_envelope`, `--progressive`)
- **Crack density in progressive failure**: the stiffness a cracked ply keeps, from the density of its cracks instead of a fixed fraction (`matrix_cracking='density'`)
- **Open-hole strength**: the strength of a coupon with a hole, from the measured energy that breaking its fibres takes (`fiber_fracture_energy=`) or from the Whitney-Nuismer factors
- **In-situ strengths**: the higher cracking strength of thin plies held between others, from the ply's toughness (`in_situ_stack`, `--in-situ`)
- **Fibre kinking (LaRC04)**: compressive strength from the kinking of misaligned fibres, so that it follows the porous ply's shear strength (`failure_criterion='larc04'`)
- **Hybrid laminates**: every ply its own material and thickness, carbon with glass face plies for example (`PlyStack`, `--plies`)
- **Flexural modulus and the flexure specimens**: from lamination theory or the three- and four-point specimens of ASTM D7264; most of the loss that tests on porous laminates show is missed (`CompositeMesh.for_flexure`, `--fe flexure_3pt`)
- **Linear buckling**: the buckling load of the compression or shear coupon, lowered by the degraded stiffness where the voids are (`FESolver.buckling`, `--buckling`)
- **Porosity-dependent toughness and the delamination margin**: the load at which a delamination grows when voids lower the toughness; the default law's coefficients are placeholders (`ToughnessKnockdown`, `--delamination`)
- **Delamination growth, static and fatigue**: the crack grown node by node, statically or by a Paris law with your coefficients (`FESolver.delamination_growth`, `--delam-growth`)
- **Interface onset and free-edge delamination**: stress-based onset at the ply interfaces and O'Brien's free-edge energy release rate (`delamination_onset`, `obrien_edge_delamination`)
- **Where the voids are, and their shape**: voids clustered through the thickness, a C-scan or CT grid of void content, seeded random fields of it and the scatter of the FE result over them, and long or flat voids (`PorosityMap`, `fe_porosity_uncertainty`, `--fe-uq`)
- **Discrete voids and their stress concentration**: single ellipsoidal voids placed in the laminate, with their elastic stress concentration (`VoidGeometry`)
- **Uncertainty of the empirical knockdown**: Latin hypercube sampling of the inputs' scatter through the empirical knockdown, and a ranking of which input drives it; the band is still too narrow, though its default takes the scatter between published studies (`propagate_uncertainty`, `--uq`)
- **Fatigue and environment**: screening factors for load cycles, temperature and moisture on top of the porosity knockdown (`FatigueModel`, `--cycles`, `--service-temperature`)
- **Layup scaling above the quasi-isotropic calibration**: how the fibre-dominated knockdowns change away from the quasi-isotropic laminates they were fitted to
- **Directional and stiffness-based degradation options**: void-shape-dependent stiffness by direction, strengths that follow the stiffness, and strengths that read the void content of the whole ply (`porosity_degradation='directional'`, `strength_degradation='stiffness'`, `strength_porosity='ply'`)
- **NCR disposition path**: a suggested use-as-is, repair or reject path from void-content bands that are illustrative, not a standard, for one or several readings across a panel, naming the loads that set it (`reporting.recommend_disposition`, `reporting.disposition_loads`)

### Inputs

- **Porosity**: a void content with a uniform, clustered (midplane, surface, quarter) or interface-concentrated distribution through the thickness, and voids that are flat and long (the default, three times as wide as high), spherical, cylindrical or penny-shaped
- **Materials**: nine presets (T800/epoxy, T700/epoxy, E-glass/epoxy, IM7/8551, T300/934, CF/PEEK, AS4/3501-6, HTA/EHkF420 and IM7/8552), or your own
- **Two solvers**: empirical correlations (fast) and 3-D finite elements (detailed)

## Visualizations

### Porosity Distribution Models
![Porosity Distributions](screenshots/porosity_distributions.png)

### Void Stress Concentration Field
![Void SCF](screenshots/void_scf.png)

A void four times as long along the load as across it, in compression along `x`: the stress at its surface is up to 1.18 times the applied one. Loaded across its length, the same void gives 2.79. The factor is the exact elastic one for a void in the resin; how it dies away from the void is a sketch.

## Installation

### From source (recommended)
```bash
git clone https://github.com/elhajjar1/PorosityFE.git
cd PorosityFE
pip install -e ".[all]"
```

### Dependencies only
```bash
pip install -r requirements.txt              # core (CLI + library)
pip install -r requirements-web.txt          # add Streamlit for the web app
```

`requirements.txt` covers the CLI and Python library only. Streamlit is an
optional `web` extra (see `pyproject.toml`); install it via
`requirements-web.txt` or `pip install -e ".[web]"` if you want to run
`streamlit run app.py`.

### Run tests
The tests import the installed package, so install it first:
```bash
pip install -e ".[dev]"     # or ".[all]" to include the Streamlit app tests
pytest tests/ -v
```

## Usage

### Web app (Streamlit)
```bash
streamlit run app.py
```
Opens a browser UI at http://localhost:8501 with sidebar inputs (material, layup,
porosity, loading mode, FE thermal load, delamination and toughness, mesh) and tabs for the porosity profile, mesh,
knockdown bar chart, FE stress maps, and result downloads (including the FE
field as a `.vtu` file for ParaView).

- **Custom material.** The sidebar's *Custom material* panel downloads the
  selected material as a JSON template and loads an edited one, which joins
  the Material list as `Custom: <name>` (see
  [Defining a custom material](#defining-a-custom-material)).
- **Plate size.** The coupon's length and width are inputs (default 50 x 20
  mm). The FE solve uses them; the empirical knockdowns do not depend on
  them, and the ASTM specimen modes keep their own size. The mesh does not
  follow the plate, so set `nx` and `ny` in Expert mode for a larger one.
- **Saved scenarios.** The *Scenario* panel saves every sidebar input, the
  custom material in use and the headline numbers of the last run to a JSON
  file. Loading it restores the inputs, and the next run's Results tab
  compares the two runs. An input the file holds but this version does not
  accept is listed and skipped.

The empirical knockdowns of compression, tension, shear, ILSS and
transverse tension are always all computed; the loading mode selects the
FE solve. ILSS runs on the ASTM
D2344 short-beam specimen. `flexure_3pt` and `flexure_4pt` are FE only
(ASTM D7264 procedures A and B on the `CompositeMesh.for_flexure`
specimen, span 32 thicknesses, 13 mm wide). They report the FE flexural
modulus next to the lamination-theory (D-matrix) one, which takes the same
stiffness rule and void shape but always spreads the voids uniformly through
the thickness. There is no
empirical flexure knockdown (see [Limitations](#limitations)).

The Mesh and Stress tabs draw the mid-width section of the laminate with
the thickness exaggerated (the z axis label gives the factor). The stress
map uses a diverging scale centred on zero only when the stress changes
sign, and the Stress tab opens on the component that governs the load
case: the interlaminar shear √(τ13² + τ23²) for ILSS, ENF and MMB, σ33
for the DCB, σ22 for thermal only, τ12 for shear, and σ11 otherwise (σ22
when no ply lies within 45° of the load). A component that is zero by
symmetry is drawn as 0, not as its round-off.
The sidebar picks the FE failure criterion (Tsai-Wu, Hashin or maximum
stress), and the Results tab's **FE failure** block gives the domain and
interior failure index, the first-ply-failure load factor and the
governing mode, with each mode's maximum for every criterion but Tsai-Wu.
Below it, "FE porosity degradation" says what the voids do to a ply
(`FESolver(porosity_degradation=...)`). By default they are long, run along the fibres
and thicken it, so enter
the ply thickness of the porous laminate, voids included; "Void width over height"
(3 unless you have measured it) sets how much of the stiffness goes in the plane and how
much through the thickness. The isotropic mapping,
the default before 1.3.0, is for the thickness of a void-free ply. The
uncalibrated directional mapping lets flat (penny) voids weaken the ply more
through its thickness than in its plane. The Stress tab names the mapping of
the solve.

Delamination inputs are opt-in and leave the default run unchanged:

- **Delamination (FE)**: an explicit delamination of the FE mesh, as an NDI
  indication gives it: the interface (between ply k and k + 1 from the
  bottom, 0-based), an ellipse, rectangle or through-width strip, and its
  position and full size in mm on the 50 × 20 mm coupon (or on the ILSS
  or flexure specimen). By default the knockdown is also split into a
  porosity-only and a delamination-only part (two more FE solves).
- **Interlaminar toughness (FE)**: `G_Ic`, `G_IIc`, optionally `G_IIIc`
  (N/mm) and the Benzeggagh-Kenane exponent η. Only the `IM7_8552_epoxy`
  preset carries them (NASA/CR-2011-217305); for another material, without
  them the FE reports the energy release rates only. The
  porosity knockdown of the toughness is the placeholder exponential law
  (uncalibrated), none, or your own `b_I`, `b_II`.
- **Interface delamination onset (Brewer-Lagace)** for any FE solve, with
  the averaging length `x_avg` (one ply thickness by default).
- The loading modes `dcb`, `enf` and `mmb` solve the ASTM D5528, D7905 and
  D6671 fracture specimens for test planning, with the crack length and
  the MMB mode ratio (which sets the lever length) as inputs.

The Research tab's **Defects** block then gives the fracture load factor λ_c
(the multiple of the analysis load at which the delamination starts to
grow), its governing node and mode mixity ψ, the front table (G_I, G_II,
G_III, G_T, ψ, the porosity and the toughness G_c, λ_c at each front node)
with a plot of G_T and ψ along the front, the knockdown decomposition, the
interface onset (largest index, critical interface and location, onset load
factor; free-edge values depend on the mesh and on `x_avg`), and for a
specimen the compliance and the critical load P_c = λ_c · P at mid-width. A
warning shows whenever the toughness knockdown used the uncalibrated
placeholders. The NCR form then offers the indication type
(porosity, delamination or combined) and asks for the required load factor
(see [Inputs and Conventions](#delamination-and-toughness-inputs)). A
delamination gets a fracture assessment (λ_c against that factor, the
margin of safety, the criteria and MRB actions) and **no recommended
disposition path**: the MRB dispositions it. For a combined indication the
recommended path covers the porosity only. The porosity's recommended path
comes from bands of void content and governing knockdown (at most 1 / 2 /
5 % voids with at least 95 / 90 / 80 % of pristine strength retained).
These default bands are **illustrative**, not taken from a cited standard
or specification: the released drawing's porosity allowable governs. An
organisation's own bands go in as a `porosity_fe.reporting.DispositionPolicy`
(`build_ncr_record(result, {"policy": ...})`,
`recommend_disposition(..., policy=...)`); the record, its Markdown / PDF
and the app show the bands used.
The form also takes **several void content readings** across the panel
(`2.1, 2.4, corner: 3.6`, in percent): each gets its own path, and the highest
sets the recommended one. And it takes the **loads the part carries**: the
summary names those that set the path, and asks the MRB to confirm any that
were left out (`meta["readings"]`, `meta["loads"]`,
`porosity_fe.reporting.disposition_loads`).
The Results tab has an optional **Mesh convergence check**: it solves the
analysis again on two or three in-plane refinements of its mesh (the
coupon, or the D2344 or D7264 specimen; `refinement_study`), lists the
element counts, estimated memory and a rough time before running, and then
gives each quantity's verdict. The domain-maximum failure index sits at
free edges, corners and load points and is mesh-dependent; read the
interior values.

The thermal option appears for materials
with lamina CTEs (today `AS4_3501_6_epoxy`). It solves the cure residual
stress alone, or adds it to the mechanical FE case. ΔT is entered in K,
negative for a cool-down, and has no default. The mesh must resolve the
stacking sequence: no element layer may merge plies of different angles
(`nz` a multiple of the ply count always does). The
default `nz` is the layup's ply count (up to 48; a thicker laminate gets
the largest `nz` up to 48 whose element layers each lie within plies of
one angle, or 48 with a warning when no such value exists); when `nz` is
not a multiple of it, the app offers one that is. See [Thermal inputs](#thermal-inputs). See
[`DEPLOYMENT_STREAMLIT.md`](DEPLOYMENT_STREAMLIT.md) for hosting on Streamlit
Community Cloud.

### Command-line analysis
```bash
porosity-analyze
```
Runs the full analysis across 5 porosity levels (1%-8%) and 6 configurations and writes the JSON results; `--plots` adds the PNG figures (off by default, they are slow).

The laminate, the configurations and two further analyses are options:

```bash
porosity-analyze --vp 0.02 --layup "[0/45/-45/90]_2s" --t-ply 0.2 \
    --configs uniform_spherical interface_penny \
    --fe compression --required-knockdown 0.9
```

- `--layup` takes `QI` (default), `UD` or laminate notation, and `--t-ply` the ply thickness in mm (of the porous laminate, voids included); the JSON records the laminate of each entry.
- `--configs` selects among the six named configurations.
- `--void-aspect RATIO` sets the width over the height of the voids for the FE solves and the material cards (3 without it, under the default stiffness rule).
- `--fe LOADING` adds an FE solve per configuration and level (`compression`, `tension`, `shear`, `ilss`, `flexure_3pt`, `flexure_4pt`), written to `porosity_fe_<loading>_<config>_<Vp>.json`.
- `--required-knockdown R` adds the allowable porosity of the laminate (`porosity_allowable.json`): the largest void content at which each strength mode still retains the fraction `R` of its pristine strength.
- `--buckling LOADING` (`compression` or `shear`) adds a linear buckling analysis of each configuration and level on the production coupon, against the void-free laminate (`porosity_buckling_<loading>_<config>_<Vp>.json`: the FE export with a `buckling` block of load factors, critical strain and stress, and the knockdown).
- `--envelope PLANE` (`Nx-Ny`, `Nx-Nxy` or `Ny-Nxy`) adds the first-ply-failure envelope of each configuration and level under combined in-plane loading, beside the void-free laminate's (`porosity_envelope_<plane>_<config>_<Vp>.json`, and a `.png` with `--plots`; `--envelope-directions`, `--envelope-criterion`).
- `--progressive LOAD` (`tension`, `compression`, `shear`, or a plane such as `Nx-Ny`) follows the ply failures after the first one to the ultimate load of each configuration and level, beside the void-free laminate's (`porosity_progressive_<load>_<config>_<Vp>.json`, and a `.png` with `--plots`; `--progressive-criterion`, `--progressive-matrix`, `--progressive-cracking density`).
- `--cycles N` adds the fatigue factor, and `--service-temperature T` / `--moisture M` (with `--tg-dry`, as no preset sets a glass transition) the hygrothermal one: each level writes `porosity_durability_<Vp>.json`, every strength mode and law with the porosity, fatigue and environment factors, and `--required-knockdown` then holds at those conditions. `--mean-stress goodman` with `--stress-ratio` / `--compression-stress-ratio` corrects the S-N curve to other stress ratios, and `--fatigue-porosity-slope K` makes its slope depend on the void content.
- `--open-hole DIAMETER` runs `--fe compression` / `tension` (and `--fe-uq`) on the open-hole coupon (ASTM D5766 / D6484, `--open-hole-width`, default 36 mm): the JSON adds the stress concentration against Lekhnitskii's orthotropic plate and the net-section stress, and `--point-stress-distance D0` the Whitney-Nuismer notched-strength factor. `--fiber-fracture-energy G` (N/mm, measured, no default) adds the strength of the coupon with its hole, in `porosity_open_hole_strength_<load>_<config>_<Vp>.json`.
- `--plies SPEC` gives the FE solve a hybrid laminate, e.g. `--plies "glass_epoxy@0.2,T700_epoxy*6,glass_epoxy@0.2"` (blocks `NAME[*COUNT][@MM]`, bottom ply first; `--layup` gives the angles): the run is then FE only (`--fe` and/or `--fe-uq`), and the JSON adds a `ply_stack` block.
- `--material-cards FORMAT` (`abaqus` or `nastran`) writes the degraded ply properties of each configuration and level as solver material cards (`porosity_cards_<config>_<Vp>.inp` or `.bdf`); `--card-element solid` writes them for solid elements. See [Material cards for another solver](#material-cards-for-another-solver).

An opt-in FE delamination screening of the coupon adds, at each porosity
level, the fracture results and the knockdown split by defect
(`porosity_delamination_<Vp>.json`; three FE solves per level):

```bash
porosity-analyze --vp 0.02 --delamination ellipse:11:25:10:12:8 \
    --toughness 0.212 0.774 2.1
```

`--delam-growth STEPS` grows that delamination by node release and adds a
`delamination_growth` block (the critical load factor against the area
grown); with `--paris C M [THRESHOLD]` and `--fatigue-peak FRACTION` the
growth is fatigue, by a Paris law with your coefficients under a peak that
is that fraction of the static critical load.

### Uncertainty propagation

```bash
porosity-analyze --vp 0.02 0.04 --uq --uq-samples 500 --seed 1
```
`--uq` propagates input scatter through the empirical Judd-Wright knockdown
for every loading mode and writes `porosity_uq_<Vp>.json` with the mean, std
and p5/p50/p95 of the knockdown and failure stress. The sampled inputs are:
- the law's calibration coefficient (`--uq-coef-cov`), usually the dominant
  term. By default it scatters as it does between the published studies (0.45 to
  0.68 by mode), for a laminate you have no tests of. With tests, give the scatter
  of your own fit (`fit_knockdown(...).cov`);
- the measured mean porosity (`--uq-vp-cov`, default 0.10);
- each mode's pristine strength (`--uq-strength-cov`, default 0.05).

The last two CoVs are assumptions; replace them with values from your own
data. The 5 to 95 % band is still too narrow: it holds 54 % of the 196 strengths
measured up to 5 % voids (74 % with the scatter of the strength), each study left out of
the scatter it is compared with. With an assumed 10 % (`--uq-coef-cov 0.10`) it holds
26 % (63 %).
Each result also ranks the scattered inputs by their share of the
scatter (`sensitivity`, Spearman and standardized rank regression), and the
summary line names the input that drives each mode's failure stress. The
web app's Research tab has the same analysis in an **Uncertainty** expander,
with a knockdown histogram and the ranking. From Python:

```python
from porosity_fe import propagate_uncertainty
r = propagate_uncertainty(0.03, 'T800_epoxy', 'compression', coef_cov='studies',
                          vp_cov=0.1, n_samples=1000, method='lhs', seed=0)
print(r['knockdown']['percentiles'])   # {'p5': ..., 'p50': ..., 'p95': ...}
```

In Python nothing scatters unless you name it: `coef_cov` is 0 by default.

The FE path sees where the voids are. `--fe-uq LOADING` solves the coupon
once per draw of a seeded random in-plane map of void content of the same
average (lognormal, `--porosity-cov` from point to point,
`--correlation-length` in mm, both required), and writes
`porosity_fe_uq_<loading>_<config>_<Vp>.json`: the spread of the stiffness
knockdown and the first-ply-failure load factor against the uniform field's,
and which inputs drive them. Rearranging the voids at a fixed average barely
moves the stiffness, but it spreads the failure load:

```python
from porosity_fe import PorosityField, fe_porosity_uncertainty
pf = PorosityField.random(material, 0.03, cov=0.5, correlation_length=5.0, seed=1)
study = fe_porosity_uncertainty(material, 0.03, 'compression', cov=0.5,
                                correlation_length=5.0, n_samples=30, seed=1)
study.statistics('first_ply_failure_load_factor'), study.nominal
study.ranking('first_ply_failure_load_factor').names
```

The delamination load factor λ_c of an FE solve gets its own band from
scatter in the toughness inputs (`G_Ic`, `G_IIc`, `G_IIIc`, `bk_eta` and the
porosity-toughness coefficients `b_I`, `b_II`, `b_III`), re-evaluated on the
front of that one solve. Nothing scatters unless you name it; the theory page
"Uncertainty propagation" lists the few measured CoVs as starting points:

```python
band = result.fracture_load_factor_uncertainty(
    material, covs={'G_Ic': 0.05, 'G_IIc': 0.07}, n_samples=2000,
    method='lhs', seed=0)
print(band.nominal, band.percentiles)  # λ_c and its p5 / p50 / p95
print(band.probability_below(1.5))     # share of draws below 1.5: information, not a disposition
```

### Python library
```python
from porosity_fe import *

# Quick empirical screening
material = MATERIALS['T800_epoxy']
pf = PorosityField(material, 0.05, distribution='interface', void_shape='penny')
mesh = CompositeMesh(pf, material, nx=50, ny=20, nz=24)

solver = EmpiricalSolver(mesh, material)
result = solver.get_failure_load(mode='compression', model='judd_wright')
print(f"Knockdown: {result.knockdown:.3f}")

# Compare all configurations at 3% porosity
results = compare_configurations(0.03, material_name='T800_epoxy')
```

### Defining a custom material

Nine material presets are available in the `MATERIALS` dict (see the
[Features](#features) list). To analyze a system that isn't in the built-in
set, construct a `MaterialProperties` instance directly and pass it through
the analysis pipeline — there is no separate registration step required.

A material can also live in a JSON file, which the app and the CLI read:

```python
from porosity_fe import MATERIALS, save_material_to_json, load_material_from_json

save_material_to_json(MATERIALS['T700_epoxy'], 'my_system.json', name='My system')
# ... edit the values in the file (MPa, mm, fractions) ...
my_material = load_material_from_json('my_system.json')
```

`porosity-analyze --material-file my_system.json` analyses it instead of a
preset, and `compare_configurations(..., material=my_material)` does the
same in Python. `MaterialProperties.to_dict()` / `from_dict()` are the
dict form; `from_dict` names a missing or misspelt field.

```python
from porosity_fe import MaterialProperties, PorosityField, CompositeMesh, EmpiricalSolver

# Define a custom T700 / toughened-epoxy system
my_material = MaterialProperties(
    # Stiffness (MPa)
    E11=140000.0, E22=10500.0, E33=10500.0,
    G12=4900.0,   G13=4900.0,  G23=3700.0,
    nu12=0.30,    nu13=0.30,   nu23=0.42,
    # Strength (MPa)
    sigma_1c=1300.0, sigma_1t=2500.0,
    sigma_2t=70.0,   sigma_2c=210.0,
    tau_12=90.0,     tau_ilss=85.0,
    # Geometry
    t_ply=0.180,  n_plies=24,
    # Constituents (used by the FE solver's micromechanics path)
    matrix_modulus=3400.0,  matrix_poisson=0.36,
    fiber_modulus=240000.0, fiber_volume_fraction=0.60,
)

pf = PorosityField(my_material, void_volume_fraction=0.03, distribution='uniform')
mesh = CompositeMesh(pf, my_material, nx=30, ny=10, nz=24)   # one element layer per ply
solver = EmpiricalSolver(mesh, my_material)
print(solver.get_failure_load(mode='compression', model='judd_wright'))
```

Notes:
- All stiffnesses and strengths are **MPa**; thicknesses are **mm**.
- All `MaterialProperties` fields are required — there are no defaults for
  the engineering constants. Cross-check anisotropy bounds (`ν12 < 0.5`,
  `E11 > E22`, etc.) before running.
- Optional thermal inputs `alpha_1`, `alpha_2`, `alpha_3` (CTEs in **1/K**,
  e.g. `alpha_2=26e-6`, not `26`) and `T_stress_free` (°C) default to
  `None`. The FE thermal / cure residual-stress load case
  (`FESolver.solve('thermal', delta_T=...)`, or `delta_T=` on a mechanical
  mode) needs the CTEs; `delta_T` is always passed explicitly and is not
  derived from `T_stress_free`.
- The default stiffness rule reads the ply's own constants and none of the
  constituents. The older rules (`porosity_degradation='diluted'`, `'isotropic'` and
  `'directional'`) and the stiffness-based strengths use `matrix_modulus`, `matrix_poisson`,
  `fiber_modulus`, and `fiber_volume_fraction`, which are required fields: supply
  realistic values.
- To use this material with the included CLI / batch scripts, you can also
  add it to the `MATERIALS` dict in `porosity_fe/materials.py` so it can be
  selected by name (`compare_configurations(..., material_name='my_system')`).
- The empirical knockdown coefficients (`alpha`, `n`, `beta`) live on
  `EmpiricalSolver`, not on `MaterialProperties`. To recalibrate them for
  a non-standard material system, see
  [Calibrating `alpha` / `n` for a custom material](#calibrating-alpha--n-for-a-custom-material).

### Material cards for another solver

`material_cards` writes the porosity-degraded ply for an Abaqus or Nastran
model, so the knocked-down properties can be used outside PorosityFE:

```python
from porosity_fe import MATERIALS, PorosityField, material_cards, write_material_cards

material = MATERIALS['T800_epoxy']
print(material_cards(material, 0.03))                      # Abaqus, every ply at 3 %

pf = PorosityField(material, 0.03, distribution='clustered')
write_material_cards('plate.bdf', material, pf, section=10)   # Nastran MAT8 + PCOMP
```

- **Stiffness.** The ply constants are those the FE path gives an element
  at that void content. At 3 % voids the T800
  ply keeps 97.0 % of `E11`, 95.1 % of `E22`, 96.0 % of `G12` and 82.2 % of `E33`.
  `degraded_ply(material, Vp)` returns them without writing a card.
- **One material per distinct ply void content.** A void fraction gives
  every ply the same material. A `PorosityField` gives each ply the mean
  of its through-thickness profile (`ply_porosities`): a 3 % midplane
  cluster in an 8-ply laminate puts 0.26 % in the outer plies and 6.58 % in
  the two middle ones, four materials in all.
- **Formats.** `'abaqus'` writes `*ELASTIC, TYPE=LAMINA` with `*FAIL
  STRESS` for shells, or `TYPE=ENGINEERING CONSTANTS` for solids.
  `'nastran'` writes `MAT8` for shells, or `MAT9` (the 6 x 6 stiffness in
  the ply axes) for solids, in large-field format. `section=` adds the
  layup as a `*SHELL SECTION, COMPOSITE` or a `PCOMP`; without it the ply
  table is written as comments.
- **Strengths.** `strengths='degraded'` (the default) scales them like the
  FE failure criteria, by the calibrated law of each strength's mode, or
  with `strength_degradation='stiffness'` by the older uncalibrated
  heuristic; the card header says which. Neither gives an allowable: apply
  your own knockdown, or write `'pristine'` strengths or `'none'`.
- **Units** are MPa and mm. `density=` (of the void-free ply, in the
  model's unit) is scaled by `1 - Vp`. The thermal expansion coefficients
  are written at their pristine values.

### Documentation

The Sphinx site under `docs/` holds the theory pages (micromechanics,
knockdown laws, CLT, failure criteria, fatigue), a CLI reference and the
full API reference. Build it locally with:

```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html   # open docs/_build/html/index.html
```

## Examples

Runnable scripts under [`examples/`](examples/) cover the most common
configurations end-to-end. Each script is standalone (60 to 260 lines),
prints a short result table, and saves its figures (one PNG, two for
`distribution_comparison.py`) to `examples/output/` (which is gitignored). Run any of them from the repo root:

```bash
python examples/uniform_spherical.py
```

| Script | What it demonstrates |
|---|---|
| [`examples/uniform_spherical.py`](examples/uniform_spherical.py) | Uniform porosity, spherical voids; empirical compression knockdown (Judd-Wright). |
| [`examples/clustered_midplane.py`](examples/clustered_midplane.py) | Gaussian-clustered porosity at the midplane; ILSS knockdown. |
| [`examples/interface_penny.py`](examples/interface_penny.py) | Interface-concentrated porosity with penny-shaped voids: the through-thickness profile and the empirical knockdowns, which depend only on the mean `Vp` (the FE comparison is in `distribution_comparison.py`). |
| [`examples/discrete_voids.py`](examples/discrete_voids.py) | Explicit `VoidGeometry` ellipsoids on top of a low-uniform background; renders the SCF field around one void. |
| [`examples/compute_degraded_clt_moduli.py`](examples/compute_degraded_clt_moduli.py) | CLT path: laminate effective moduli `(Ex, Ey, Gxy)` vs. `Vp` for a quasi-isotropic layup. |
| [`examples/process_route.py`](examples/process_route.py) | Seven laminates from their process route to a predicted and a measured short-beam strength; the law is too severe on them (the docs page "Worked example"). |
| [`examples/distribution_comparison.py`](examples/distribution_comparison.py) | Side-by-side `uniform` vs `clustered` vs `interface` at matched `Vp_mean`; shows empirical KDs collapse, FE KDs diverge (#83). |

In addition to the `mode` / `model` kwargs shown above, `EmpiricalSolver.get_failure_load`
also accepts an `environment=` kwarg (hygrothermal knockdown — temperature
and moisture; PR #59) and a `cycles=` kwarg (fatigue knockdown). Both
compose multiplicatively with the porosity knockdown; see the
`EmpiricalSolver.get_failure_load` docstring for the accepted shapes and
defaults. `EmpiricalSolver(..., fatigue_model=FatigueModel(mean_stress='goodman',
porosity_slope=K))` adds an opt-in mean-stress correction to the stress
ratio `R=` (one value, or one per mode) and a porosity-dependent S-N slope;
the docs page "Fatigue and hygrothermal knockdowns" has the formulas.

See [`examples/README.md`](examples/README.md) for the full index and the
conventions reminder. Math conventions (Voigt order, engineering vs. tensor
strain, compression-sign) are documented at the API surface — look for the
**Notes** block on `MaterialProperties.get_stiffness_matrix`,
`Hex8Element.B_matrix`, `FieldResults`, and `EmpiricalSolver.apply_loading`.

### Build validate_porosity CLI executable (Linux / macOS / Windows)
```bash
pip install pyinstaller
python -m PyInstaller ValidatePorosity.spec --noconfirm --clean
# Linux/macOS: dist/validate_porosity/validate_porosity
# Windows:     dist\validate_porosity\validate_porosity.exe
```

Pre-built executables for all three platforms are produced automatically
by GitHub Actions on pushes to `master` and `feature/**` branches, on
`v*` tags and on manual dispatch; download them from the Actions tab
(artifact names: `validate_porosity-linux`, `-macos`, `-windows`) or
from the Releases page for tagged versions.

CLI usage:
```bash
validate_porosity --help             # show all options
validate_porosity                    # run against bundled datasets, write to cwd
validate_porosity --output-dir /tmp  # write reports elsewhere
validate_porosity --quiet            # suppress progress output
```

## Porosity Distribution Choice

`PorosityField` supports five through-thickness shapes, all renormalized
so the *specimen-average* void volume fraction equals the input `Vp`:

| `distribution` (+ `cluster_location`) | Through-thickness shape |
|---|---|
| `uniform` | Constant `Vp` at every `z`. |
| `clustered` + `cluster_location='midplane'` | Gaussian peak at the midplane (`sigma = Lz / 6`). |
| `clustered` + `cluster_location='surface'` | Gaussian peak at the laminate surface. |
| `clustered` + `cluster_location='quarter'` | Gaussian peak at a quarter of the thickness. |
| `interface` | Sum of Gaussians centred on every ply-to-ply interface (`sigma = 0.35 * t_ply`). |

**Note on terminology.** There is no preset literally named `stack`; the
"stacked / layered" non-uniform shapes are `clustered` (a single Gaussian
bump) and `interface` (a comb of bumps at every ply interface). The
issue tracker historically used "stack" informally to refer to either.

### Empirical vs FE: do these distributions give different knockdowns?

The empirical correlations (`judd_wright`, `power_law`, `linear`) were
calibrated against specimen-average porosity, so
`EmpiricalSolver.get_failure_load` evaluates them at the *mean* `Vp`
(`self.mesh.porosity_field.Vp`). At matched `Vp_mean`, all four
distributions therefore produce **identical** empirical knockdowns:

```
mode = compression, model = judd_wright, Vp_mean = 3 %
  uniform               0.813020
  clustered (midplane)  0.813020
  clustered (surface)   0.813020
  interface             0.813020
```

The FE solver, by contrast, samples `Vp(x, y, z)` at every node and
degrades the local stiffness pointwise, so it *does* pick up the
peak-vs-mean difference. Running the same four cases through `FESolver`
gives distinct compression knockdowns even at matched mean:

```
mode = compression, FE (stiffness), Vp_mean = 3 %
  uniform               0.9679
  clustered (midplane)  0.9682
  clustered (surface)   0.9680
  interface             0.9708   (penny voids)

mode = ilss, FE (stiffness), Vp_mean = 3 %
  uniform               0.9080
  clustered (midplane)  0.9230
  clustered (surface)   0.8917
  interface             0.8064   (penny voids)
```

(Numbers reproduced by `python examples/distribution_comparison.py`, on a
12 x 4 x 24 mesh with one element layer per ply; exact values depend on
mesh resolution. In compression the four differ by 0.3 percentage points, so their order
can change with the mesh. The short beam tells them apart: it bends and shears, so
voids near its surfaces cost more than voids at the midplane.)

The interface case's low short-beam knockdown is the penny shape, not the location of
the voids: uniform penny voids at 3 % give 0.7987 on the same specimen. Voids ten times as wide as high cost the most shear stiffness through the
thickness, and hardly any in the plane. The mesh scales
the sampled `interface` profile so its FE volume average is the requested
`Vp` (`CompositeMesh.porosity_renormalization`): on one element layer per
ply the nodes sit on the profile's narrow peaks, and unscaled the average
would be 0.0354 for 0.03 (the scale is 0.848 there). The crack-front
toughness and the interface onset strengths read the unscaled field on the
interface plane (`CompositeMesh.field_porosity`). Interface penny porosity
remains smeared porosity, not a delamination.

### Guidance

- **First-pass screening / NCR validation summary** — use `uniform`.
  When only a single specimen-average `Vp` from a C-scan / ultrasonic
  measurement is available, the distribution choice does not change the
  empirical answer. `uniform` is the default in the NCR validation
  summary for exactly this reason.
- **X-ray CT shows a through-thickness gradient** — use
  `clustered (midplane)` (or `interface` if the voids cluster at ply
  drops). Then run the FE path so the field solver can resolve the
  local peak. The empirical row will still be the same as `uniform`;
  the FE row is where the difference shows up.

A runnable side-by-side comparison (table + two PNGs) lives in
[`examples/distribution_comparison.py`](examples/distribution_comparison.py).

### Solver selection: FE vs. empirical

Both solver paths predict porosity knockdown, but they use different
physics for the strength-degradation step. The empirical solver
(`EmpiricalSolver`) applies calibrated closed-form correlations
(Judd-Wright, power-law, linear) fit to coupon data once, at the laminate
level, with the specimen-average void content. The FE solver (`FESolver`)
puts each *ply* strength on the calibrated Judd-Wright law of its mode, at
each element's own void content, and lets the stress analysis find the first
ply to fail. The two paths therefore give different knockdowns for the same
`(layup, Vp)` where the layup or the void distribution matters -- this
divergence is by design, not a bug.

**Combined in-plane loading and failure envelopes.** `solve` loads the
coupon one way at a time. `FESolver.in_plane()` grips all four edges and
strains the laminate by any combination of `(eps_x, eps_y, gamma_xy)`;
three solves on one factorization then give every combination by
superposition:

```python
response = solver.in_plane()
response.stiffness                          # A (N/mm): N = A (eps_x, eps_y, gamma_xy)
response.engineering_constants()            # Ex, Ey, Gxy (MPa), nu_xy
biaxial = response.results(resultants=(200.0, 100.0, 0.0))    # a FieldResults
envelope = response.failure_envelope(('Nx', 'Ny'))
envelope.axes['-Nx']                        # load (N/mm), pristine_load, retention
FEVisualizer.plot_failure_envelope(envelope, 'envelope.png')
```

![First-ply-failure envelope of an 8-ply quasi-isotropic T800/epoxy laminate at 3 % voids, beside the pristine laminate's](screenshots/failure_envelope.png)

The figure is the 8-ply quasi-isotropic T800/epoxy coupon at 3 % uniform
voids: first-ply failure at 0.828 of the
pristine laminate's load in tension and 0.812 in compression. With the
voids clustered at the midplane, in the 90° plies, the same average leaves
0.700 in tension along `x` and 0.957 in compression. With porosity that
does not vary in the plane the model is lamination theory (its `A` matrix
to 1e-10) with the FE path's 3-D criteria; the FE solve adds in-plane
porosity maps, random fields, voids and holes. The envelope is of
*first-ply failure*, with gripped edges: see
[Limitations](#limitations) and the
[FE theory page](docs/theory/fe.md).

**Progressive failure.** First-ply failure is not the strength of a
multidirectional laminate. `FESolver.progressive_failure()` takes away the
stiffness each failure costs and carries on until the laminate has collapsed:

```python
fe = FESolver(mesh, material, field)
path = fe.progressive_failure(resultants=(1, 0, 0))     # tension along x
path.first_ply_stress, path.ultimate_stress             # 400, 831 MPa
path.retention                                          # 0.890 of the pristine laminate's
FEVisualizer.plot_progressive_failure(path, 'path.png')
fe.ultimate_envelope(('Nx', 'Ny'))                      # around a plane of loads
```

![Average stress against strain of an 8-ply quasi-isotropic T800/epoxy laminate in tension at 3 % voids, up to collapse, beside the pristine laminate's](screenshots/progressive_failure.png)

The figure is the same laminate: its 90° plies crack at 400 MPa, the ±45°
plies follow, and the fibres carry it to 831 MPa. Over the seven tension
datasets the error falls from 12.5 % at first-ply failure to 8.9 %, no closer than
assuming that voids do nothing (8.9 % too). What a
cracked ply keeps of its stiffness is an assumption (`PlyDiscount`, a
thousandth by default): with gripped edges, as here, it hardly matters, but
on a coupon with free edges (`progressive_failure('tension')`) it moves the
answer from 664 to 826 MPa. `matrix_cracking='density'` works it out instead:
a cracked ply keeps carrying load between its cracks and cracks further as
the strain grows (860 MPa for that coupon, and `path.crack_density` in cracks
per mm). With either, failure that starts at a free edge or a hole depends on
the element size.

**Strength of a coupon with a hole.** Give the fibres the energy it takes to
break them, a measured property:

```python
mesh = CompositeMesh.for_open_hole(field, material, hole_diameter=6.0, length=72.0,
                                   n_circumferential=8, n_radial=8, band_width=1.0,
                                   ply_angles=angles)
fe = FESolver(mesh, material, field, ply_angles=angles)
path = fe.progressive_failure('tension', matrix_cracking='density',
                              fiber_fracture_energy=81.5)      # N/mm, IM7/8552
path.ultimate_stress                                           # over the gross section
```

Over five published hole sizes in IM7/8552 (2 to 10 mm) the error is 5.2 % on
average with nothing fitted (12 x 12 elements per quarter; the 8 x 8 mesh above
reads 5 to 7 % higher in a quarter of the time). The fibres may break across the net section only,
and the energy has no default. See the [failure theory page](docs/theory/failure.md).

**FE ply strengths.** By default each ply strength follows the calibrated
Judd-Wright law of its mode, read at the element's own void content
(`exp(-alpha Vp)` with the empirical solver's coefficients: tension 3.9,
compression 6.9, in-plane shear 6.0, transverse tension 6.6, interlaminar
shear 10.0; the strength through the thickness takes 10.0 too). Before 1.3.0 the default was an uncalibrated heuristic, the
square root of a stiffness retention, which loses far too little strength;
`strength_degradation='stiffness'`, on the solver or for one `solve()`, still
gives it:

```python
solver = FESolver(mesh, material, field)
result = solver.solve('compression')
result.first_ply_failure_load_factor       # with the calibrated strengths
solver.solve('compression', strength_degradation='stiffness')   # the pre-1.3.0 rule
```

For a uniform field the FE first-ply-failure load follows the coupon law
(an 8-ply quasi-isotropic T800/epoxy coupon in compression at 3 % voids
keeps 0.812 of it, the empirical solver gives 0.813), and for the same
average it depends on where the voids are (0.956 with the voids clustered at
the midplane, away from the 0° plies). The stiffness, the stresses and the
knockdown do not depend on the rule. The limits are in the
[failure theory page](docs/theory/failure.md): the coefficients were fitted
to laminate coupons up to 5 % voids, first-ply failure is not a laminate's
ultimate strength, and the dependence on the void distribution is a model
prediction no dataset tests. CLI: `--strength-degradation`; app: the
sidebar's "FE strength rule".

Guidance on which to use:

- **Empirical solver** -- fast screening, headline knockdown numbers,
  and comparison against published coupon data.
- **FE solver** -- stress-field analysis, per-element failure criteria
  (Tsai-Wu / Hashin / max-stress), and any study that needs the full
  mesh-level result.

For the FE solver, give every ply its own element layer: `nz` a multiple
of `n_plies`. Each element takes the angle of the ply at its centroid, so
an element layer spanning plies of different angles keeps only one of
them: with `nz = 12`, a 24-ply `'QI'` layup becomes `[90, -45, 45, 0]`
three times over, which is not symmetric. The production mesh
(`build_empirical_pipeline`, `compare_configurations`, the app) is
30 x 10 x `n_plies`, which resolves every preset. Above 48 plies it takes
the largest `nz` up to 48 whose element layers each hold plies of one
angle (e.g. 40 for 60 plies in blocks of 6), and stays at 48 with a
warning only when there is none; pass `mesh_res` to choose another. `FESolver`
logs a warning with the element layup, and
`CompositeMesh.layup_discrepancies()` returns the same findings.

The FE `'ilss'` mode is the ASTM D2344 short-beam-shear test and runs on
its own specimen, not on the coupon: `CompositeMesh.for_ilss(field,
material)` builds it (support span 4 h, length 6 h, width 2 h, roller
supports, the loading nose as a pressure over its contact band;
24 x 8 x `n_plies` elements), and `short_beam_shear(results, mesh)` reports
the D2344 apparent shear `0.75 P / (b h)` beside the FE stresses and
failure loads. `FESolver.solve('ilss')` on a mesh without that geometry
raises with these instructions; the app builds the specimen itself. See
the finite-element theory page, "Short-beam shear (ILSS)".

## Output Files

| File Pattern | Description |
|---|---|
| `porosity_profile_*.png` | Through-thickness porosity profiles (`--plots`, as every PNG here) |
| `porosity_mesh_3d_*.png` | 3D mesh with hexahedral elements |
| `porosity_mesh_detail_*.png` | Cross-section element detail |
| `porosity_damage_*.png` | Midplane map of the compression (Judd-Wright) strength knockdown |
| `porosity_comparison_*.png` | Model comparison bar charts |
| `porosity_knockdown_curves.png` | Knockdown vs porosity curves |
| `porosity_analysis_results_*.json` | Numerical results (JSON) |
| `porosity_uq_*.json` | Uncertainty percentiles per loading mode, with the ranking of the scattered inputs (`--uq`) |
| `porosity_fe_uq_<loading>_<config>_*.json` | FE uncertainty over random in-plane porosity fields: statistics, nominal and input ranking (`--fe-uq`) |
| `porosity_delamination_*.json` | FE delamination screening: fracture results and knockdown decomposition (`--delamination`), and the growth (`--delam-growth`) |
| `porosity_fe_<loading>_<config>_*.json` | FE solve of one configuration: stiffness knockdown, failure indices, first-ply-failure load factor (`--fe`) |
| `porosity_allowable.json` | Allowable void content per strength mode and law at a required retained strength (`--required-knockdown`) |
| `porosity_buckling_<loading>_<config>_*.json` | Linear buckling: load factors, critical strain and stress, and the knockdown against the void-free laminate (`--buckling`) |
| `porosity_envelope_<plane>_<config>_*.json` / `.png` | First-ply-failure envelope under combined in-plane loading: the outline, the retention along each direction, the governing ply and mode, the uniaxial points and the in-plane stiffness (`--envelope`) |
| `porosity_progressive_<load>_<config>_*.json` / `.png` | Progressive failure: the load path to collapse, or the envelope of ultimate loads, beside the void-free laminate's (`--progressive`) |
| `porosity_durability_*.json` | Every strength mode and law with the porosity, fatigue and hygrothermal factors (`--cycles`, `--service-temperature`, `--moisture`) |
| `porosity_cards_<config>_*.inp` / `.bdf` | Degraded ply properties as Abaqus or Nastran material cards, with the ply table (`--material-cards`) |

The web app's **Export** tab provides one-click downloads of the active run's empirical knockdown table as either JSON or CSV. CSV files include the analysis configuration as `#`-prefixed comment lines at the top (which pandas, Excel, and MATLAB all ignore by default), followed by a flat `mode,model,failure_stress_MPa,knockdown` table. When the FE solve ran, the tab also offers the FE field as binary VTK XML (`.vtu`, from `FieldResults.to_vtu`) for ParaView. It also offers the material cards of the analysed laminate (Abaqus or Nastran, for shell or solid elements).

Every JSON file is standard JSON: it never holds `NaN` or `Infinity`. A value that is not defined is `null`, for example the Tsai-Wu per-mode failure indices or the knockdown of a thermal-only FE solve. The `FESolver.export_results` docstring and `validation/schemas/porosity_results_schema.json` list what `null` means for each field.

## Inputs and Conventions

### Void volume fraction `Vp`

`Vp` is **always** a dimensionless **fraction in `[0, 1]`** — never a percent.

| You want to model | Pass | Do **not** pass |
|---|---|---|
| 1% porosity  | `Vp = 0.01` | `Vp = 1.0`  |
| 3% porosity  | `Vp = 0.03` | `Vp = 3.0`  |
| 10% porosity | `Vp = 0.10` | `Vp = 10.0` |

The plotting axes display `Vp * 100 (%)` for readability; that is a display
convention only. The constructor (`PorosityField(..., void_volume_fraction=Vp)`)
rejects values outside `[0, 1]` with a `ValueError` and offers a percent-vs-fraction
hint when the value is plausibly a percent (`Vp ≥ 1.001`).

Three places take a **percent** instead, and say so in their names or labels:

| Where | Input | Example for 3 % voids |
|---|---|---|
| Streamlit sidebar | "Void content Vp (%)" | `3.0` |
| CLI | `--vp-pct` (`--vp` takes a fraction) | `--vp-pct 3` or `--vp 0.03` |
| `porosity_fe.reporting.recommend_disposition`, `disposition_loads` and the `readings` of `build_ncr_record` | `Vp_percent`, as on an NCR | `recommend_disposition(3.0, ...)` |

Coefficients of variation (`--uq-vp-cov`, the app's "Porosity CoV") are
fractions of the value: `0.10` means 10 % of `Vp`, not 10 percentage points.

### Thermal inputs

| Input | Unit | Example |
|---|---|---|
| `MaterialProperties(alpha_1=..., alpha_2=..., alpha_3=...)` | 1/K (not ppm/K) | `alpha_2=26e-6`, not `26` |
| `MaterialProperties(T_stress_free=...)` | °C (recorded only) | `177.0` |
| `FESolver.solve(..., delta_T=...)` | K, a temperature **difference** (`T_service - T_stress_free`; negative for a cool-down) | `delta_T=-150.0` |

`delta_T` has no default: `loading='thermal'` without it raises, and the
library never infers it from `T_stress_free`. Thermal solves also need a
mesh that resolves every ply (`nz` a multiple of `n_plies`); see
[docs/theory/thermal.md](docs/theory/thermal.md).

### Delamination and toughness inputs

| Input | Unit and convention | Example |
|---|---|---|
| `Delamination(interface=k, ...)` | interface k lies between ply k and ply k + 1 counted from the bottom, 0-based (the mid-plane of an n-ply laminate is n/2 − 1) | `Delamination.ellipse(11, center=(25, 10), half_size=(6, 4))` |
| Planform sizes | mm. The Python API takes half-sizes (`half_size`); the app and `--delamination` take the full length and width, as an NDI indication reports them | app: length 12, width 8 |
| `MaterialProperties(G_Ic=..., G_IIc=..., G_IIIc=..., bk_eta=...)` | toughness in N/mm (= kJ/m²), `bk_eta` dimensionless; only `IM7_8552_epoxy` sets them | `G_Ic=0.212` (212 J/m²) |
| `ToughnessKnockdown(b_I=..., b_II=...)` | per unit `Vp` (a fraction), so `exp(-b Vp)` | `b_I=6.2` |
| `delamination_onset(..., x_avg=...)` | mm (default one ply thickness) | `x_avg=0.183` |
| `assess_delamination(lam, required_load_factor)`, the NCR's `meta['required_load_factor']` | dimensionless multiple of the **analysis load**, the same load λ_c multiplies; there is no default | for a 1 % strain analysis and a 0.4 % design strain, `0.4` |

`Vp` stays a fraction everywhere here; the app's front table shows the
porosity at the crack plane in percent for display only.

### In-plane porosity maps

A void content measured through the thickness replaces the distribution: `PorosityField.from_profile(material, [0.01, 0.05, 0.01, 0.01])` takes one value per ply, or one per slice with `heights=` (fractions of the thickness, from the bottom). Give each ply at least two element layers for it to count.

The distributions above vary through the thickness only. A `PorosityMap` adds the in-plane variation: the through-thickness average void content on a grid (`x`, `y` in mm, `Vp` as fractions), interpolated bilinearly.

```python
from porosity_fe import PorosityField, PorosityMap, PorosityPatch

porosity_map = PorosityMap.from_csv("cscan.csv")            # header x, y, Vp; one row per grid point
porosity_map = PorosityMap.from_patches(                    # or: 6 % voids in an ellipse, 1 % elsewhere
    50.0, 20.0, 0.01, [PorosityPatch((25.0, 10.0), (8.0, 5.0), 0.06)])
field = PorosityField.from_map(material, porosity_map)      # Vp is the map's area mean
```

The FE path samples the map at the mesh nodes and resolves the hot spots; build the map on the planform of the mesh (50 x 20 mm for the default coupon). The empirical failure load uses the specimen average, so a map changes it only through its mean. The app and the CLI do not take a map yet.

### Per-ply vs. specimen-average porosity

The empirical knockdown path (`EmpiricalSolver`) treats `Vp` as the
**specimen-average** void volume fraction. Strength is degraded once at the
laminate level via `σ(Vp) = KD(Vp) · σ₀`; modulus reduction is **not** applied
per-ply by the empirical solver.

The FE path (`FESolver`) builds a 3D hexahedral mesh and applies stiffness
degradation **per element**, with the local porosity at each element coming
from `PorosityField.local_porosity(x, y, z)`. The through-thickness profile
depends on the `distribution` argument:

| `distribution`  | Meaning                                                                |
|-----------------|------------------------------------------------------------------------|
| `'uniform'`     | Same `Vp` in every element (and every ply).                            |
| `'clustered'`   | Gaussian profile centered at `cluster_location` (midplane / surface / quarter), normalized so the through-thickness mean equals `Vp`. |
| `'interface'`   | Gaussian peaks at every ply-to-ply interface, normalized so the through-thickness mean equals `Vp`. |

In all three cases the input `Vp` is the **target specimen average**; the
profile is normalized so that averaging it over the full thickness recovers
`Vp` (subject to discrete-void contributions, which are added afterwards).

Layup orientation enters the empirical path only for the fiber-direction
modes (tension, compression); see [Layup scaling](#layup-scaling) below.
In tension, layups more matrix-dominated than QI under an `x` load (`[±45]`,
`[90]`) lose more strength, by a scale that no test has checked; UD, cross-ply
and QI layups, and every layup in compression, use the QI coefficients unscaled.

## Physics Models

### Empirical Strength Knockdown

The three empirical laws below take the **specimen-average** void volume fraction `Vp` as a dimensionless **fraction in `[0, 1]`** (e.g. 3% porosity → `Vp = 0.03`, never `Vp = 3.0`). Each returns a knockdown factor `KD` between 0 and 1 that multiplies the pristine strength `σ₀`.

**Judd-Wright** (exponential decay):
```
KD = exp(-alpha * Vp)
```
- `alpha` is an empirical sensitivity coefficient. It is **dimensionless** when `Vp` is a fraction.
- For small `Vp`, `KD ≈ 1 − alpha · Vp`, so `alpha` is approximately the fractional strength loss per unit `Vp`. Judd & Wright (1978) reported ILSS dropping ~7% per 1% voids in CFRP, which corresponds to `alpha ≈ 7`.
- The exponential form is an engineering convention re-fit of Judd & Wright's linear data; it is well-behaved up to `Vp ≈ 0.04–0.05` and over-penalizes higher porosities.

**Power Law**:
```
KD = (1 - Vp)^n
```
- `n` is a phenomenological exponent rooted in Mackenzie (1950) spherical-void elasticity and generalized empirically (Rice, 2005). `n = 1` corresponds to a simple area-reduction rule of mixtures; `n > 1` captures stress concentration around voids.

**Linear**:
```
KD = max(1 - beta * Vp, 0)
```
- `beta` is the same kind of sensitivity coefficient as `alpha` in Judd-Wright (dimensionless when `Vp` is a fraction; `beta ≈ -ΔKD / ΔVp`). The linear form matches the original Judd & Wright (1978) "ILSS drops ~7% per 1% voids" reading directly, and is included for screening and easy hand-checks. It saturates to zero at `Vp = 1/beta` and is best used at low `Vp` (typically `< 0.05`).

#### QI-calibrated coefficients

The compression and tension coefficients were fitted to an earlier data file for the Elhajjar (2025) `[0/45/90/-45/0]_s` coupons that did not hold the points of the paper. The coupons themselves, digitized from its Fig. 5a in December 2026 (0.1 to 11.5 % voids), support much less: `alpha` = 2.6 ± 0.4 in compression, where 6.9 is in use, and 1.1 ± 0.4 in tension, where 3.9 is. The values in use take too much off, which is the safe side; changing them is an open decision. In-plane shear and transverse tension are the highest values that a study read from its paper supports up to 5 % voids (Stamopoulos et al. 2016 for both); they were lowered from 8.0 and 10.0, above every study, in December 2026. The repository does not record what the ILSS value was fitted to; up to the 5 % voids the laws are meant for it is 9.1 % off the tests (seventeen datasets). What each study supports on its own is in the [empirical theory page](docs/theory/empirical.md). Every quasi-isotropic and in-plane isotropic layup uses them unscaled:

| Loading mode | `alpha` (Judd-Wright) | `n` (Power-Law) | `beta` (Linear) |
|---|---|---|---|
| Compression       | 6.9  | 2.8 | 5.5 |
| Tension           | 3.9  | 1.8 | 3.5 |
| Shear (in-plane)  | 6.0  | 3.5 | 5.3 |
| ILSS              | 10.0 | 4.5 | 9.0 |
| Transverse tension | 6.6 | 4.5 | 5.7 |

Published CFRP ranges are `alpha ≈ 1–3` for fiber-dominated tension and `5–10` for matrix-dominated ILSS / flexure, and `n ≈ 1–2` for stiffness-like properties and `3–5` for compression / ILSS. The interlaminar shear values lie inside them. The tension `alpha` (3.9) lies above its range, and the compression `n` (2.8) just below.

#### Layup scaling

Only the fiber-direction laminate modes, `tension` and `compression`, depend
on the layup. `shear`, `ilss` and `transverse_tension` are ply or
interlaminar matrix properties (`tau_12`, `tau_ilss`, `sigma_2t`), so their
coefficients are layup-independent (scale 1).

For `tension` and `compression`, the pristine CLT membrane strain energy
under a unit `N_x` load is split into the parts stored in the ply fiber,
transverse and shear components, `(e1, e2, e6)`. These weight the calibrated
per-mode alphas:

```
alpha_blend(layup) = e1 * a_fib + e2 * a_2 + e6 * a_6
scale              = max(1, alpha_blend(layup) / alpha_QI(mode))
alpha_eff(mode)    = alpha_QI(mode) * scale
n_eff(mode)        = max(n_QI(mode) * scale, 0.1)
beta_eff(mode)     = beta_QI(mode) * scale
```

- Tension blends toward `a_2 = alpha_QI(transverse_tension)` and
  `a_6 = alpha_QI(shear)`.
- Compression uses `a_2 = a_6 = alpha_QI(shear)`, because there is no
  transverse-compression mode.
- `a_fib` is solved so that `alpha_blend(QI) = alpha_QI(mode)`. The rule
  adds no fitted constant.

The scale is continuous in ply angle and independent of stacking order. It
is 1 for UD, cross-ply, QI and every in-plane isotropic layup, and it is
never below 1. It can rise only up to the matrix anchors: 6.6 / 3.9 = 1.69
for tension. For compression it is 1 on every layup, because the shear
coefficient (6.0) is below the compression one (6.9). The solver exposes the
values as `EmpiricalSolver.layup_scale`.

| Layup (T800/epoxy) | tension scale | compression scale | `alpha_eff` (tension / compression) |
|---|---|---|---|
| UD, `[0/90]`, `[0_2/90]_s`, `[0/±15]_s`, QI, `[0/±60]_s` | 1.00 | 1.00 | 3.90 / 6.90 |
| `[±30]_2s` | 1.27 | 1.00 | 4.96 / 6.90 |
| `[±45]_2s` | 1.48 | 1.00 | 5.77 / 6.90 |
| `[90]_8`   | 1.69 | 1.00 | 6.60 / 6.90 |

> **Scales above 1 are not validated.** None of the 32 strength and modulus
> datasets is modelled with a layup whose scale exceeds 1 (the three ±45
> shear datasets are given in lamina axes), so the amplification rests
> only on CLT and the calibrated mode alphas. When a scale above 1 is used,
> `get_failure_load` records it in `details['layup_scale']` (with
> `details['layup_extrapolated'] = True`) and emits a `UserWarning`. The
> warning is emitted once per call, and once per `get_all_failure_loads`
> call.

The bundled data show no sign that UD coupons are less porosity-sensitive
than QI coupons. This rule replaced a binned matrix-dominated fraction `f_md` (`alpha_QI ×
f_md / 0.5`, floored at 0.15, or 0.80 for ILSS / transverse tension; issues
#139 / #140). That rule cut UD tension, compression and shear sensitivity by
85% and was the largest error source in the validation set.
`Calibration.F_MD_REF`, `F_MD_FLOOR` and `F_MD_FLOOR_ILSS` are deprecated
and have no effect. They will be removed in 2.0. `EmpiricalSolver.f_md`
remains available as a legacy descriptor.

#### Validity bounds

The coefficients are meant for `Vp ≲ 0.05`, where most of the data lie. Beyond that, all three laws are extrapolations. `Vp` alone does not capture void *morphology* (size, aspect ratio, clustering), which is a known source of scatter — use the FE solver path when spatial stress-concentration detail is needed.

#### Allowable porosity

`EmpiricalSolver.allowable_porosity` inverts the laws: it returns the largest specimen-average `Vp` (a fraction) at which a mode still retains a required share of its pristine strength.

```python
_, _, solver = build_empirical_pipeline(MATERIALS['T700_epoxy'], 0.02)
solver.allowable_porosity(0.9, 'ilss').Vp           # 0.0105: 1.05 % voids keep 90 % of the ILSS
solver.allowable_porosity(required_stress=1000.0)   # the requirement as a stress in MPa (compression)
solver.get_all_allowable_porosities(0.9)            # {mode: {model: PorosityAllowable}}
```

The result says when no void content meets the requirement (`achievable` is false and `Vp` is `nan`) and when the allowable lies beyond the 5 % of the calibration data (`extrapolated`). The fatigue and environment factors of `get_failure_load` are accepted and lower it. In the web app, the NCR form takes an optional required retained strength and adds the governing allowable void content to the summary. It is a predicted value: the porosity allowable of the released drawing or process specification remains the acceptance limit.

#### Calibrating `alpha` / `n` for a custom material

If your material system differs significantly from the calibration set:

1. Manufacture a ladder of coupons spanning `Vp ≈ 0–5%` (vary autoclave debulk pressure or cure vacuum).
2. Measure void content per ASTM D2734 (matrix burnoff) or D3171 (acid digestion); cross-check by μCT or polished cross-section.
3. Run the relevant strength test: ASTM D2344 (ILSS / short-beam shear), D7264 (flexure), D3039 (tension), or D6641 (compression).
4. Normalize each datum by the void-free baseline: `KD = σ(Vp) / σ(0)`.
5. Regress `ln(KD)` vs `Vp` (slope `= −alpha`) for Judd-Wright, or `ln(KD)` vs `ln(1 − Vp)` (slope `= n`) for the power law.

`fit_knockdown` does steps 4 and 5 and returns the coefficient with its confidence interval:

```python
from porosity_fe import fit_knockdown

fit = fit_knockdown(Vp, strength, 'judd_wright', mode='ilss')   # Vp as fractions, strength in any one unit
fit.coefficient, fit.interval      # alpha and its 95 % interval
fit.pristine_strength              # the void-free strength, fitted unless pristine_strength= is given
solver = EmpiricalSolver(mesh, material, judd_wright_alpha=fit.as_override())
```

The void-free strength is fitted with the coefficient by default, because the least porous coupons of a ladder still hold some voids. `fit.cov` is the `coef_cov` of the uncertainty propagation, and the fit holds up to the largest void content of the data.

Custom `alpha` / `n` / `beta` values are exposed as keyword-only constructor arguments on `EmpiricalSolver`. Overrides are partial (modes you don't pass keep the calibrated defaults) and are layup-scaled exactly like the built-in coefficients:

```python
# Fitted ILSS alpha for a custom material; other modes keep QI defaults.
solver = EmpiricalSolver(
    mesh, material,
    judd_wright_alpha={'ilss': 12.0},
    power_law_n={'ilss': 5.2},
    linear_beta={'ilss': 11.0},
)
```

For `shear`, `ilss` and `transverse_tension`, the override is used directly on every layup. The same holds for `tension` and `compression` on any layup with scale 1 (UD, cross-ply, QI). On an amplified layup, the override is multiplied by the same scale as the default. For example, on `[90]_8`, `judd_wright_alpha={'tension': 5.0}` becomes an effective `5.0 × 1.69 = 8.46`. The scale is always computed from the QI tables, never from the override; see [Layup scaling](#layup-scaling). Override values must be positive finite numbers; mode keys must be a subset of `{'compression', 'tension', 'shear', 'ilss', 'transverse_tension'}`.

### Finite Element Solver

The FE solver builds a 3D hexahedral mesh and degrades element stiffness based on local porosity:

1. **A closed form for long flat voids** along the fibres gives the share of each ply constant the voids leave, in a ply thickened by them (the older rules put the voids in the resin, by Eshelby inclusion theory)
2. **Calibrated laws** lower each ply strength by the void content of the element
3. **A failure criterion** (Tsai-Wu by default; Hashin with a delamination mode, maximum stress, or LaRC04 with fibre kinking) evaluates multiaxial failure at each integration point

The equations, and the modelling choices behind each step, are on the
Theory pages of the documentation site (`docs/theory/`).

### Failure Criterion

3D Tsai-Wu with degraded strengths, Voigt order `[11, 22, 33, 23, 13, 12]`:
```
F1*s1 + F2*s2 + F3*s3 + F11*s1^2 + F22*s2^2 + F33*s3^2
  + F44*s4^2 + F55*s5^2 + F66*s6^2 + 2*(F12*s1*s2 + F13*s1*s3 + F23*s2*s3) = 1
```
with transverse isotropy `F3 = F2`, `F33 = F22`, `F13 = F12`,
`F23 = -0.5*F22`, `F44 = 1/S23^2` (`S23 = tau_ilss`) and
`F55 = F66 = 1/S12^2`.

**Tsai-Wu `F_12` convention (caveat for external comparisons).** When
benchmarking PorosityFE Tsai-Wu predictions against another code or
reference dataset, confirm the in-plane interaction coefficient `F_12`
convention matches. PorosityFE uses Tsai's recommendation
`F_12 = -0.5 * sqrt(F_11 * F_22)` (Tsai & Wu, 1971) by default — an
empirical choice, not a first-principles derivation. The exact value
varies with the material system; if you have biaxial coupon
calibration data, override it per-material via
`MaterialProperties(tsai_wu_F12=...)`. The value is the **normalized**
coefficient `F*_12 = F_12 / sqrt(F_11 * F_22)` (dimensionless, so `-0.5`
is the default) and must lie in `[-0.5, 0]`: with `F13` mirroring
`F12` and `F*_23 = -0.5`, a value below `-0.5` opens the 3-D envelope
under triaxial normal stress.

**LaRC04 (opt-in, `failure_criterion='larc04'`).** The NASA criteria
(NASA/TM-2005-213530) with a linear shear law. Fibre compression is
kinking: slightly misaligned fibres rotate under load until the shear on
the matrix between them reaches its strength. The pristine compressive
strength fixes the misalignment, and the compressive strength of a porous
ply then follows from its shear strength and shear modulus:

```python
solver = FESolver(mesh, material, field, failure_criterion='larc04')
result = solver.solve('compression')
result.failure_mode_maxima['fiber_c']      # the kinking index
```

With the calibrated *shear* coefficient alone it gives a compression slope
of 4.6 to 5.6 across the presets (the compression coefficient in use is
6.9, the studies average 5.9) and predicts the four compression datasets to
12.8 %, where the compression law is 14.1 % off. Matrix compression is checked on the worst fracture
plane, with friction. Shear is linear; see the
[failure theory page](docs/theory/failure.md). CLI: `porosity-analyze --fe
compression --fe-criterion larc04`; app:
the sidebar's "FE failure criterion".

## Validation

PorosityFE is validated against **32 experimental datasets**
of strength and modulus from 23 publications: eleven journal papers, a thesis, ten conference
papers and a NASA report. They cover carbon/epoxy
tape and fabric laminates, a carbon/epoxy with artificial porosity,
carbon/PEEK, two carbon/polyimides and a carbon/vinyl ester. Eight exploratory interlaminar toughness datasets are reported
separately (below). Validation is automated via the `validate_porosity`
CLI (pre-built for Linux/macOS/Windows on the [Releases page](https://github.com/elhajjar1/PorosityFE/releases))
or in-process via `validation/validate_all.py`.

**Model scope (validated properties):**

| Property | # datasets | Overall MAE | Assuming no effect of voids |
|---|---|---|---|
| ILSS (short-beam shear) | 19 | 15.7% | 35.7% |
| Tensile strength | 7 | 8.9% | 8.9% |
| Tensile modulus | 5 | 2.3% | 3.5% |
| Compression modulus | 1 | 2.6% | 9.1% |
| Transverse tensile modulus | 4 | 1.7% | 4.2% |
| Transverse tensile strength | 5 | 9.1% | 15.8% |
| Flexural modulus (D-matrix CLT) | 7 | 11.5% | 14.3% |
| Compression strength | 4 | 14.1% | 22.1% |
| Shear strength | 4 | 7.8% | 16.1% |
| Shear modulus (A-matrix CLT) | 3 | 9.5% | 11.3% |

The last column is what a model that ignores the voids would score, and says whether the error in the middle means anything. In interlaminar and in-plane shear the law takes half of it away, and in compression and transverse tension about two fifths. In tension it takes nothing: ignoring the voids is as close. The shear modulus hardly gains: its tests lost 9.6 % on average and the model takes 2.6 % off. The moduli are those of the porous laminate at its own thickness, as a test measures them, with nothing fitted: the voids thicken the plies, run along the fibres and are three times as wide as high unless you say otherwise ([Long voids in the ply](docs/theory/micromechanics.md)). The flexural modulus is a research method here all the same: the coupons lost 11.8 % on average and the model loses 2.5 %, less than a quarter of it. With `porosity_degradation='isotropic'`, the default before 1.3.0, the five moduli are 3.1 (tensile), 7.6 (compression), 2.1 (transverse), 14.2 (flexural) and 9.1 % (shear) off: worse where the fibres carry the load, about the same where the matrix does.

**Up to 5 % voids, and beyond.** The laws are calibrated to about 5 % voids. The table counts every point, and two in five of them lie beyond:

| Points | Overall MAE | (dataset, property) pairs | ILSS | Compression strength | Transverse tensile strength |
|---|---|---|---|---|---|
| Up to 5 % voids (275) | **7.2%** | 57 | 8.8% | 8.1% | 5.4% |
| Beyond (164) | **17.8%** | 40 | 25.3% | 32.1% | 17.6% |

Beyond 5 % voids 129 of the 143 measured strengths are above the law, some far above it. The others are below it: by up to 0.15 of the void-free strength in the interlaminar shear of a satin-weave fabric, and 0.05 elsewhere. So the law is not a safe estimate there either.

**Where it misses most.**

- Interlaminar shear of laminates that are porous throughout: IM7/8552 and IMA/M21 with 5 to 12 % voids (Gagauz et al. 2017) kept 69 and 61 % of their strength where the law gives 54 and 39 %. AS4 fabric (Goodwin et al. 1997) follows it on average in a satin weave (loss 40 against 41 %) and loses less in a plain weave (24 against 39 %), whose voids were round. A carbon/polyimide fabric with round voids (Jeong 1997) kept 71 % at 11 % voids where the law gives 37 %; the tape of the same paper, with flat voids between the plies, follows it (2.4 % off). A unidirectional carbon/polyimide (Bowles and Frimpong 1992, 34 panels) kept 59 to 75 % at 8 to 12 % voids where the law gives 30 to 45 %. A fabric cured under a vacuum bag alone (Bender et al. 2020) kept 84 % at 6.5 % voids where it gives 53 %. A cross-ply (Liu, Guo and Zhang 2006) follows the law to 5 % voids and then stops losing: 0.60 kept at 13 %, where it gives 0.29.
- Unidirectional tape cured at low or late pressure (Olivier et al. 1995, two prepregs). At 10 % voids the first kept 94 % of its strength along the fibres, 76 % across them and 74 % in interlaminar shear, where the law gives 68, 52 and 37 %. The second lost more in shear (37 % at 8.4 % voids), which the paper puts down to larger voids.
- Compression at high void content: the quasi-isotropic coupons of Cinquin et al. 2007, with voids from foaming agents, kept 0.79 to 0.83 at 7.8 to 11 % voids, where the law gives 0.46 to 0.58 (that set is 21.3 % off, 6.8 % over its points up to 2.1 %). The coupons of Elhajjar (2025) kept 0.72 to 0.94 at 6.5 to 11.5 % voids, where it gives 0.68 to 0.48 (17.4 % off).
- In-plane shear, where the studies disagree most: ±45 coupons lost about 25 % by 0.8 % voids (Cinquin et al. 2007, 14.1 % off), 4 to 5 % by 2.6 % voids (Olivier et al. 2007, 8.4 % off), nothing up to 2.7 % (Saenz-Castillo et al. 2019, AS4/PEEK, 7.0 % off) or what the law says (Stamopoulos et al. 2016, 1.4 % off; the coefficient is that study's).
- Tension of laminates with 0° plies: a cross-ply at about 5 % voids (Rojek et al. 2019) lost 7 % where the law gives 18 %, and the `[0/45/90/-45/0]_s` coupons of Elhajjar (2025) nothing measurable up to 5 %.
- Transverse tension with long flat voids between the plies (Aratama et al. 2019): it lost 27 % at 7.1 % voids where the law gives 37 %. A tape with voids from low moulding pressure (Liu et al. 2018) lost 37 % at 9.3 % voids where it gives 43 %.

Rojek et al. and Nettles (2013) have one porous laminate each, whose void content is approximate. Each file's `notes` say what its source leaves open.

Transverse compression strength (`sigma_2c`) has no empirical loading mode because no dataset measures it against porosity. The FE failure criteria still use it.

![Predicted against measured for every validated property](screenshots/validation_parity_strength_modulus.png)

Predicted against measured, every scored data point of the database: on the line the model is exact, and the band is ±10 % of the measured value. `validate_porosity` writes this figure (`validation_parity_strength_modulus.png`), one for the toughness datasets and, with `--fe`, one for the FE path. Each panel's "by dataset" MAE is the table's.

Overall MAE:
- Property-weighted: **10.58%** across 59 (dataset, property) pairs (each entry weighted equally — what `validate_porosity` reports as the headline).
- Point-weighted: **14.03%** across 439 individual (Vp, normalized) data points (each measurement weighted equally — the standard convention in regression-error reporting).

Each dataset's baseline point, normalized to 1 and so predicted exactly by construction, is left out of both and of the point counts.

**The datasets have letters.** Each keeps a fixed letter, A to AU so far, listed in [validation/DATASETS.md](validation/DATASETS.md) with what it measures and whether its numbers were checked against the paper.

**Which files were checked against their papers.** The numbers of 30 of the 32 datasets were read from the papers. The other two belong to one import of May 2026: H `ghiorse_1993` and W `tang_1987` have not been compared with their papers yet. The points of H are not measured ones: they are calculated from the loss rates the paper states per 1 % voids, taken as shares of the void-free value. Of the thirteen files of that import eleven were compared by the end of 2026. Ten did not hold their papers' data, and one (Stamopoulos et al. 2016) held a table that the figures and the text of its paper contradict. Seven of the papers were entered again from their tables and figures, the coupons of Elhajjar (2025) among them, whose old file the tension and compression coefficients were fitted to, and four files were removed: Almeida 1994, Wang 2022 and Wen 2023, whose papers do not measure these properties against void content, and Zhang 2025 (PEEK), whose paper computes them.

| Files | (dataset, property) pairs | Overall MAE | Up to 5 % voids | Assuming no effect, up to 5 % |
|---|---|---|---|---|
| Read from the papers | 54 | 10.9% | 7.1% | 10.9% |
| H and W | 5 | 7.2% | 7.2% | 23.9% |

The first row is the better guide to what to expect on a laminate that is not in the database. On those files alone, up to 5 % voids, the law beats assuming no effect in compression (8.1 against 19.1 %), interlaminar shear (9.2 against 16.4 %), in-plane shear (9.6 against 11.8 %) and transverse tension (5.4 against 9.0 %), and is further off in tension (6.3 against 4.8 %): there it takes too much off.

The two aggregations differ because datasets carry very different numbers of points; `validate_porosity` prints both in the run summary.

**FE path (opt-in, not in the headline).** `validate_porosity --fe` also runs the FE solver against the same strength and modulus datasets: one FE analysis per data point of the test each property comes from (compression, tension, shear, the D2344 short beam, three-point flexure; a transverse test is a tension test of the layup turned by 90°), on a uniform porosity field, normalized at each dataset's baseline. A tensile, compressive or in-plane shear strength is the ultimate load of the laminate, as in the test: progressive failure, a research method here. The interlaminar shear strength is the first-ply-failure load of the short beam. It takes about a minute and adds an "FE path" section to the detail report.

| FE quantity | Entries | FE MAE | Empirical pipeline |
|---|---|---|---|
| Moduli (structural stiffness) | 20 | 6.4% | 6.5% (CLT) |
| Strengths (ultimate load; interlaminar shear: first-ply failure) | 39 | 12.3% | 12.7% (Judd-Wright) |
| All | 59 | 10.3% (13.3% point-weighted over 439 points) | 10.6% (14.0%) |

The FE stiffness follows the data as well as laminate theory does, since both use the same porous ply. The FE strength error is 14.1 % in compression, 8.9 % in tension, 7.8 % in in-plane shear, 14.9 % in interlaminar shear and 9.1 % in transverse tension, averaged by dataset. The ply strengths take the coefficients of the empirical laws, so this shows that the FE path reproduces those laws; it is not a second check of them. `--fe-first-ply` compares the load at which the first ply fails (Tsai-Wu) instead: 12.9 % over the strengths and 12.5 % in tension, because a multidirectional laminate survives that load. The other strengths hardly move.

The heuristic that was the default before 1.3.0 (`--fe-strength stiffness`; `FESolver(strength_degradation='stiffness')`) is off by 21.2 % on the strengths: it scales them by `sqrt(stiffness retention)`, which at 10 % voids leaves a unidirectional laminate 99.9 % of its tensile strength and a short beam 91 % of its failure load, where Olivier et al. 1995 measured 94 % and 74 %. It loses far too little in compression and interlaminar shear, and is as close as the default only in tension (8.9 %).

**Interlaminar toughness (exploratory, not in the headline).** Eight more datasets measure the interlaminar toughness against void content: Hakim et al. 2017 (T700/EPON 828 DCB, static G_Ic 0.52 / 0.44 / 0.45 N/mm at 1.49 / 1.77 / 3.43 % voids, Table 1), Agius & Fox 2015 (G_IIc 21 % higher below 0.3 % voids than at 1.5 %, from the abstract), Olivier et al. 2007 (T700GC/M21 DCB, propagation G_Ic 0.348 / 0.266 N/mm at 0.1 / 5.09 % voids, the means of the Fig. 8 R-curves read from the PDF's vector graphics), Asp & Brandt 1997 (HTA/6376C DCB and ENF, void-free / 0.9 %: mode I initiation unchanged, propagation +74 %, mode II −8 %), Russell & Street 1982 (AS1/3501-6, 2.1 %: mode I initiation +5 %, mode II +12 %) Vorobyev et al. 2020 (infused UD carbon/epoxy DCB, G_Ic 0.25 / 0.13 / 0.11 N/mm at 0.41 / 1.12 / 5.23 %) and Carraro et al. 2015 (STS40 NCF/EC157 DCB, two files for the 0° and −45° interfaces, void-free against 1.9 % and 1.23 %: initiation 0.88 and 1.35 times the void-free value, propagation 1.32 and 1.61 times, read from the R-curves of Figs. 15 and 18). They run through the porosity-toughness law of the FE fracture outputs (`ToughnessKnockdown`, default `G_c = G_c0 exp(-b Vp)` with the uncalibrated placeholders `b_I = 6.2`, `b_II = 14`) and are reported in a section and summary line of their own: 22.50 % property-weighted, 25.40 % point-weighted over 10 entries and 16 points (baseline points left out). The studies contradict each other (toughness falls, holds or rises with voids; a least-squares b per mode and stage runs from −2.9 to 15.9, per study from −62 to 18.6), so the placeholders stay uncalibrated; see the delamination theory page. The headline above is unchanged by them. Each toughness block is tagged with its test stage (initiation / propagation) and starter crack (insert / precracked), `unspecified` where the source does not say. Abdelal 2013 (a dissertation, glass/epoxy) was examined and held back: its panels read 0.4–1.0 % voids by burn-off and 1.5–5.8 % by X-ray CT.

## Limitations

- Empirical models are calibrated for porosity levels up to ~5% (`Vp ≲ 0.05`); higher values are extrapolated and flagged with a warning
- FE solver is linear static, with analytical stiffness degradation (not full nonlinear FE); its buckling analysis is linear eigenvalue buckling (no imperfection or post-buckling path)
- Progressive failure (`FESolver.progressive_failure`) is ply discount by default: a failed ply loses its stiffness at once, and what a cracked one keeps is not fitted to data. `matrix_cracking='density'` works that out from the crack density. With either there is no delamination, a thin ply cracks at the strength of a unidirectional laminate unless you use `in_situ_stack`, and the ultimate load of a coupon with free edges or a hole depends on the element size. `fiber_fracture_energy` removes that for a hole, where the fibres may then break across the net section only; it is checked against open-hole tension (5 % off) and compression tests (8 %), not against porous ones
- The failure envelopes (`FESolver.failure_envelope`) are of first-ply failure with all four edges of the coupon gripped: not the strength of a multidirectional laminate (`FESolver.ultimate_envelope` follows the failures to that), no free edge, no delamination, and no thermal residual stress unless you give a `delta_T`. With porosity that does not vary in the plane they are lamination theory with the FE path's criteria
- Thermal residual stress is linear thermoelastic under a uniform effective `delta_T` (FE path only); chemical shrinkage, viscoelastic relaxation and moisture swelling are not modelled, and only `AS4_3501_6_epoxy` ships with lamina CTEs
- Fatigue (log-linear S-N at R = 0.1) and hygrothermal knockdowns are screening-level, empirical path only. The opt-in Goodman mean-stress correction covers same-sign cycling only and is not calibrated against porous-laminate fatigue data; no porosity dependence of the S-N slope is shipped (`FatigueModel(porosity_slope=...)` takes the user's own)
- The NCR's recommended porosity disposition path uses illustrative void-content and knockdown bands (`DispositionPolicy`), not a cited standard; the released drawing / process specification governs
- Delamination: an explicit delamination can be placed at a ply interface (`Delamination`, `CompositeMesh(..., delaminations=...)`). The FE solve keeps its faces from interpenetrating (frictionless contact), reports the VCCT energy release rates G_I, G_II and G_III along the front (`FieldResults.crack_front`) and, when the material has interlaminar toughness (`G_Ic`, `G_IIc`, `bk_eta`; of the presets only `IM7_8552_epoxy` has them), the Benzeggagh-Kenane load factor at which growth starts (`FieldResults.fracture_load_factor`). It is linear fracture mechanics: the load factor is growth onset, and the load factor takes no buckling into account; the linear buckling analysis below gives the load at which a sublaminate buckles, but not the growth that drives. The growth analyses (`FESolver.delamination_growth`, `FESolver.fatigue_delamination_growth`) release the governing front nodes step by step on the same linear model: the critical load against the crack (stable or unstable), or the crack against the cycles by a Paris law normalized by the toughness at each front node, with coefficients you supply (none ship). No cohesive zone or R-curve, and the growth is resolved to the element length at the front. The DCB, ENF and MMB fracture specimens (`CompositeMesh.for_dcb` / `for_enf` / `for_mmb`, loading modes `'dcb'`, `'enf'`, `'mmb'`) reproduce the onset loads of Krueger's NASA benchmarks within 3 % (the reports' models are geometrically nonlinear, these linear); the multidirectional single-leg-bending benchmark matches its critical deflection to 4 % with the report's specimen dimensions but only to 7 % with those of its FE model figures, and the builders' default dimensions are a reading of ASTM D5528, D7905 and D6671 that was not checked against the standards. Planform fronts are staircases on the structured grid, so G scatters from node to node. `knockdown_decomposition` splits the FE knockdown into a porosity-only and a delamination-only part against the same pristine reference (two more solves); in a linear analysis an embedded delamination under in-plane load costs almost no stiffness, so its effect is in the fracture load factor. The app (sidebar "Delamination (FE)", Research tab "Defects") and `porosity-analyze --delamination` expose all of this, and the NCR summary reports a delamination's fracture margin (λ_c against a required load factor the user enters) with no recommended disposition path: no published acceptance numbers exist, so the MRB dispositions it. Initiation from an intact interface is screened by stress-based criteria only: the delamination mode of the FE Hashin criterion (`failure_criterion='hashin'`, at the ply Gauss points; see `FieldResults.failure_mode_maxima`) and the Brewer-Lagace (or Ye) criterion on the interface tractions averaged over one ply thickness (`delamination_onset`, `interface_tractions`), with an onset load factor. Both use porosity-degraded strengths: `sigma_2t` stands in for the through-thickness tensile strength and `tau_ilss` for the interlaminar shear strength unless `sigma_3t` and `tau_13` are set (no preset sets them); the free-edge stress they see is singular, so the averaged value depends on the averaging length and the mesh. Free-edge delamination has O'Brien's closed-form energy release rate (`obrien_edge_delamination`). The interface onset is in the app (opt-in) and, on request, in the JSON (`export_results(..., onset=...)`) and VTU (`to_vtu(..., onset=...)`) exports. Interface-clustered `penny` porosity is smeared porosity, not a delamination
- Porosity and interlaminar toughness: the toughness at each crack-front node is knocked down by the porosity at the crack plane (`FESolver.solve(..., toughness_knockdown=...)`, `ToughnessKnockdown`; `toughness_knockdown_factor` for screening without FE), so interface-clustered voids lower `G_c` where the crack runs. The default law `G_c = G_c0 exp(-b Vp)` has **uncalibrated** placeholder coefficients (`b_I = 6.2`, `b_II = b_III = 14` per unit `Vp`, two-point estimates from three studies, data up to `Vp = 0.05`); every result they change carries `toughness_uncalibrated = True`. The law never raises the toughness, so it ignores the rise of mode I propagation toughness with voids (fibre bridging) that some studies report. Pass your own coefficients, the linear law, a callable, or `None` for the pristine toughness
- **Flexural strength** was removed from the validation database in v1.1.1
  because 3-point bend failure involves mixed compression + interlaminar
  shear mechanisms that the Judd-Wright mode proxy cannot capture reliably
  (observed MAE 8-40% across papers)

## Citation

If you use PorosityFE in your research, please cite:

```bibtex
@software{elhajjar2026porosityfe,
  author = {Elhajjar, Rani},
  title = {{PorosityFE}: Porosity-Degraded Composite Laminate Analysis},
  year = {2026},
  url = {https://github.com/elhajjar1/PorosityFE},
  version = {1.2.0}
}
```

Related publication:
> Elhajjar, R. (2025). Fat-tailed failure strength distributions and manufacturing defects in advanced composites. *Scientific Reports*, 15, 25977. [DOI: 10.1038/s41598-025-06693-4](https://doi.org/10.1038/s41598-025-06693-4)

## References

- Judd & Wright (1978) - Voids and their effects on the mechanical properties of composites — an appraisal. *SAMPE Journal* 14(1), 10–14
- Mackenzie (1950) - The elastic constants of a solid containing spherical holes. *Proc. Phys. Soc. B* 63(1), 2–11
- Rice (2005) - Use of normalized porosity in models for the porosity dependence of mechanical properties. *J. Mater. Sci.* 40, 983–989
- Eshelby (1957) - The determination of the elastic field of an ellipsoidal inclusion
- Mura (1987) - Micromechanics of Defects in Solids
- Tsai & Wu (1971) - A general theory of strength for anisotropic materials
- Elhajjar (2025) - Fat-tailed failure strength distributions and manufacturing defects

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on reporting bugs, suggesting features, and submitting pull requests.

## License

MIT License. See [LICENSE](LICENSE) for details.
