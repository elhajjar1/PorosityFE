# Established methods

A method is on this page for one of two reasons. Either its effect of
porosity has been compared with tests on porous laminates, it is closer to
them than assuming that voids do nothing and it accounts for most of the loss they
show, or it is standard theory that assumes nothing further about porosity and is
checked against an exact solution or a published benchmark. Where one
quantity that a method gives falls short of this, its section says so. Everything
else is on the {doc}`research` page.

Being here does not mean that a method is accurate, or that all of it has been
checked: each section says how far off it was, which part has no test behind
it, and where not to use it. The errors are mean absolute errors of the
*share* of stiffness or strength kept, against each study's least porous
coupons, averaged over the sets of tests. Strengths in MPa are not compared: the
void-free strength is an input. All the tests are on carbon-fibre laminates.

The snippets below share this laminate: eight quasi-isotropic plies of
T800/epoxy with 3 % voids spread evenly.

```python
import dataclasses
from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField

angles = [0, 45, -45, 90, 90, -45, 45, 0]
material = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=8)
field = PorosityField(material, 0.03)                  # a fraction: 3 % voids
mesh = CompositeMesh(field, material, nx=30, ny=10, nz=8, ply_angles=angles)
fe = FESolver(mesh, material, field)
```

## Empirical strength knockdowns

**What it gives.** The share of its void-free strength that a laminate keeps
at its average void content, in tension, compression, in-plane shear,
interlaminar shear (ILSS) and transverse tension, by one of three laws:
Judd-Wright (exponential, the default), linear or power law.

```python
from porosity_fe import EmpiricalSolver

solver = EmpiricalSolver(mesh, material)
solver.get_failure_load('compression').knockdown       # 0.813
solver.get_failure_load('ilss').knockdown              # 0.741
```

On the command line it is the default analysis: `porosity-analyze --vp 0.03
--layup QI`.

**How far off it was.** Against 39 sets of published strength tests, with
points up to 13 % voids:

| Strength | Sets of tests | Error, Judd-Wright | Up to 5 % voids | Beyond |
|---|---|---|---|---|
| Tension | 7 | 8.9 % | 6.0 % | 15.5 % |
| Compression | 4 | 14.1 % | 8.1 % | 32.1 % |
| In-plane shear | 4 | 7.8 % | 9.6 % | 4.7 % |
| Transverse tension | 5 | 9.1 % | 5.4 % | 17.6 % |
| Interlaminar shear | 19 | 15.7 % | 8.8 % | 25.3 % |
| All | 39 | 12.7 % | 7.8 % | |

Assuming that voids do nothing is 25.0 % off over the same 39 sets. Tension does not meet the rule
of this page: the law and assuming no effect are both 8.9 % off there, because the law takes too
much off. The linear law is 18.1 % off over all sets and the power law 10.4 %.

In-plane shear and transverse tension take the highest coefficient that a study read from its paper
supports up to 5 % voids. Both were lowered in December 2026; before that they were above every study,
and transverse tension was further off (18.4 %) than assuming no effect.

The tension and compression coefficients were fitted to an earlier data file for the coupons
of Elhajjar (2025), which did not hold the points of the paper. Against the coupons themselves,
digitized from the paper's figure, the law is 8.3 % off in tension and 17.4 % in compression;
on the other sets 9.0 % (six sets) and 12.9 % (three).

**Which numbers were checked.** 36 of the 39 sets were read from the papers. On those
the law is 13.3 % off, and 8.0 % over the points up to 5 % voids, where assuming no effect is
13.1 % off. It is the closer of the two in every strength there but tension, where it takes too
much off. The other three sets are not checked against their papers; the
[README](https://github.com/elhajjar1/PorosityFE#validation) names the files.

**Where not to use it.**

- Beyond 5 % voids. The laws extrapolate there, and the solver warns. Of the 143
  strengths measured there 129 are above the default law, some far above it: quasi-isotropic coupons (Cinquin
  et al. 2007) 79 to 83 % of their compressive strength at 7.8 to 11 % voids, where the
  law gives 46 to 58 %, and two tape laminates (Gagauz et al. 2017) 69 and 61 % of their
  interlaminar strength, where it gives 54 and 39 %. But a satin-weave fabric (Goodwin
  et al. 1997) kept up to 0.15 less than the law, so it is not a safe estimate there.
- As if every laminate followed one coefficient. Fitted to each study on its own, the
  coefficient of interlaminar shear runs from 2 to 14 around the 10 used here, and in
  in-plane shear from no loss to the 6 in use
  ([What each study supports](theory/empirical.md#what-each-study-supports)).
  {func}`~porosity_fe.fit_knockdown` gives the one of your own coupons.
- With the power law in compression or interlaminar shear, where the answer matters: its
  built-in exponents there are a half and two thirds of what the studies average, so it loses
  too little strength in most of them.
- For glass-fibre laminates, or for transverse compression: no test here
  covers them.
- For laminates such as [±45] or [90] loaded in tension or compression along
  `x`. There the coefficient is scaled up, which is a {doc}`research` method.

Theory: [Empirical strength knockdown](theory/empirical.md#calibrated-coefficients).

## Ply and laminate stiffness

**What it gives.** The elastic constants of a porous ply, and the tensile, compressive,
transverse and shear moduli of a laminate made of it. The voids are long, run along the fibres,
are wider than high and thicken the ply; lamination theory adds up
the plies. The moduli are those of the porous laminate at its own thickness, as a test
measures them ([Long voids in the ply](theory/micromechanics.md#long-voids-in-the-ply-the-default)).

```python
from porosity_fe import compute_degraded_clt_moduli, degraded_ply

degraded_ply(material, 0.03).retention['E22']          # 0.951
degraded_ply(material, 0.03, void_shape=(10, 2, 1))    # voids twice as wide as high
compute_degraded_clt_moduli(material, angles, 0.03)    # Ex, Ey, Gxy in MPa
```

**How far off it was.** Nothing in it is fitted to tests on porous laminates:

| Modulus | Sets of tests | Error | Error of assuming no effect |
|---|---|---|---|
| Tensile | 5 | 2.3 % | 3.5 % |
| Compressive | 1 | 2.6 % | 9.1 % |
| Transverse tensile | 4 | 1.7 % | 4.2 % |
| Shear | 3 | 9.5 % | 11.3 % |

With `porosity_degradation='isotropic'`, for voids that replace resin (the default
before version 1.3), they are 3.1, 7.6, 2.1 and 9.1 %. With `'diluted'`, voids in the resin that thicken the plies,
they are 2.3, 1.8, 7.3 and 9.7 %: further off across the fibres than assuming no effect.

Cells with every fibre, the resin
and a void wider than the fibres meshed one by one agree with the default within 0.02
on the fibre, transverse and in-plane shear moduli up to 6 % voids, and within 0.04 on the shear moduli through the
thickness.

**Where not to use it.**

- With the ply thickness of a void-free laminate. The stiffness then comes out about
  1 % too low per 1 % voids; `porosity_degradation='isotropic'` is for that
  thickness.
- For the flexural modulus, most of whose loss the model misses: see
  [Flexural modulus and the flexure specimens](research.md#flexural-modulus-and-the-flexure-specimens).
- For the shear modulus without your own data. It does not meet the rule of this page: the model is a little
  closer than assuming no effect, but takes 2.6 % off on average where the tests lost 9.6 %. The sets
  disagree: one (Stamopoulos et al. 2016) lost
  21 % at 3.4 % voids where the model loses 3 %, another (Cinquin et al. 2007) 7 %
  at 5.9 % voids where it loses 8 %, and a third (Saenz-Castillo et al. 2019) nothing at 2.7 %, where it loses 3 %.
  Most of what the first two lost was gone by 1.6 % voids, which no rule here gives.
  `porosity_degradation='diluted'` takes 6.2 % off on average and is about as far off point by point (9.7 %).
- Through the thickness without the shape of your voids. The loss there depends on how flat they are: of the
  stiffness that ultrasound measures, 3 % voids take 9 % when they are round and 19 % with the default shape, three
  times as wide as high. One ultrasonic study found
  35 % at 7.1 % voids, where the default gives 37 % and the shape in the CT scans, 1.9 to 1, gives 28 %; another
  37 to 44 % at 6.5 %, where the default gives 34 %.

Theory: [Micromechanics](theory/micromechanics.md#long-voids-in-the-ply-the-default) and
{doc}`theory/laminate`.

## FE coupon solve and first-ply failure

**What it gives.** A 3-D finite-element solve of a coupon in tension,
compression or shear, with every element at its own void content: the
stiffness kept, the stresses, and the load at which the first ply fails by the
Tsai-Wu, Hashin or maximum stress criterion.

```python
result = fe.solve('compression')
result.knockdown                                       # stiffness kept, 0.968
result.interior_first_ply_failure_load_factor          # times the applied 1 % strain
```

Command line: `porosity-analyze --vp 0.03 --fe compression`.

**How far off it was.** `validate_porosity --fe --fe-first-ply` runs it on the tests of the
two sections above, each on its own specimen, with the voids spread evenly and
the Tsai-Wu criterion:

| Quantity | Sets of tests | Error |
|---|---|---|
| Moduli | 20 | 6.4 % |
| Strengths (first-ply failure) | 39 | 12.9 % |

By strength the errors are 12.5 % in tension, 14.1 % in compression, 7.8 % in
in-plane shear, 14.9 % in interlaminar shear and 9.1 % in transverse tension. Beyond 5 % voids
they grow as those of the empirical laws do. The ply strengths follow the empirical laws with the same coefficients,
so this shows that the FE path reproduces those laws. It is not an
independent check of them.

In tension the first-ply load falls short of the rule of this page: it is 12.5 % off, further than assuming
that voids do nothing (8.9 %). The law takes too much off there, and in the three laminates that crack before they
break the first ply to fail is a transverse one, which voids weaken more than the fibres.

**Where not to use it.**

- For the strength of a multidirectional laminate. The first ply to crack does
  not break it, which is why tension is further off here than with the
  empirical law. Following the failures to the ultimate load, as `validate_porosity --fe` does without that option,
  is a {doc}`research` method. In tension it is as far off as the empirical law and as assuming no effect, 8.9 %.
- As a tested answer to where voids do most harm, or what flat voids cost. The
  model predicts both, but the tests here report an average void content only.
- At the edges and the grips. The stress there depends on the mesh, so read
  the interior values.

The moduli have the weaknesses of the section above.

Theory: [Calibrated strengths](theory/failure.md#calibrated-strengths-the-default)
and {doc}`theory/fe`.

## Short-beam shear specimen

**What it gives.** The interlaminar shear test of ASTM D2344, with its supports
and load: the apparent shear strength and the stresses.

```python
from porosity_fe import short_beam_shear

beam = CompositeMesh.for_ilss(field, material, ply_angles=angles)
short_beam_shear(FESolver(beam, material, field).solve('ilss'), beam)
```

Command line: `--fe ilss`.

**How far off it was.** 14.9 % on 19 sets of interlaminar shear tests on porous
laminates, with the coefficient of the empirical knockdown; assuming no effect is 35.7 % off. Nine sets that go beyond
5 % voids (Bender, Bowles, Costa's tape, Gagauz, Goodwin, Jeong's polyimide and Olivier's first prepreg)
are 15 to 32 % off and the other ten 8.3 % on average.

**Where not to use it.** For a first-ply load closer than about 5 %: it moves by
that much with the mesh. The stresses right under the supports and the load do
not settle at all. And not to carry a strength from one thickness to another: the model has no
size effect, while tests have one ([Short-beam shear](theory/fe.md#short-beam-shear-ilss)). Compare
porous and sound coupons of the same thickness.

Theory: [Short-beam shear](theory/fe.md#short-beam-shear-ilss).

## Allowable porosity

**What it gives.** The largest average void content at which a laminate still
keeps the share of its strength that you require, for each kind of load and
each of the three laws.

```python
solver.allowable_porosity(0.9, 'ilss').Vp              # 0.0105: 1.05 % voids
solver.get_all_allowable_porosities(0.9)               # every strength and law
```

Command line: `porosity-analyze --required-knockdown 0.9`.

**How far off it was.** It is the empirical knockdown read the other way, so
the errors of that section apply. The void content it returns has not been
compared with tests on its own. The inversion matches the closed form of each
law to twelve digits.

**Where not to use it.**

- As a sharp limit. An error of 5 % in the interlaminar shear strength is worth
  0.5 % voids, half of the 1.05 % above.
- With one law only. For the same 90 % the linear law gives 1.11 % voids and
  the power law 2.31 %. Take the smallest, as the NCR summary does.
- In place of the drawing or the process specification, which remain the limit
  for accepting a part.

Theory: [Allowable porosity](theory/empirical.md#allowable-porosity).

## Coefficients fitted to your own data

**What it gives.** The coefficient of one of the three strength laws, fitted to
your own coupon tests, with its confidence interval.

```python
from porosity_fe import fit_knockdown

void_content = [0.004, 0.011, 0.019, 0.032, 0.047]     # fractions
ilss = [78.1, 72.4, 67.9, 59.6, 51.2]                  # MPa
fit = fit_knockdown(void_content, ilss, mode='ilss')
fit.coefficient, fit.interval                          # 9.7, (9.2, 10.3)
own = EmpiricalSolver(mesh, material, judd_wright_alpha=fit.as_override())
```

**How far off it was.** It is a least-squares line, and it matches SciPy and
the closed forms to nine digits. On the coupons of Elhajjar (2025), up to
11.5 % voids, it gives 2.64 (1.83 to 3.46) in compression (22 coupons) and 1.12 (0.38
to 1.86) in tension (29). The built-in coefficients, 6.9 and 3.9, are above both
intervals ([Calibrated coefficients](theory/empirical.md#calibrated-coefficients)).

**Where not to use it.** The interval is the scatter of your coupons about the
law. It does not say that the law has the right form. Do not use the fit beyond
the largest void content you tested, or for another material or kind of load.

Theory: [Calibrating a new material](theory/empirical.md#calibrating-a-new-material).

## Thermal residual stress

**What it gives.** The stress that a temperature change, such as the cool-down
from cure, leaves in each ply, alone or under a load. The first-ply load then
counts it.

```python
as4 = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=8)
porous = PorosityField(as4, 0.02)
plate = CompositeMesh(porous, as4, nx=30, ny=10, nz=8, ply_angles=angles)
cooled = FESolver(plate, as4, porous)
cooled.solve('thermal', delta_T=-150.0).residual_stress_local            # MPa
cooled.solve('tension', applied_strain=0.005, delta_T=-150.0)            # with a load
```

Command line: `porosity-analyze --material AS4_3501_6_epoxy --vp 0.02
--envelope Nx-Ny --delta-t -150`.

**How far off it was.** The ply stresses are within 1 % of lamination theory in
void-free cross-ply, angle-ply and quasi-isotropic laminates, and within 0.3 %
in a cross-ply with 2 and 5 % voids. The cross-ply value is also a closed form,
47.6 MPa for 150 K in T800/epoxy with typical expansion coefficients. No
residual stress measured in a porous laminate is compared.

**Where not to use it.**

- For anything but a linear, elastic laminate with one temperature change. Cure
  shrinkage, relaxation during the cool-down and moisture are left out, so
  treat the temperature change as an effective value.
- As a test of how voids change the thermal expansion of a ply. It is taken as
  that of the void-free ply. In theory that is exact for the default, voids in a ply that is one
  material across its fibres, and within 2.5 % at 5 % voids for voids that replace resin; no
  measurement is compared.
- For a preset without expansion coefficients. Only `AS4_3501_6_epoxy` has
  them; for the others give your own.
- For an unsymmetric laminate that warps by more than a small part of its
  thickness.

Theory: [Thermal and cure residual stress](theory/thermal.md#verification).

## Combined in-plane loading

**What it gives.** The stiffness, the strains and the ply stresses of a laminate
under any combination of the in-plane loads `Nx`, `Ny` and `Nxy`.

```python
response = fe.in_plane()
response.results(resultants=(200.0, 100.0, 0.0)).max_failure_index       # N/mm
```

**How far off it was.** With the voids spread evenly in the plane the stiffness
and the ply stresses are those of lamination theory, to nine digits or better,
with and without voids. The errors of the ply stiffness apply.

**Where not to use it.**

- Where a free edge or a delamination governs. All four edges are held, and a
  delaminated mesh is refused.
- For the load at which a porous laminate fails under several loads at once: see
  [First-ply-failure envelopes](research.md#first-ply-failure-envelopes).

Theory: [Combined in-plane loading](theory/fe.md#combined-in-plane-loading-and-failure-envelopes).

## Open-hole stress concentration

**What it gives.** How much higher the stress is at the edge of a hole than far
from it, in the open-hole tension and compression coupons of ASTM D5766 and
D6484, and the stress across the net section.

```python
from porosity_fe import open_hole_analysis

plate = CompositeMesh.for_open_hole(field, material, hole_diameter=6.0,
                                    ply_angles=angles)
hole = open_hole_analysis(FESolver(plate, material, field).solve('tension'), plate)
hole.stress_concentration, hole.reference_stress_concentration           # 3.07, 3.09
```

Command line: `porosity-analyze --fe tension --open-hole 6`.

**How far off it was.** The reference is Lekhnitskii's solution for a hole in an
orthotropic plate with a correction for the finite width. All of these are
without voids:

| Laminate | Reference | Default mesh | Finest mesh tried |
|---|---|---|---|
| Isotropic plate | 3.094 | 3.045 (−1.6 %) | |
| Quasi-isotropic, 8 plies | 3.094 | 3.067 (−0.9 %) | |
| Cross-ply, 4 plies | 5.49 | 5.07 (−8 %) | 5.488 |
| Unidirectional | 7.39 | 6.4 (−13 %) | |

**Where not to use it.**

- As a strength. The strength of a coupon with a hole is a {doc}`research`
  method, with the fracture energy of the fibres as with the Whitney-Nuismer
  factors.
- On the default mesh for a laminate far from quasi-isotropic. Raise
  `n_circumferential` and `n_radial`.

Theory: [Open-hole coupons](theory/fe.md#open-hole-coupons).

## Energy release rates and fracture specimens

**What it gives.** The energy that an explicit delamination releases as it
grows, split into opening (I), sliding (II) and tearing (III), at every point of
its edge. The three fracture tests, DCB (ASTM D5528), ENF (D7905) and MMB
(D6671), are ready-made specimens.

```python
im7 = MATERIALS['IM7_8552_epoxy']                      # has a measured toughness
solid = PorosityField(im7, 0.0)
dcb = CompositeMesh.for_dcb(solid, im7)
opened = FESolver(dcb, im7, solid).solve('dcb', applied_load=50.0)
opened.crack_front.G_I                                 # N/mm, along the front
opened.interior_fracture_load_factor * 50.0            # load at which it grows, N
```

Command line: `--delamination ellipse:11:25:10:12:8` puts a delamination in the
coupon.

**How far off it was.** All of these are without voids:

| Check | Difference |
|---|---|
| DCB, ENF and MMB, load or opening at which the crack grows, against NASA's benchmarks | within 3 % |
| Multidirectional single-leg bending, against NASA's benchmark | 4 % with the report's specimen dimensions, 7 % with those of its model figures |
| DCB, against beam theory | 1.2 % |
| Circular crack in a block, against the exact solution, average along the front | 6 % at the nominal radius, 0.3 % at the radius that was meshed |

**Where not to use it.**

- For the load at which a delamination grows in a porous laminate. Voids enter
  the energy through the ply stiffness only, but that load also needs the
  toughness of the porous laminate. The law `solve` uses for it by default has
  placeholder coefficients and is a {doc}`research` method. Pass
  `toughness_knockdown=None` (`--toughness-knockdown none`) for the void-free
  toughness.
- For one point of a curved delamination. Its edge follows the mesh in steps,
  and the energy scatters between 0.79 and 1.43 of the exact value around a
  circular crack. Read the average.
- For the default specimen sizes as those of the standards: they were not
  checked against the ASTM texts.

Theory: [NASA benchmarks](theory/delamination.md#nasa-benchmarks) and
[Verification](theory/delamination.md#verification).

## Material cards for another solver

**What it gives.** The stiffness and the strengths of the porous ply as Abaqus
keywords or Nastran `MAT8` / `MAT9` entries, with one material for each void
content among the plies, and the ply table.

```python
from porosity_fe import material_cards, write_material_cards

print(material_cards(material, 0.03, ply_angles=angles))                 # Abaqus
write_material_cards('plate.bdf', material, field, ply_angles=angles)    # Nastran
```

Command line: `porosity-analyze --vp 0.03 --material-cards nastran`.

**How far off it was.** This is an export and adds no model of its own: the
numbers are those an element of the FE coupon has at that void content, and the
errors given for the ply stiffness and for the FE coupon apply. The tests read
the numbers back from the text of the files. None of the files has been run in
Abaqus or Nastran here.

**Where not to use it.**

- As allowables. The strengths are averages from the calibrated laws; apply
  your own margins, or write the void-free ones with `strengths='pristine'`.
- For the through-thickness constants of a card for solid elements, where they
  matter, without the shape of your voids: they depend on it
  ([Ply and laminate stiffness](#ply-and-laminate-stiffness)).
- For the thermal expansion of the porous ply: the card has that of the
  void-free one.
- For a hybrid laminate in one call. Write the cards of each of its materials.

Theory: [Micromechanics](theory/micromechanics.md#long-voids-in-the-ply-the-default) for
the stiffness and [Calibrated strengths](theory/failure.md#calibrated-strengths-the-default)
for the strengths.
