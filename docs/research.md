# Research methods

A method is on this page when its answer for a porous laminate rests on an
assumption about voids that no test here has checked, when the tests do not bear
it out (it accounts for less than half of the loss they show), when it has only been compared with void-free laminates, or when its
coefficients are placeholders. It may well be right. It is not, on its own, a basis
for accepting a part. The other methods are on the {doc}`established` page.

Three kinds of evidence are kept apart below: a check against theory shows that
the equations are solved correctly, a comparison with void-free tests that they
describe the failure, and only a comparison with tests on porous laminates that
they describe what the voids do. For the last, the error of assuming that voids do
nothing is given beside the error of the method, from the same data points.

Most of these methods are options you have to ask for. Three work without being
asked: the layup scale of the empirical path, with a warning; the placeholder
toughness law, once a delamination, toughness data and voids are present; and
the reading of the strength laws at the local void content, whenever the voids of
a finite-element model are not spread evenly.

The Python lines continue from this model, an eight-ply quasi-isotropic IM7/8552
laminate with 3 % voids:

```python
import dataclasses

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField

angles = [0, 45, -45, 90, 90, -45, 45, 0]
ply = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=8, t_ply=0.125)
field = PorosityField(ply, 0.03)
mesh = CompositeMesh(field, ply, nx=30, ny=10, nz=8, ply_angles=angles)
fe = FESolver(mesh, ply, field, ply_angles=angles)
```

## First-ply-failure envelopes

The outline of the in-plane loads `Nx`, `Ny` and `Nxy` at which the first ply
fails, beside the outline of the void-free laminate.

```python
envelope = fe.failure_envelope(('Nx', 'Ny'))
envelope.axes['-Nx']['retention']                        # compression, 0.812 of the void-free laminate's
```

or `porosity-analyze --envelope Nx-Ny`.

- **Checked against theory.** For a void-free unidirectional ply the outline is the
  closed form of the maximum stress and Tsai-Wu criteria, and the ply stresses
  behind it are those of lamination theory
  ([Combined in-plane loading](established.md#combined-in-plane-loading)).
- **Compared with porous laminates.** Along the single loads only, where it is the
  FE coupon solve.
- **Not checked.** Any point with two loads at once. No test measures how voids lower
  the transverse compressive strength either; it takes the coefficient of in-plane
  shear. The outline is not the strength of a multidirectional laminate, which
  carries more after its first ply cracks.
- **What would settle it.** Off-axis or biaxial tests, transverse compression among
  them, of one material at several void contents.

Theory: [Combined in-plane loading](theory/fe.md#combined-in-plane-loading-and-failure-envelopes).

## Progressive failure and ultimate load

Follows the ply failures after the first one, taking away the stiffness each
failure costs, up to the highest load the laminate carries.

```python
path = fe.progressive_failure(resultants=(1, 0, 0))      # tension, gripped edges
path.first_ply_stress, path.ultimate_stress              # 321, 742 MPa
path.retention                                           # 0.890 of the void-free laminate's
fe.ultimate_envelope(('Nx', 'Ny'))                       # the same around a plane of loads
```

or `porosity-analyze --progressive tension`.

- **Checked against theory.** Every step of the load path of five laminates
  under five loads matches an independent lamination-theory calculation to
  $10^{-9}$.
- **Compared with porous laminates.** In tension only: 8.9 % off over seven
  datasets, against 12.5 % for first-ply failure. Assuming that voids do nothing to the
  ultimate load is 8.9 % off as well, because the tension coefficient takes too much off, so
  these tests do not show that the method predicts what voids cost. All of the gain on
  first-ply failure comes from the three laminates that crack early, a cross-ply
  (`rojek_2019`) and two of ten plies at four angles (`elhajjar_2025`, `liu_2018_md`). In compression, shear and
  transverse tension following the failures changes nothing for the better.
- **Not checked.** Ultimate loads under combined loads, and where the voids sit:
  with the voids clustered at the midplane the T800 laminate of the theory page keeps 0.977 of its
  ultimate load and 0.716 of its first-ply load, which no dataset tests. What a cracked ply
  keeps of its stiffness is an assumption. With gripped edges it hardly matters;
  for the coupon with free edges of the theory page it moves the ultimate load
  from 664 to 826 MPa, and that load falls further as the mesh is refined.
- **What would move it.** Tension tests to failure of porous multidirectional
  laminates that crack well before they break, at several void contents, with the
  load at first cracking recorded as well as the ultimate load.

Theory: [Progressive failure](theory/failure.md#progressive-failure-ultimate-load).

## Crack density in progressive failure

Replaces that assumed fraction. A cracked ply is loaded again by its neighbours
between its cracks, so it goes on carrying load and cracks further as the strain
grows.

```python
path = fe.progressive_failure(resultants=(1, 0, 0), matrix_cracking='density')
path.crack_density                                       # cracks per mm, by element
```

or `porosity-analyze --progressive tension --progressive-cracking density`.

- **Checked against theory.** The stiffness kept is within 0.03 (opening) and
  0.04 (shear) of finite-element cells with explicit cracks.
- **Compared with tests that are not on porous laminates.** The load at each
  measured crack density of three AS4/3501-6 $[0/90_n]_s$ laminates is about 6 %
  off, once the cracking strength of each laminate is given. The modulus of a
  cracked glass/epoxy $[0/90_3]_s$ laminate is 8 % too high.
- **Not checked.** Crack densities in porous laminates: none is in the database.
  The tension datasets on porous laminates cannot tell this method from the
  assumed fraction: 8.8 and 8.9 % off. They differ in what voids cost,
  because a cracked ply holds a share of its transverse strength, which voids
  lower more than the fibres' strength: the laminate of this page keeps 0.885 of its
  ultimate load instead of 0.890.
- **What would move it.** Crack counts against load, from edge replicas or X-rays,
  on cross-ply tension coupons of the same laminate with and without voids.

Theory: [Progressive failure](theory/failure.md#progressive-failure-ultimate-load),
"Crack density instead of an assumption".

## Open-hole strength

The strength of a coupon with a hole. The main route is progressive failure with
fibres that take a measured energy to break across the net section:

```bash
porosity-analyze --material IM7_8552_epoxy --vp 0.03 --t-ply 0.125 \
    --layup "[90/0/45/-45]_s" --configs uniform_spherical \
    --fe tension --open-hole 6 --fiber-fracture-energy 81.5     # a quarter of an hour
```

The other is the stress at a characteristic distance from the hole (Whitney and
Nuismer): `--point-stress-distance`, or
{meth}`OpenHoleAnalysis.notched_strength <porosity_fe.OpenHoleAnalysis.notched_strength>`
with the unnotched strength you give. The stress concentration itself is standard
theory and is not on this page.

- **Compared with tests that are not on porous laminates**, with nothing fitted.
  Tension: 5.2 % off on average for five hole sizes in IM7/8552. Compression:
  8.0 % for six IM7/8552 coupons with the lower of two published energies, 10 %
  with the higher. Those figures are for a mesh of 12 x 12 elements per quarter;
  the command uses 8 x 8 and reads 5 to 7 % higher in tension, up to 10 % in
  compression. The published tests were modelled with one repeat of the laminate, or
  half of it, held flat at the mid-plane; the command has no such option, so give it a
  whole symmetric layup.
- **Not checked.** The effect of voids. The model says that 3 % voids leave 0.94
  of the open-hole strength in tension and 0.85 to 0.88 in compression, against
  0.88 and 0.81 without a hole. It takes the fracture energy as the same at every
  void content; if voids lower it, the loss is larger. The stress-at-a-distance
  route has not been compared with tests here at all.
- **Also assumed.** The fibres break across the net section only, and nothing
  splits or delaminates at the hole.
- **What would move it.** Open-hole tension and compression strengths of one
  laminate at several void contents, with the unnotched strengths of the same
  panels. {doc}`theory/failure` has the void-free side; the improvement plan names
  a 1993 study by Rubin and Jerina with open-hole compression up to 15 % voids
  that is not open access.

Theory: [Strength of a coupon with a hole](theory/failure.md#strength-of-a-coupon-with-a-hole)
and [Open-hole coupons](theory/fe.md#open-hole-coupons).

## In-situ strengths

A ply held between plies of other angles cracks later than on its own, the more so
the thinner it is. This raises its transverse tensile and in-plane shear strength
to the values it has in the laminate.

```python
from porosity_fe import in_situ_stack

laminate = in_situ_stack(ply, angles, shear_nonlinearity=2.98e-8)
# `laminate` in place of `ply` in PorosityField, CompositeMesh and FESolver
```

or `porosity-analyze --in-situ 2.98e-8` with one of the finite-element options or
`--material-cards`. The
material needs its toughness, which of the presets only `IM7_8552_epoxy` has.

- **Checked against a publication.** The four in-situ strengths of IM7/8552 in
  Camanho, Maimí and Dávila (2007) come out to 0.1 MPa. That checks the formulas,
  not the laminates.
- **Compared with tests that are not on porous laminates.** The 90° blocks of
  three AS4/3501-6 laminates crack at 97, 77 and 66 MPa for 0.25, 0.51 and
  1.02 mm. With a toughness chosen to give the first, the other two come out 17
  and 37 % too high. Do not count on it for blocks of more than two or three
  plies.
- **Not checked.** How voids change an in-situ strength. They are given the same
  factor as the ply's own strength; no data say whether they should. The formulas
  rest on the toughness of the ply, which is not lowered by voids here.
- **What would move it.** The load at first cracking of cross-ply laminates with
  90° blocks of different thickness, at two or more void contents.

Theory: [In-situ strengths](theory/failure.md#in-situ-strengths).

## Fibre kinking (LaRC04)

A failure criterion that takes fibre compression as kinking: slightly misaligned
fibres rotate under load until the matrix between them fails in shear. The
compressive strength of a porous ply then follows from its shear strength and
shear stiffness, and is not an input.

```python
kink = FESolver(mesh, ply, field, ply_angles=angles, failure_criterion='larc04')
kink.solve('compression').failure_mode_maxima['fiber_c']      # the kinking index
```

or `porosity-analyze --fe compression --fe-criterion larc04`.

- **Checked against theory.** The constants of a worked example in the NASA
  reports, and the biaxial-compression envelope of the 2005 report to 1.5 %.
- **Compared with porous laminates.** Compression, over four datasets: 12.8 % off,
  with no coefficient fitted to compression tests. With the compression
  coefficient in use the empirical path is 14.1 % off and the finite-element path 14.1 %. By
  dataset: 19.3 % (`nettles_2013`), 4.5 % (`uhl_1988`), 11.4 % (`elhajjar_2025`)
  and 16.1 % (`cinquin_2007_qi`). Assuming that voids do nothing is 22.1 % off on
  average, and further off on each of the four, though not by much on the last three (7.5, 14.3
  and 18.2 %), whose coupons lost little for their void content. The compression law is
  further off than that on those three. This is the strongest evidence on
  this page, and the only one of these methods that predicts one kind of strength
  from another.
- **Not checked.** Transverse compression, which it judges on an inclined fracture
  plane with friction, and combined loads: no dataset has either. With in-situ
  strengths a ply kinks above its own compressive strength, which has not been
  compared with tests.
- **Taken for granted.** That voids shrink the whole shear curve as they lower the shear
  strength. If they left its curved part alone, IM7/8552 would lose 1 % of its compressive
  strength at 3 % voids, not 13 %.
- **What would move it.** For fibre compression, shear curves of porous $[\pm45]$ coupons up to failure,
  and more laminates: the figure rests
  on four datasets. For the rest, off-axis
  and transverse compression tests on porous unidirectional plies.

Theory: [LaRC04 (fibre kinking)](theory/failure.md#larc04-fibre-kinking).

## Hybrid laminates

**What it gives.** An FE analysis in which every ply has its own material and
thickness, such as glass plies on a carbon laminate or thin plies inside thick
ones. Each element takes the stiffness, the strengths and the thermal expansion
of its ply.

```python
from porosity_fe import parse_ply_stack

stack = parse_ply_stack('glass_epoxy@0.2, T700_epoxy*4@0.125, glass_epoxy@0.2',
                        MATERIALS)
mixed = PorosityField(stack, 0.02)
hybrid = CompositeMesh(mixed, stack, nx=30, ny=10, nz=6,
                       ply_angles=[0, 45, -45, -45, 45, 0])
FESolver(hybrid, stack, mixed).solve('tension').effective_modulus        # MPa
```

Command line: `--fe tension --plies
"glass_epoxy@0.2,T700_epoxy*4@0.125,glass_epoxy@0.2"`.

**How far off it was.** A stack of identical plies gives the results of the
single material. The modulus of a unidirectional carbon and glass laminate
equals lamination theory to six digits, without voids and with 3 %, and that of
a cross-ply of thick and thin plies to 0.02 %. A quasi-isotropic hybrid on a
20 mm wide coupon is 0.7 % below it, because of its free edges. The residual
stress along the fibres matches within 0.1 %. No test on a hybrid laminate,
porous or not, is compared.

**Where not to use it.**

- For the strength that voids cost a glass ply, without your own data. The
  coefficients come from tests on carbon-fibre laminates.
- For voids that gather in one of the two materials. The void content is one
  profile through the whole laminate.
- For a weak bond between two materials. The weaker of the two sides is taken to
  govern, but the interface itself can be weaker than both.

The empirical knockdowns refuse a hybrid laminate.

Theory: [Hybrid laminates](theory/fe.md#hybrid-laminates).

## Flexural modulus and the flexure specimens

The flexural modulus of a porous laminate, from lamination theory or from the three-
and four-point flexure tests of ASTM D7264 with their supports and loads.

```python
bar = CompositeMesh.for_flexure(field, ply, ply_angles=angles)
FESolver(bar, ply, field, ply_angles=angles).solve('flexure_3pt').effective_modulus    # MPa
```

or `porosity-analyze --fe flexure_3pt`.

- **Checked against theory.** Without voids the specimen's modulus is within 0.2 % of
  lamination theory for a unidirectional beam, and 1.1 % below it for a
  quasi-isotropic one, because its free edges are softer.
- **Compared with porous laminates.** Seven sets of flexure tests: 11.9 % off, where
  assuming that voids do nothing is 14.8 % off, and closer in each of the seven. But
  the coupons lost 12.1 % of their modulus on average and the model loses 2.5 %, so
  it misses most of the effect. Softer resin, shear in short spans and flat voids are
  far too small to explain the rest; laminates that thicken by more than their voids
  have the right size for two of the four unidirectional sets, and nothing here
  explains the three cross-ply ones
  ([What is left of the flexural modulus](theory/micromechanics.md#what-is-left-of-the-flexural-modulus)).
- **Not checked.** The four-point procedure on a porous laminate. Flexural strength was
  taken out of the database: the strength laws were 8 to 40 % off there.
- **What would settle it.** Flexure and tension tests on the same panels with the
  thickness and the fibre content of each coupon on record.

Theory: [Flexure](theory/fe.md#flexure).

## Linear buckling

**What it gives.** The load at which a flat coupon buckles in compression or
shear, and the shape it takes. Voids lower the load through the stiffness of
the plies, and most where they are near the surfaces.

```python
buckled = fe.buckling('compression')
buckled.critical_strain, buckled.critical_stress       # 0.0006, 34 MPa
```

Command line: `porosity-analyze --vp 0.03 --buckling compression`.

**How far off it was.** A void-free unidirectional strip in compression buckles
within 0.4 % of the exact load of a column with these supports. Two plies over a
20 mm delamination buckle 4 % below the estimate for a clamped plate, which is
expected, because the laminate under them gives way a little. Shear buckling has
no such check. No buckling test on a porous laminate is compared.

**Where not to use it.**

- For how much buckling load voids cost, on its own. Buckling follows the
  bending stiffness, and the model misses most of the loss of flexural modulus
  that tests show ([above](#flexural-modulus-and-the-flexure-specimens)).
  The loss given here, 1.4 to 8 % for a cross-ply strip with 4 % voids, is
  probably too small. It is against a void-free strip of the same thickness; a
  part that is thicker because of its voids gets some of it back.
- For a part with an initial imperfection, for the load after buckling, or with
  a residual stress. The analysis is linear.
- For the growth of a delamination that buckles.

Theory: [Linear buckling](theory/fe.md#linear-buckling).

## Porosity-dependent toughness and the delamination margin

Lowers the interlaminar toughness by the void content at the crack front, and
gives the multiple of the load at which a delamination starts to grow. The NCR
summary sets that against the load factor you require.

```python
from porosity_fe import ToughnessKnockdown

beam = dataclasses.replace(ply, n_plies=24)              # a mode I beam (DCB), 3 % voids
voids = PorosityField(beam, 0.03)
dcb = CompositeMesh.for_dcb(voids, beam, crack_length=30.0, ny=1, plane_strain=True)
solver = FESolver(dcb, beam, voids, ply_angles='UD')
result = solver.solve('dcb', applied_load=10.0)
result.fracture_load_factor                              # growth starts at this many times 10 N
result.crack_front.toughness_uncalibrated                # True: the placeholders
own = ToughnessKnockdown(b_I=4.0, b_II=10.0)             # your coefficients
solver.solve('dcb', applied_load=10.0, toughness_knockdown=own)
solver.solve('dcb', applied_load=10.0, toughness_knockdown=None)      # the void-free toughness
```

or, for a delamination in the coupon,
`porosity-analyze --delamination ellipse:11:25:10:12:8 --toughness 0.212 0.774 2.1`.
{func}`~porosity_fe.toughness_knockdown_factor` and the empirical modes
`mode_I_toughness` and `mode_II_toughness` give the same law without a model.

- **Compared with porous laminates.** The law, not the margin: 22.5 % off over ten
  entries of eight toughness datasets, where assuming that voids do nothing is 27.4 %
  off and closer on four of the ten. The coefficients ($b_\text{I} = 6.2$,
  $b_\text{II} = 14$) are placeholders from two-point estimates in three of those
  studies, so this is a consistency check. The studies contradict each other. The
  toughness falls in some, holds or rises with voids in others, and the coefficient
  fitted to each study alone runs from -62 to +18.6.
- **Not checked.** The load at which a delamination in a porous laminate starts to
  grow. The law cannot raise the toughness, and it does not know the size, the
  shape or the position of the voids next to the crack, which the studies say
  matter.
- **What would move it.** Mode I and mode II tests (DCB and ENF, from a precrack) on
  one material at four or more void contents up to 5 %, with the void content at
  the crack plane measured. With your own coefficients the `toughness_uncalibrated`
  mark goes away; the energy release rates behind the margin are established.

Theory: [Porosity and toughness](theory/delamination.md#porosity-and-toughness) and
[Delamination load factor](theory/uncertainty.md#delamination-load-factor), the band
the scatter of the toughness puts on it.

## Delamination growth, static and fatigue

Carries on from the load at which a delamination starts to grow: releases the front
nodes that govern, solves the longer crack, and repeats. Under load cycles the growth
per cycle follows a Paris law with your coefficients.

```python
from porosity_fe import ParisLaw

growth = solver.delamination_growth('dcb', max_steps=5, applied_load=10.0)
growth.crack_lengths, growth.critical_load               # mm, N
law = ParisLaw(C=0.05, m=6.0)                            # mm per cycle; illustration only
fatigue = solver.fatigue_delamination_growth('dcb', law, max_steps=5, applied_load=30.0)
fatigue.crack_lengths, fatigue.cycles
```

or `--delam-growth 10`, with `--paris 0.05 6 --fatigue-peak 0.5` for fatigue, added
to the `--delamination` command.

- **Checked against theory.** A double-cantilever beam grown from 30 to 40 mm
  follows beam theory: the critical load times the corrected crack length is
  constant to 0.14 %, at 0.8 % above the level of the theory. The end-notched beam
  turns from unstable to stable growth where beam theory says it does. On a straight
  front the cycles match the integrated growth law to round-off.
- **Not checked.** Any measured growth, with or without voids. Voids enter through
  the ply stiffness and the toughness at the front, by the law above. That the growth
  coefficients themselves do not change with voids is an assumption, and the two studies the
  delamination plan lists do not settle it: in one the fatigue growth curves did not
  change with voids, in the other the energy release rate at which growth starts
  within $10^6$ cycles was halved. The model has not been run against either.
- **Left out.** The rise of the toughness as the crack grows (fibre bridging), and
  growth driven by buckling, which governs compression after impact.
- **What would move it.** For static growth, the whole load-displacement record of
  DCB and ENF tests on porous laminates. For fatigue, DCB and ENF growth rates at
  several void contents, each beside the static toughness of the same panel.

Theory: [Growth by node release](theory/delamination.md#growth-by-node-release).

## Interface onset and free-edge delamination

The stresses on the ply interfaces, the load at which they would start a
delamination where there is none yet (Brewer and Lagace, or Ye), and O'Brien's
energy release rate for a delamination growing from a free edge.

```python
from porosity_fe import delamination_onset, obrien_edge_delamination

onset = delamination_onset(fe.solve('tension'), mesh, ply)
onset.onset_load_factor, onset.critical_interface
obrien_edge_delamination(ply, angles, [2, 4], strain=0.004).G      # N/mm
```

- **Checked against theory.** The interface stresses balance the ply forces of
  lamination theory: 12 % low on the finest of three meshes, 0.3 % when the two
  finest are extrapolated.
- **Checked against a publication.** For O'Brien's edge-delamination specimen,
  void-free, the free-edge formula gives 0.135 N/mm at the measured onset strain
  against his 0.137. The formula takes the void-free stiffness, so voids do not
  enter it.
- **Not checked.** The load at which a delamination starts, against any test. In a
  porous laminate it reads the interlaminar strengths at the void content of the
  interface: the shear strengths with the short-beam coefficient, the
  through-thickness tensile strength with one of its own, 10.0. No dataset measures
  that strength. The two series the theory pages quote, both on curved beams, lost more than the
  coefficient gives: 0.50 kept at 6.0 % voids against 0.55 (Aratama et al. 2017), and 0.53 and
  0.52 at 5.0 and 5.8 % against 0.64 and 0.59 (Patlolla et al. 2012). Unless you give your own, it starts
  from the transverse strength of the ply. At a free edge the result also depends on
  the averaging length.
- **What would move it.** Curved-beam tests for the through-thickness tensile
  strength and V-notch tests for the interlaminar shear strength, at several void
  contents, and the load at which the edges of porous tension coupons delaminate.

Theory: [Interlaminar stresses and delamination onset](theory/failure.md#interlaminar-stresses-and-delamination-onset).

## Where the voids are, and their shape

Gives the finite-element model the void content point by point: clustered through
the thickness or at the ply interfaces (`distribution=`), a measured map in the
plane, a map with zones, or a seeded random one of a given scatter and correlation
length. The voids can be flatter or rounder than the default (`void_shape=`). The uncertainty study
solves the coupon once per random map. Every comparison with tests in this project
takes the default shape, spread evenly.

```python
from porosity_fe import fe_porosity_uncertainty

patchy = PorosityField.random(ply, 0.03, cov=0.5, correlation_length=5.0, seed=1)
study = fe_porosity_uncertainty(ply, 0.03, 'compression', cov=0.5, correlation_length=5.0,
                                n_samples=5, seed=1, ply_angles=angles)
study.summary()['statistics']
```

or `porosity-analyze --fe-uq compression --porosity-cov 0.5 --correlation-length 5`.
A measured map comes in with `PorosityMap.from_csv` and `PorosityField.from_map`, a void
content measured ply by ply or slice by slice with `PorosityField.from_profile`.

- **Checked against theory.** Over 300 draws the maps have the requested mean and
  scatter within 3 and 5 %, and the requested correlation within 0.03.
- **Not checked.** That the strength follows the void content at each point. The laws
  were fitted to the average void content of coupons, and the datasets report
  nothing else, so the dependence on where the voids are is a prediction of the
  model, in the plane and through the thickness alike. In the documented example 30
  random maps average 19 % below evenly spread voids in compression, with local
  void contents up to 13 % where the laws were fitted up to 5 %. Part of that is
  probably counted twice, since the coupons behind the laws were not uniform
  either. The stiffness hardly depends on the arrangement.
- **Where it was tried and did worse.** Zhu et al. (2026) saw the voids of their
  vacuum-bag laminates between the plies and near mid-thickness. The short-beam
  strengths of the five laminates span 12 %; the model gives 32 % with the voids spread
  evenly, about 40 % at the interfaces and 50 % or more at the midplane. Each laminate is a
  different mix of plies, so this is a hint, not a test.
- **A case where the void content does not order the strengths.** Zhang et al.
  (2026)[^zhang] cured one plain-weave carbon/epoxy prepreg in a vacuum bag on four
  schedules. The bending strengths are 611, 558, 475 and 538 MPa at 0.85, 1.73, 2.08 and
  2.80 % voids: the weakest laminate is in the middle. Its voids were the smallest and
  by far the most numerous; the voids of all four sat between the plies and in the
  resin pockets where the tows cross. With one panel per schedule and the voids measured
  on a small piece beside the coupons, this describes; it does not test. It is not in
  the validation database.
- **Mind the mesh.** Strengths with the voids at the interfaces need about four element
  layers per ply; the default is one
  ([Through-thickness profiles](theory/porosity.md#through-thickness-profiles)).
- **What would move it.** Coupons scanned (C-scan or CT) before they are broken, so
  that the load and the place of failure can be set against the map, for patchy and
  even porosity of the same average.

Theory: [In-plane maps](theory/porosity.md#in-plane-maps),
[Random porosity fields](theory/uncertainty.md#random-porosity-fields) and
[FE uncertainty over random fields](theory/uncertainty.md#fe-uncertainty-over-random-fields).

## Discrete voids and their stress concentration

Places single ellipsoidal voids in the laminate, and gives the stress concentration at
the surface of one for each kind of load.

```python
from porosity_fe import VoidGeometry

void = VoidGeometry(center=(25.0, 10.0, 0.5), radii=(4.0, 3.0, 0.2))
void.stress_concentration_factor()                       # {'tension': ..., 'ilss': ...}
PorosityField(ply, 0.01, discrete_voids=[void])          # 1 % voids and this one
```

- **Checked against theory.** The stress concentration is the exact solution for a
  cavity in a uniform isotropic material, and matches the textbook values for a
  sphere (Goodier), a round hole (Kirsch) and an elliptic one (Inglis).
- **Not checked.** What a single void does to the strength of a laminate. The fibres
  around it are not in the stress concentration, and its effect fades with distance
  by an assumed exponential. It appears in the map of local knockdown of the
  empirical path only; the failure load does not include it. In the finite-element
  path the void enters by the volume it fills, so one smaller than the elements adds
  its small volume and no stress concentration; a larger one has a staircase outline,
  and the load at first failure beside it depends on the mesh
  ([Discrete voids](theory/porosity.md#discrete-voids)).
- **What would move it.** Strengths of coupons with one void, or a few, of known size
  and position (from CT, or placed on purpose), beside coupons without.

Theory: [Discrete voids](theory/porosity.md#discrete-voids).

## Uncertainty of the empirical knockdown

**What it gives.** The spread of the knockdown and of the strength that follows
from the scatter of the void content, the coefficient and the void-free
strength, and a ranking of which of them matters most.

```python
from porosity_fe import propagate_uncertainty

band = propagate_uncertainty(0.03, ply, 'compression', vp_cov=0.1,
                             coef_cov='studies', method='lhs', seed=0)
band['knockdown']['percentiles']                       # p5 0.642, p50 0.814, p95 0.909
```

Command line: `porosity-analyze --vp 0.03 --uq`. `coef_cov='studies'` is the default there and
in the app; `--uq-coef-cov 0.1` gives an assumed scatter of 10 % instead.

**How far off it was.** It is standard random sampling of the empirical law. In
a case with a known answer the void content and the coefficient cause 80 and
20 % of the scatter, and 2000 Latin-hypercube draws give the same.

The band itself is still too narrow. The range meant to hold
90 % of the results holds 54 % of the 196 strengths measured on laminates with up to
5 % voids, and 75 % with the 5 % scatter of the strength added. That is with
`coef_cov='studies'`, the scatter of the coefficient between published studies, each study
left out of the scatter it is compared with. With an assumed 10 % it holds 24 and 63 %:

| Strength | Points | Assumed 10 % | With the strength scatter | `'studies'` (the default) | With the strength scatter |
|---|---|---|---|---|---|
| Tension | 36 | 11 % | 69 % | 33 % | 75 % |
| Interlaminar shear | 115 | 28 % | 64 % | 63 % | 77 % |
| Compression | 19 | 11 % | 47 % | 26 % | 68 % |
| In-plane shear | 12 | 25 % | 42 % | 33 % | 58 % |
| Transverse tension | 14 | 43 % | 71 % | 86 % | 86 % |

**Where not to use it.**

- With the default scatter of the void content (10 %) and of the strength (5 %) as if it had
  been measured. It is assumed: use your own. In one study panels made alike differed by 6 to
  14 % in void content at one place ({doc}`worked_example`).
- With the scatter between studies for a laminate you have tested: `fit_knockdown` gives the one of
  its own coefficient.
- In compression, tension or in-plane shear, or beyond 5 % voids: the band is too
  narrow there, because the coefficient at its middle is too high.
- As a basis for a design allowable.

Theory: [Uncertainty propagation](theory/uncertainty.md#empirical-knockdown).

## Fatigue and environment

Multiplies the strength knockdown of the voids by a factor for load cycles (a straight
line against the logarithm of the cycles) and one for service temperature and moisture.

```python
from porosity_fe import build_empirical_pipeline

wet = dataclasses.replace(ply, T_g_dry=200.0)            # illustration only
_, _, solver = build_empirical_pipeline(wet, 0.03, ply_angles=angles)
solver.get_failure_load('ilss', cycles=1e5).knockdown    # 0.741 for voids x 0.60
solver.get_failure_load('ilss', environment={'T': 70.0, 'M': 1.0}).knockdown
```

or `porosity-analyze --cycles 1e5` and `--service-temperature 70 --moisture 1 --tg-dry 200`.

- **Fatigue: compared with nothing here on porous laminates.** The slopes, 0.08 and 0.10 per factor of ten in
  cycles, come from published reviews of carbon-fibre laminates (Mandell 1991, Curtis
  1989). The validation database holds no fatigue tests.
- **Temperature and moisture: one set of hot, wet tests with voids.** The factor is a published rule for
  the resin (Chamis 1983). Short beams of IM7/977-2 kept 0.65 of their strength at 82 °C after 30 days at
  71 °C and 85 % relative humidity (dataset AP, `koushyar_2011_hw`, against the same panels dry, AO,
  `koushyar_2011_rtd`). The factor gives 0.78 without moisture and 0.66 with 1 %, and the moisture taken up
  is not reported, so the tests neither confirm nor contradict it. Porous coupons lost less to
  heat and moisture than void-free ones (0.73 to 0.76 kept beyond 2 % voids, on seven coupons of each kind), so multiplying
  the two losses was on the safe side. In panels cured at too low a temperature the factor was far too severe: 0.41 even without
  moisture, where 0.59 was kept
  ([Hygrothermal conditioning](theory/fatigue_environment.md#hygrothermal-conditioning)).
- **Against one set of hot tests the temperature factor is unsafe.** A T700/epoxy (Wen et al. 2023)
  kept 70 % of its interlaminar strength at 70 °C and 46 % at 120 °C, where the factor gives 84
  and 64 %, and 39 % of its compressive strength at 70 °C. In in-plane shear and transverse
  tension it lost less than the factor says
  ([Hygrothermal conditioning](theory/fatigue_environment.md#hygrothermal-conditioning)).
- **Not checked.** That the fatigue factor simply multiplies with the effect of voids, and the temperature factor
  in any strength but interlaminar shear. By
  default voids do not change the slope of the fatigue curve, though the review the
  delamination plan cites (Mehdikhani et al. 2019) finds that fatigue amplifies the
  effect of voids; `FatigueModel(porosity_slope=...)` takes a value of your own and
  none ships. The correction to other stress ratios is not calibrated on porous
  laminates.
- **What would move it.** Fatigue tests of porous and void-free coupons of one
  laminate at two stress ratios, over at least three decades of cycles; and
  compression, in-plane shear and further short-beam tests of porous laminates, hot and wet, with the
  moisture taken up and the glass transition temperature on record.

Theory: {doc}`theory/fatigue_environment`.

## Layup scaling above the quasi-isotropic calibration

The empirical path raises the loss of tensile strength for layups that
load the matrix more than a quasi-isotropic one does, such as $[\pm45]$ or $[90]$. It
does so without being asked, and warns.

```python
_, _, solver = build_empirical_pipeline(ply, 0.03, ply_angles=[45, -45, -45, 45] * 2)
solver.layup_scale['tension']                            # 1.48
solver.get_failure_load('tension').details['layup_extrapolated']      # True
```

- **Compared with nothing.** None of the 32 strength and modulus datasets is modelled
  with a layup whose scale exceeds 1. The scale rests on lamination theory and on the
  coefficients of the other modes, and adds no fitted constant. It goes up to 1.69
  in tension. In compression it is 1 on every layup, since the shear coefficient is below the
  compression one.
- **Not affected.** Unidirectional, cross-ply and quasi-isotropic layups have a scale of
  1, and so do the shear, short-beam and transverse-tension modes on every layup.
- **Close to it in the database.** Three datasets come from tension tests of ±45 coupons
  (`cinquin_2007_shear`, `olivier_2007_shear`, `saenz_castillo_2019`). They are entered as ply shear
  strengths, so they do not check the scale.
- **What would move it.** Tension and compression tests, with the load along 0°, of
  $[\pm30]$, $[\pm45]$ and 90°-rich laminates at several void contents, beside a
  quasi-isotropic laminate of the same material.

Theory: [Layup scaling](theory/empirical.md#layup-scaling).

## Directional and stiffness-based degradation options

Three alternatives to the default way voids weaken a ply in the finite-element path. The
stiffness-based rule scales each strength by the square root of the stiffness kept. The
directional option lets flat voids soften the ply more through its thickness than in its
plane; it changes the strengths only together with the stiffness-based rule. Whole-ply
strengths read the mean void content of the ply instead of each element's own.

```python
FESolver(mesh, ply, field, ply_angles=angles, strength_degradation='stiffness')
FESolver(mesh, ply, field, ply_angles=angles, porosity_degradation='directional')
FESolver(mesh, ply, field, ply_angles=angles, strength_porosity='ply')       # Python only
```

or `--strength-degradation stiffness` and `--porosity-degradation directional`.

- **Compared with porous laminates: the stiffness-based rule.** 21.4 % off over the 39
  strength entries of the database, against 12.4 % for the default (21.2 and 13.0 % at the first ply failure) and 25.2 % for
  assuming that voids do nothing. It loses too little:
  at 10 % voids it leaves a short beam 91 % of its interlaminar strength,
  where the coupons of Olivier et al. (1995) kept 74 %. Only in tension is it no
  worse than the default (8.9 % both, and 7.7 against 12.5 % at the first ply failure), because
  the tests lost little there. Its error is known, and too large to rely on; it is kept
  for comparison with results from before version 1.3.
- **Compared with porous laminates: the directional option.** Against the
  through-thickness stiffness from ultrasound in two studies it is further off than
  the default, and too stiff: 0.65 of the void-free value was measured at 7.1 %
  voids, where it gives 0.75 and the default 0.72 with the void shape of the CT scans, and 0.56 to 0.63 at
  6.5 %, where it gives 0.71 and the default 0.66. Together with the stiffness-based rule it keeps 0.87
  of the through-thickness strength at 6 % voids, where curved-beam tests kept 0.50.
- **Compared with nothing: whole-ply strengths.** Every dataset is modelled with a
  uniform void content, where they equal the default. They do not depend on how many
  element layers a ply has, which the default does.
- **Not checked.** The through-thickness shear and tension moduli against void content:
  the literature search found no static measurement. Its strength ratios are not
  calibrated.
- **What would move it.** For the directional option, the through-thickness modulus and
  strength and the interlaminar shear strength of one laminate at several void contents,
  with the void shape from CT. The stiffness-based rule needs replacing, not testing.

Theory: [Degraded strengths](theory/failure.md#degraded-strengths) and
[Directional degradation](theory/micromechanics.md#directional-degradation-opt-in).

## NCR disposition path

Suggests use as is, engineering evaluation, repair or scrap for a nonconformance report
(NCR), from the void content in percent and the lowest predicted strength. It takes
several readings across a panel, and names the loads that set the path.

```python
from porosity_fe.reporting import disposition_loads, recommend_disposition

recommend_disposition(3.0, 0.74, 'secondary')['path']    # 'Repair or Scrap'
kept = {'compression': 0.81, 'tension': 0.89, 'ilss': 0.74}
disposition_loads(kept, 3.0)['statement']
# 'Interlaminar shear (74.0% retained) sets the path. Without it the path would be:
#  Engineering Evaluation / Repair.'
```

or the NCR form of the web app. From Python the whole summary is
`build_ncr_record(result, {'readings': {'corner': 3.6, 'web': 1.2}, 'loads': ['compression']})`,
with the readings in percent.

- **Compared with nothing.** There is no test to compare it with: it is a rule, not a
  prediction. The bands (at most 1, 2 or 5 % voids with at least 95, 90 or 80 % of the
  strength kept) are illustrative and come from no cited standard or specification.
- **How it behaves.** Both limits of a band must hold. With the shipped coefficients the
  strength limit is the one that decides, because the short-beam strength falls to 90 %
  at 1.05 % voids, well before the 2 % of the second band.
- **Several readings.** Each reading gets its own case and path, and the highest sets the
  recommended one. The knockdown laws were fitted to the void content of coupons, so they
  speak for the place a reading stands for; the mean of a panel hides its worst corner.
- **Which loads.** With the shipped coefficients interlaminar shear always loses most: it is down
  to 80 % of its strength, below which the path is repair or scrap, at 2.2 % voids. Compression
  follows at 3.2 %, transverse tension at 3.4 % and in-plane shear at 3.7 %. Tension comes last,
  at 5.7 % ([sooner on a scaled layup](#layup-scaling-above-the-quasi-isotropic-calibration)), when
  the 5 % limit on the void content has already given that path. So without interlaminar shear it
  is compression that decides, and leaving out transverse tension as well changes nothing. Leave
  out a load only if the part does not carry it, and then ask the same of the next one in this
  order. The path follows the loads that are left, the record names what was left out and the
  strength lost there, and the review is asked to confirm it.
- **Not covered.** A delamination gets a margin against the load factor you require and
  no suggested path, since no published acceptance numbers exist.
- **What would move it.** Not a measurement. It needs the acceptance limits of your own
  drawing, process specification or quality system, passed as a `DispositionPolicy`; the
  strength it reads is then only as good as the knockdowns of the {doc}`established`
  page. The disposition itself is the review board's.

Theory: [In the app, the CLI and the NCR](theory/delamination.md#in-the-app-the-cli-and-the-ncr).

## What would help most

The missing measurements, by how many of the methods above each would settle in full
or in part:

| Measurement, on porous and void-free panels of one material | Methods it would settle |
|---|---|
| 1. Tension tests to failure of cross-ply, ±45, ±30 and 90°-rich laminates with 90° blocks of different thickness: first cracking, crack counts and ultimate load at four or more void contents up to 5 % | Progressive failure, crack density, in-situ strengths, layup scaling |
| 2. Interlaminar strength (curved beam, V-notch) and toughness (DCB, ENF from a precrack) at four or more void contents, with the void shape and position from CT | Porosity-dependent toughness, static delamination growth, interface onset, the directional option |
| 3. Coupons scanned by C-scan or CT before they are broken, with patchy, even and single large voids | Porosity maps and random fields, discrete voids |
| 4. Fatigue: coupons at two stress ratios, and DCB and ENF growth rates | Fatigue, delamination growth in fatigue |
| 5. Open-hole tension and compression at several void contents | Open-hole strength |
| 6. Off-axis and transverse compression of unidirectional plies | Fibre kinking under combined loads, first-ply-failure envelopes |
| 7. Flexure and tension tests with the thickness and the fibre content of each coupon on record | Flexural modulus, linear buckling |
| 8. Glass-fibre plies: strength against void content | Hybrid laminates |
| 9. Compression, in-plane shear and short-beam tests, hot and wet, with the moisture taken up on record | The temperature and moisture factor |

The NCR disposition path is not in the table: it needs an agreed acceptance limit, not a
measurement. Void contents by acid digestion or micro-CT on the broken coupons
themselves, and the raw strength of every coupon, make any of these usable here;
{func}`~porosity_fe.fit_knockdown` turns them into coefficients with their uncertainty.

[^zhang]: Zhang, J., Yang, H., Zuo, H., Li, M., Yang, X. (2026). Synergistic regulation of void suppression and mechanical enhancement in VBM-fabricated CFRP laminates. Polymer Composites, doi:10.1002/pc.71877.
