# Porosity field

{class}`~porosity_fe.PorosityField` gives the void volume fraction
$V_p(x, y, z)$ at any point of the laminate. It is the sum of a smooth
through-thickness profile and, optionally, explicit ellipsoidal voids.

## Through-thickness profiles

The laminate has thickness $L_z = n_\text{plies}\, t_\text{ply}$. Each
profile $f(z)$ is rescaled so that its mean over $[0, L_z]$ equals the
specimen-average porosity $\bar V_p$ (the `void_volume_fraction`
argument):

$$
V_p(z) = \bar V_p \, \frac{f(z)}{\langle f \rangle},
\qquad
\langle f \rangle = \frac{1}{L_z}\int_0^{L_z} f(z)\,dz .
$$

The mean $\langle f \rangle$ is evaluated on 1000 points.

`uniform`
: $f(z) = 1$.

`clustered`
: A Gaussian bump $f(z) = \exp\!\left[-\tfrac12 \left(\tfrac{z - z_0}{\sigma}\right)^2\right]$
  with $\sigma = L_z / 6$. The centre $z_0$ is $0.5 L_z$ (`midplane`),
  $0$ (`surface`) or $0.25 L_z$ (`quarter`).

`interface`
: A Gaussian at each of the $n_\text{plies} - 1$ ply interfaces
  $z_k = k\, t_\text{ply}$, each with $\sigma = 0.35\, t_\text{ply}$.

Because every profile is renormalized to the same mean, the empirical
solver (which uses only $\bar V_p$) gives the same answer for all three.
The FE solver samples $V_p$ at every node and does see the difference.

The FE interpolates the nodal values trilinearly, so its volume average of
a profile is the trapezoid integral over the node layers. The `interface`
Gaussians are narrow, and with one element layer per ply
($n_z = n_\text{plies}$) every interface is a node layer, so the nodes
sample the peaks and that average would come out 18 % above the requested
mean (0.0354 for $\bar V_p = 0.03$ on the 24-ply presets). The mesh
therefore scales the sampled `interface` profile so its FE volume average
is exactly $\bar V_p$; the factor is
{attr}`CompositeMesh.porosity_renormalization <porosity_fe.CompositeMesh.porosity_renormalization>`,
0.848 on one layer per ply and within 0.1 % of 1 on finer meshes. The
`clustered` profile is resolved and is not scaled (its FE average is within
0.2 % of $\bar V_p$). Point values on an interface plane, the toughness at
a crack front and the interface onset strengths, read the unscaled field
there ({meth}`CompositeMesh.field_porosity <porosity_fe.CompositeMesh.field_porosity>`),
$1.23\,\bar V_p$ on those presets, so they do not depend on the mesh.

**The strengths need several element layers per ply.** With one layer per ply (the
default mesh) every node inside the laminate sits on an interface, so the `interface`
profile comes out nearly even: only the two outer plies differ. The stiffness does not
care; the first-ply-failure strength does. Share of the first-ply-failure *load* that 8-ply
T800/epoxy keeps at 3 % voids, as in {doc}`failure`: the interior of the $[0/45/-45/90]_s$
coupon in compression, and of the UD short beam:

| Element layers per ply | Compression: even | at the interfaces | at the midplane | Short beam: even | at the interfaces | at the midplane |
|---|---|---|---|---|---|---|
| 1 | 0.812 | 0.873 | 0.956 | 0.749 | 0.721 | 0.561 |
| 2 | 0.812 | 0.836 | 0.964 | 0.748 | 0.720 | 0.530 |
| 4 | 0.812 | 0.803 | 0.962 | 0.748 | 0.698 | 0.522 |

(The coupon is loaded by a strain, so its share is that of the load factor times the stiffness
knockdown.) With one layer, voids at the interfaces seem to cost much less in compression than
even ones; with four they cost slightly more, and finer layers add to it: on 12 x 6 elements in
the plane four layers give 0.800 and eight 0.783. Use `nz = 4 * n_plies` or more to compare
placements, and read the result as a sensitivity: no test here checks it ({doc}`../research`,
"Where the voids are, and their shape").

The low FE stiffness of a short beam with interface penny porosity is the void
shape, not the location: at 3 %, on the default specimen of the 24-ply T800 preset, the
knockdowns are 0.908 for uniform voids of the default shape, 0.913 for the same voids at the
interfaces, 0.799 for uniform penny voids and 0.806 for interface
penny voids. In compression all four are between 0.968 and 0.971, since a flat void costs
little stiffness in its own plane.

## A measured profile

{meth}`PorosityField.from_profile <porosity_fe.PorosityField.from_profile>` takes the
void content through the thickness as it was measured, one value per ply or one per
slice of a CT scan or a polished section, from the bottom up:

```python
from dataclasses import replace
from porosity_fe import MATERIALS, PorosityField

ply = replace(MATERIALS['T800_epoxy'], n_plies=4)
by_ply = PorosityField.from_profile(ply, [0.01, 0.05, 0.01, 0.01])      # at the ply middles
by_slice = PorosityField.from_profile(ply, [0.00, 0.06, 0.02], heights=[0.1, 0.35, 0.8])
by_ply.Vp, ply.n_plies       # (0.02, 4): the average is the profile's own
```

It is linear between the points and constant beyond them, so a value given for a ply is
its peak and not its mean: the ply at 5 % above averages 4 %, and the plies beside
it 1.5 %. The mesh keeps the average whatever its layers, by the same factor as for the
`interface` profile. With one element layer per ply its nodes see only the ply
interfaces, where such a profile is flattest; give each ply two layers or more. The
strengths read the void content of each element unless told to read the whole ply
([Degraded strengths](failure.md#degraded-strengths)). The empirical path uses the
average alone.

No test here checks a profile that was measured: the one paper that showed where its
voids were gives no void content per ply ({doc}`../research`).

## In-plane maps

The profiles above vary through the thickness only. A
{class}`~porosity_fe.PorosityMap` adds the variation in the plane: the
through-thickness average void content on a rectilinear grid, as a C-scan
correlation or a CT slice stack gives it, interpolated bilinearly and held
at its edge values outside the grid. With a map $M(x, y)$ of area mean
$\bar M$ the distributed porosity is

$$
V_p(x, y, z) = p(z) \, \frac{M(x, y)}{\bar M},
$$

with $p(z)$ the profile above for the specimen average $\bar V_p$, clipped
at 1. The map gives the pattern and $\bar V_p$ the level:
{meth}`PorosityField.from_map <porosity_fe.PorosityField.from_map>` sets
$\bar V_p = \bar M$, which keeps the map's absolute values, and
`PorosityField(material, Vp, in_plane_map=...)` scales the same pattern to
another average.

```python
from porosity_fe import PorosityField, PorosityMap, PorosityPatch

# A measured grid: x, y in mm, Vp as fractions, one row per grid point.
porosity_map = PorosityMap.from_csv("cscan.csv")
# Or a background with zones: 6 % voids in a 16 x 10 mm ellipse, 1 % elsewhere.
porosity_map = PorosityMap.from_patches(
    50.0, 20.0, 0.01, [PorosityPatch((25.0, 10.0), (8.0, 5.0), 0.06)])
field = PorosityField.from_map(material, porosity_map)      # Vp = porosity_map.mean
```

The FE mesh samples the map at its nodes, in its own coordinates (`x`
along the load, from 0): build the map on the planform of the mesh. A mesh
that extends beyond the map logs a warning and sees the edge values there.

The two solvers use a map differently. The FE path resolves it: the
stiffness and the ply strengths of each element follow the local porosity,
so a hot spot raises the failure index where it sits. The empirical
failure load uses the specimen average alone, so a map changes it only
through its mean, and its per-node knockdown field shows the pattern. For
the zone above on the 50 x 20 mm quasi-isotropic coupon of the T700 preset in
compression (mean 1.62 %), the FE first-ply-failure load of the interior is 25 %
below that of a uniform 1.62 %, because the strength law is read at the zone's
6 % (beyond the 5 % it is fitted to). The stiffness knockdown hardly moves
(0.9824 against 0.9827), and the empirical knockdowns are identical. With
`strength_degradation='stiffness'` ({doc}`failure`) the zone costs 0.8 %.

## Void shapes

The `void_shape` is the ellipsoid that stands for the voids of the smooth
profile in the stiffness ({doc}`micromechanics`). Only the ratios of the radii
matter, and how much of them is read depends on `porosity_degradation`. The
default rule, `'long_voids'`, takes every void as long and reads the width over
the height alone, $a_2/a_3$; the older rules put the whole ellipsoid in the
Eshelby tensor. The strengths read the shape only with
`strength_degradation='stiffness'` ({doc}`failure`).

The named shapes in {data}`~porosity_fe.VOID_SHAPES`, with the radii along the
fibres ($x$), across them in the ply plane and through the thickness, are:

| Name | Radii $(a_1, a_2, a_3)$ | $a_2/a_3$ | Meaning |
|---|---|---|---|
| `flat` | $(10, 3, 1)$ | 3 | Long voids along the fibres, three times as wide as high |
| `spherical` | $(1, 1, 1)$ | 1 | Equiaxed voids |
| `cylindrical` | $(3, 1, 1)$ | 1 | Voids elongated along the fibres, as wide as high |
| `penny` | $(3, 3, 0.3)$ | 10 | Flat round voids in the ply plane, thin through the thickness |

An explicit `(a1, a2, a3)` tuple is also accepted. Without a `void_shape` each
rule takes its own: `flat` for the default, `spherical` for the others.

## Discrete voids

A {class}`~porosity_fe.VoidGeometry` is an explicit ellipsoid with a
centre, radii and an in-plane orientation. Points inside a discrete void
have $V_p = 1$; elsewhere the smooth profile applies.

The FE mesh takes a void by the volume it fills. An element that voids fill by
half or more becomes a void element, with near-zero stiffness, skipped by the
failure check. Every node takes, on top of the smooth profile, the
volume-weighted mean of the void share of the elements around it, so the mesh
holds the void's volume (within 3 %) whatever its size and wherever it lies
between the nodes, and a node deep inside a void is at 1. A void smaller than
the elements therefore adds its small volume to the porosity around it and
nothing else: its stress concentration is not in the mesh (the factor below
gives it).

Two limits remain. The outline of a resolved void is a staircase. And the
first-ply-failure load next to one depends on the mesh, because the elements
around it carry part of its volume as porosity and the stress at its edge rises
as the mesh is refined. For an 18 by 12 by 0.8 mm void at the centre of an 8-ply
quasi-isotropic T700/epoxy coupon in compression:

| Elements | Stiffness kept | First-ply-failure load kept, interior |
|---|---|---|
| 30 x 10 x 8 | 0.908 | 0.055 |
| 30 x 10 x 16 | 0.922 | 0.065 |
| 60 x 20 x 16 | 0.926 | 0.018 |

The stiffness settles; the load does not. Read stiffness and stress fields from a
model with discrete voids, not a strength.

### Stress concentration factor

{meth}`VoidGeometry.stress_concentration_factor
<porosity_fe.VoidGeometry.stress_concentration_factor>` treats the void as
a traction-free ellipsoidal cavity in an infinite isotropic matrix with
Poisson's ratio $\nu_m$. The exact Eshelby solution gives the stress on the
cavity surface; the SCF for each loading mode is the peak of the loaded
stress component over the surface divided by its remote value:
$\sigma_{xx}$ for tension and compression, $\sigma_{yy}$ for transverse
tension, $\tau_{xy}$ for shear and $\tau_{xz}$ for ILSS. Two checks on
this solution:

- A sphere gives Goodier's result, $(27 - 15\nu)/(2(7 - 5\nu))$ in
  tension and $15(1 - \nu)/(7 - 5\nu)$ in shear.
- A long elliptic cylinder recovers Inglis' $1 + 2a/b$.

The anisotropy of the surrounding composite is not modelled.

The empirical solver uses the SCF only in its per-node knockdown field. A
node at distance $d$ from the void surface (measured along the ray from the
void centre; $d = 0$ on and inside the surface) has its knockdown
multiplied by

$$
1 - e^{-d / a_\text{max}} \left(1 - \frac{1}{\text{SCF}}\right),
$$

where $a_\text{max}$ is the largest radius. The specimen failure load from
{meth}`~porosity_fe.EmpiricalSolver.get_failure_load` does not include this
factor.
