# Micromechanics: how voids soften a ply

The FE solver and lamination theory turn a local porosity $V_p$ into a degraded
orthotropic ply stiffness. Each measured constant of the
{class}`~porosity_fe.MaterialProperties` is multiplied by the share of it that the voids
leave. Implementation: `porosity_fe.homogenization._degraded_composite_stiffness`.

How that share is worked out is `porosity_degradation=`:

| Value | Voids |
|---|---|
| `'long_voids'` (default) | long voids along the fibres, wider than high, in a ply that is one material across its fibres; they thicken the ply ([below](#long-voids-in-the-ply-the-default)) |
| `'diluted'` | in the resin between the fibres; they thicken the ply ([below](#diluted-fibres)) |
| `'isotropic'` (the default before 1.3.0) | in the resin; they replace some of it |
| `'directional'` (uncalibrated) | as `'isotropic'`, with the direction of flat voids kept ([below](#directional-degradation-opt-in)) |

## Long voids in the ply (the default)

Voids in a cured laminate are long bubbles between or inside the plies. They run along
the fibres, are tens of micrometres across and wider than high. A carbon fibre is 5 to
7 µm across, so a void sees the ply around it as one material. That leaves two things to
know: the void content, and the width of the voids over their height, $w$.

**The rule.** Take a long elliptical void with its axis along the fibres, width $w$
times its height, in a ply that is elastic and transversely isotropic. The exact
solution for one void gives the compliance it adds; Mori-Tanaka carries that to a finite
void content. With $x = V_p / (1 - V_p)$ each constant keeps $1 / (1 + k\,x)$:

| Ply constant | $k$ | $w = 1$ | $w = 3$ |
|---|---|---|---|
| $E_{11}$ | 1 | 1 | 1 |
| $E_{22}$ | $1 + 2/w$ | 3 | 1.67 |
| $E_{33}$ | $1 + 2w$ | 3 | 7 |
| $G_{12}$ | $1 + 1/w$ | 2 | 1.33 |
| $G_{13}$ | $1 + w$ | 2 | 4 |
| $G_{23}$ | $2 G_{23} (w + 1/w + 2) / E_{22}$ | 2.8 | 3.7 |

($G_{23}$ for T800/epoxy.) $\nu_{12}$ and $\nu_{13}$ stay, and $\nu_{23}/E_{22}$ grows by
$x / E_{22}$. No constant of the fibre or the resin enters, and nothing is fitted. For few
voids the loss is $k$ per cent per 1 % voids. Along the fibres that is the section the
voids take. Across them a flat void costs little in the plane and a lot through the
thickness.

**Which $w$.** `PorosityField(void_shape=...)` sets it: the rule reads the width over the
height of the shape and takes every void as long. Without a shape it is 3 (`'flat'`).
`(10, 2, 1)` is a void twice as wide as high; `'spherical'` and `'cylindrical'` are as
wide as high; `porosity-analyze --void-aspect 2` and the app's "Void width over height"
do the same. If you have micrographs across the fibres or a CT scan, use what they show.

Three is a judgement, not a fit. What the papers with moduli say of their voids:

| Study | Width over height |
|---|---|
| Olivier et al. 1995, two prepregs | 100 by 30 µm and 80 by 20 µm at the highest void contents: 3.3 and 4; at 4 to 5 % voids 30 by 10 µm and 80 by 20 µm: 3 and 4 (the paper gives a length and a height, and sketches them across the fibres) |
| Liu et al. 2018 | "between 1 and 3" for most, small voids inside the tows |
| Ishii et al. 2016 (UTS50/135) | 1.9 on average by CT, by number; the larger voids are flatter |
| Stamopoulos et al. 2016 | "large cross-sectional area and very small thickness" at the highest void content |

The moduli do not hang on it: across the fibres the mean error is 2.6 % with $w = 2$,
1.7 % with 3 and with 10.

**It is a question of which thickness you use.** The voids add to the volume of the ply:
a laminate cured at too low a pressure keeps its fibres, and usually its resin, and gets
thicker. The constants are those of the
porous laminate at its own thickness, which is what a coupon test divides by. Give
the plies that thickness (`t_ply`). With the thickness of the void-free laminate the
stiffness would come out about 1 % too low per 1 % voids; `'isotropic'` is meant for
that case. The strength laws ask for the porous thickness too: they were fitted to
stresses, a load over the coupon's own section. A part does not lose the stiffness that
the modulus loses: stretched, it keeps it, and bent it even gains a little, because its
fibres are further apart.

The knockdowns and retentions of the package compare a porous laminate with a
pristine one of the *same* thickness. To compare a part with the thinner one it
would have been without voids, compare loads per width, not stresses.

**Thermal expansion.** A homogeneous body with holes expands as it does without them, so the
ply keeps its void-free coefficients under this rule.

**Results from before.** A results file, or a scenario saved by the app, that does not
record its mapping was written when `'isotropic'` was the only one, and is read as
that. `porosity_degradation='diluted'` gives the numbers of the development versions of
December 2026 exactly: without a void shape each of the older rules takes a sphere, as it did.

**Against one void in a homogeneous ply.** A finite-element model of it
gives every constant to within 0.3 % at 1 % voids and 1.3 % at 4 %, for $w = 1$ and 3
(`tests/test_long_voids.py`).

**Against a cell with every fibre in it.** A periodic cell of 40 fibres placed at random,
resin and one void, meshed one by one, with fibres of 230 GPa along and 15 GPa
across (T700/epoxy, $V_f = 0.58$). Share of each constant kept, averages of 30 cells, with a standard error
below 0.01:

| Voids, width over height | | $E_{11}$ | $E_{22}$ | $E_{33}$ | $G_{12}$ | $G_{13}$ | $G_{23}$ |
|---|---|---|---|---|---|---|---|
| 3 %, 1 | Cells | 0.97 | 0.91 | 0.91 | 0.95 | 0.94 | 0.91 |
| | Rule | 0.97 | 0.92 | 0.92 | 0.94 | 0.94 | 0.92 |
| 6 %, 1 | Cells | 0.94 | 0.84 | 0.84 | 0.89 | 0.89 | 0.82 |
| | Rule | 0.94 | 0.84 | 0.84 | 0.89 | 0.89 | 0.85 |
| 3 %, 3 | Cells | 0.97 | 0.94 | 0.83 | 0.96 | 0.91 | 0.88 |
| | Rule | 0.97 | 0.95 | 0.82 | 0.96 | 0.89 | 0.90 |
| 6 %, 3 | Cells | 0.94 | 0.89 | 0.70 | 0.90 | 0.83 | 0.77 |
| | Rule | 0.94 | 0.90 | 0.69 | 0.92 | 0.80 | 0.81 |

**Against measured moduli.** Mean error over the validation database
(`run_all_datasets(porosity_degradation=...)`):

| Modulus | Sets | `'long_voids'` | `'diluted'` | `'isotropic'` | Assuming no effect |
|---|---|---|---|---|---|
| Tensile | 5 | 2.32 % | 2.31 % | 3.06 % | 3.47 % |
| Compressive | 1 | 2.65 % | 1.77 % | 7.65 % | 9.10 % |
| Flexural | 7 | 11.91 % | 11.79 % | 14.61 % | 14.78 % |
| Transverse tensile | 4 | 1.71 % | 7.31 % | 2.11 % | 4.20 % |
| Shear | 3 | 9.45 % | 9.69 % | 9.13 % | 11.34 % |
| All | 20 | 6.64 % | 7.71 % | 8.05 % | 9.04 % |

Each of the two older rules is close in one direction: `'diluted'` along the fibres and
`'isotropic'` across them. The default is about as good as the better of the two in both: 7.5 %
over the thirteen sets of moduli that the fibres carry (7.4 and 9.6 %), and 5.0 % over the seven that the matrix
carries (8.3 and 5.1 %).

Across the fibres, study by study, it is 0.7 % off for Aratama et al. 2019, 0.3 % for Liu et al.
2018, 4.1 % for Olivier et al. 1995 and 1.7 % for Stamopoulos et al. 2016. The last two lost less than
the section the voids would take. In Olivier's laminates the modulus along the fibres hardly
fell either, so they had probably not thickened, or the stresses were taken on a nominal
thickness; the paper does not say.

In shear the studies disagree with each other more than with any rule: Stamopoulos et al. 2016 lost 21 % at 3.4 %
voids, where the default gives 3 %, and Cinquin et al. 2007 7 % at 5.9 %, where it gives 8 %. On average the three
lost 9.6 %. The default takes 2.6 % off, `'diluted'` 6.2 % and `'isotropic'` 3.3 %: closer in the mean loss, `'diluted'` is no
closer point by point, because what the first two studies lost was mostly gone by 1.6 % voids.

**Through the thickness** it gives 0.63 of the
stiffness $C_{33}$ at 7.1 % voids where Ishii et al. measured 0.65. With the shape their CT scans
show, 1.9 times as wide as high, it gives 0.72
([below](#comparison-with-measured-out-of-plane-data)).

**Is the added volume real?** Di Landro et al. (2017)[^dilandro] cured the same six plies at four
pressures: with 7.2 % voids the laminate was about 18 % thicker than without, more
than the voids alone, because less resin bled out. Its failure *load* in tension fell
by about 4 %, and they advise comparing fibre-dominated properties by the number of
plies instead of the thickness. Three papers in the validation database give
thicknesses: 8.4 % more at 4 to 5 % voids (Nettles 2013, sixteen plies cured at
atmospheric pressure instead of 0.55 MPa), 2.3 % more at about 5 % (Rojek et al.
2019), and 2.5 mm instead of 2 at 11.2 % voids instead of 1.2 (Jeong 1997, a carbon/PMR-15
fabric). So laminates have thickened by 0.5 to 2.5 % per 1 % voids, on both sides of the
1 % taken here. In the coupons of Rojek et al. the tensile modulus fell by 5.9 %, which
the default gives (5.2 %) and `'isotropic'` does not (0.7 %).

## Voids in the resin (the older rules)

`'diluted'`, `'isotropic'` and `'directional'` degrade the matrix by Mori-Tanaka
homogenization, with the voids as zero-stiffness Eshelby inclusions in it. The degraded
matrix goes through rule-of-mixtures and Halpin-Tsai estimates, which give a *ratio* for each ply
constant, and the ratios multiply the measured constants. That is the picture of voids
smaller than the fibres. The estimates across the fibres
also take the fibre to be as stiff there as along itself (230 GPa for T700, where a carbon fibre
has 14 to 18[^fibre]): that gives a void-free $E_{22}$ 48 % above the preset's for T700 and up to
105 % above it for the other carbon presets, and puts the
loss across the fibres on the resin alone. The next four sections describe the first two rules, and
[Directional degradation](#directional-degradation-opt-in) the third.

[^fibre]: [Autodesk Composite Material Library](https://help.autodesk.com/cloudhelp/2019/ENU/ACMPAN/files/GUID-A2495083-07A8-44B4-9F19-F80E0BFC96F4.htm), default transverse moduli of the carbon fibres, 14.1 to 18.4 GPa.

## Mori-Tanaka for voids

The matrix is isotropic, with Young's modulus $E_m$ (`matrix_modulus`) and
Poisson's ratio $\nu_m$ (`matrix_poisson`), giving the stiffness
$\mathbf C_m$. Voids have zero stiffness. For a void volume fraction $V_p$
and an Eshelby tensor $\mathbf S$, the Mori-Tanaka effective stiffness
simplifies to

$$
\mathbf C^* = \mathbf C_m \left[\mathbf I - V_p \left(\mathbf I - (1 - V_p)\,\mathbf S\right)^{-1}\right].
$$

For $V_p < 10^{-12}$ the matrix is returned unchanged. For $V_p > 0.99$
the stiffness is zero. If the bracket is numerically singular, a
pseudo-inverse is used.

### Eshelby tensor

$\mathbf S$ depends only on $\nu_m$ and the ratios of the void radii (see
{doc}`porosity`):

- **Sphere** (radii within 1 %): the closed form
  $S_{1111} = \frac{7 - 5\nu}{15(1-\nu)}$,
  $S_{1122} = \frac{5\nu - 1}{15(1-\nu)}$,
  $S_{1212} = \frac{4 - 5\nu}{15(1-\nu)}$.
- **Spheroid** (two radii equal): the closed forms of Tandon & Weng (1984)
  in a frame with the symmetry axis along $x_1$, using the aspect ratio
  $\alpha = a_\text{axis} / a_\text{eq}$. The function $g$ takes the
  prolate ($\alpha > 1$, $\operatorname{arccosh}$) or oblate ($\alpha < 1$,
  $\arccos$) branch. The tensor is then permuted onto the actual
  symmetry axis.
- **General ellipsoid** (three different radii): Mura's (1987) elliptic
  integrals.

In the engineering-shear Voigt form used throughout, the shear diagonal
of $\mathbf S$ is twice the tensor component ($S_{44} = 2 S_{2323}$, and so
on). With this factor the spherical-void result reproduces the closed-form
Mori-Tanaka shear modulus.

## Degraded matrix constants

For non-spherical voids $\mathbf C^*$ is anisotropic. Unless the mapping is
`'directional'` the code takes its isotropic (Voigt-average) projection, which
for spherical voids returns the Mori-Tanaka constants exactly:

$$
K^* = \frac{\sum_{i} C^*_{ii} + 2\,(C^*_{12} + C^*_{13} + C^*_{23})}{9},
\qquad
\mu^* = \frac{\sum_{i\le 3} C^*_{ii} - (C^*_{12} + C^*_{13} + C^*_{23}) + 3 \sum_{i\ge 4} C^*_{ii}}{15},
$$

with sums over the normal ($i \le 3$) and shear ($i \ge 4$) diagonals.
Then $\lambda^* = K^* - \tfrac23 \mu^*$,
$E_m^* = \mu^*(3\lambda^* + 2\mu^*)/(\lambda^* + \mu^*)$,
$\nu_m^* = \lambda^*/(2(\lambda^* + \mu^*))$ and $G_m^* = \mu^*$.

## Ply degradation ratios

With fiber volume fraction $V_f$, matrix fraction $V_m = 1 - V_f$, fiber
modulus $E_f$, fiber Poisson's ratio $\nu_f$ (`fiber_poisson`, default 0.2)
and fiber shear modulus $G_f$ (`fiber_shear_modulus`, default
$E_f / (2(1 + \nu_f))$), each ratio compares the estimate with the
degraded matrix (and, for `'diluted'`, the [diluted](#diluted-fibres)
$V_f$) to the estimate with the pristine matrix:

| Ply constant | Estimate | Ratio applied to |
|---|---|---|
| $E_{11}$ | Rule of mixtures, $V_f E_f + V_m E_m$ | $E_{11}$ |
| $E_{22}$ | Halpin-Tsai, $\xi = 2$, from $E_f, E_m$ | $E_{22}$, $E_{33}$ |
| $G_{12}$ | Halpin-Tsai, $\xi = 1$, from $G_f, G_m$ | $G_{12}$, $G_{13}$, $G_{23}$ |
| $\nu_{12}$ | Rule of mixtures, $V_f \nu_f + V_m \nu_m$ | $\nu_{12}$, $\nu_{13}$ |
| $\nu_{23}$ | (none) | unchanged |

The Halpin-Tsai estimate for a property $P$ is

$$
P = P_m \frac{1 + \xi \eta V_f}{1 - \eta V_f},
\qquad
\eta = \frac{P_f / P_m - 1}{P_f / P_m + \xi}.
$$

The degraded ply compliance is assembled from the degraded engineering
constants and inverted to give the 6×6 ply stiffness in material axes.
The FE solver then rotates it into each ply's orientation.

Two simplifications to keep in mind:

- The softer matrix barely moves $E_{11}$ (about 0.1 % at $V_p = 0.05$)
  but strongly degrades the matrix-dominated $E_{22}$ and $G_{12}$. What $E_{11}$
  loses is the share $V_p$ of the ply that the voids take.
- $G_{23}$ uses the same ratio as $G_{12}$. A separate Halpin-Tsai
  $\xi$ for $G_{23}$ would need data to calibrate it.

The CLT functions ({doc}`laminate`) use the same degraded ply stiffness and
take the same `porosity_degradation=` and `void_shape=`.

## Diluted fibres

`porosity_degradation='diluted'` was the default of the development versions of December 2026.
As in the default, the voids *add* to the volume of the ply, so its fibres fill a smaller share,

$$
V_f' = V_f\,(1 - V_p),
$$

which replaces $V_f$ in the estimates with the degraded matrix above (not in the
pristine ones), $V_m' = 1 - V_f'$. $E_{11}$ falls by about $V_p$,
$E_{22}$ and $G_{12}$ by more than with `'isotropic'`.

**Against a cell with every fibre in it.** A periodic cell of fibres, resin and voids
meshed one by one (`tests/test_void_dilution.py`; T700/epoxy, $V_f = 0.58$, long round
voids), with fibres of 230 GPa in every direction, as the estimates assume. Share
of each constant kept when the voids add volume:

| Voids | | Cell | `'diluted'` | `'isotropic'` |
|---|---|---|---|---|
| 5 %, in the resin between the fibres | $E_{11}$ | 0.951 | 0.950 | 0.999 |
| | $E_{22}$ | 0.779 | 0.830 | 0.906 |
| | $G_{12}$ | 0.805 | 0.839 | 0.910 |
| 3 %, 1.8 fibres wide | $E_{11}$ | 0.970 | 0.970 | 0.999 |
| | $E_{22}$ | 0.886 ± 0.007 | 0.894 | 0.943 |
| | $G_{12}$ | 0.918 ± 0.010 | 0.899 | 0.945 |
| | $G_{23}$ | 0.895 ± 0.010 | 0.899 | 0.945 |
| 6 %, 2.6 fibres wide | $E_{11}$ | 0.940 | 0.940 | 0.999 |
| | $E_{22}$ | 0.819 ± 0.007 | 0.800 | 0.889 |
| | $G_{12}$ | 0.867 ± 0.009 | 0.810 | 0.893 |
| | $G_{23}$ | 0.807 ± 0.009 | 0.810 | 0.893 |

The first is a hexagonal cell; the others are the averages of 242 cells of 60 fibres
placed at random and pushed aside by one void, with their standard error.
`'diluted'` is the closer of the two for every constant except the in-plane shear
modulus at 6 % voids, where it overshoots by more than `'isotropic'` falls short.

One might expect the matrix to need the void content of the *resin*,
$V_p / (1 - V_f)$, about 2.5 times $V_p$, since the voids are all in it. The cell says no:
that gives 0.755 for $E_{22}$ at 6 % voids even without the added volume. The
Halpin-Tsai estimates with the ply's void content come closer.

With fibres that are soft across, as carbon fibres are, a void costs less there, and a flat one less
still ([above](#long-voids-in-the-ply-the-default)). Against measured moduli this rule takes too much off the transverse
modulus: 7.3 % off, where assuming no effect of the voids is 4.2 % off.

## What is left of the flexural modulus

Share kept at the highest void content of
each study, and what each explanation could give at most:

| Study | Measured | Softer resin and shear | Very flat voids | Added volume | Thickness as in Di Landro et al. |
|---|---|---|---|---|---|
| Stamopoulos 2016, UD, 3.4 % | 0.894 | 0.994 | 0.987 | 0.974 | 0.940 |
| Tang 1987, UD, 5.0 % | 0.840 | 0.996 | 0.993 | 0.953 | 0.896 |
| Olivier 1995, first prepreg, UD, 6.8 % | 0.957 | 0.985 | 0.969 | 0.935 | 0.861 |
| Olivier 1995, second prepreg, UD, 8.4 % | 0.838 | 0.983 | 0.966 | 0.929 | 0.855 |
| Liu 2006, 0/90, 3.1 % | 0.825 | 0.994 | 0.990 | 0.975 | 0.942 |
| Liu 2004, 0/90, 8.0 % | 0.590 | 0.981 | 0.969 | 0.925 | 0.845 |
| Ghiorse 1993, 0/90, 5.0 % | 0.735 | 0.993 | 0.993 | 0.955 | 0.900 |

All shares are against the least porous laminate of the study. The first two explanations are lamination theory with the
transverse shear of the beam ({doc}`fe`, "Flexure") at the test's span (16 thicknesses where
the paper gives none), with `'isotropic'` and spheres, and with `'directional'` and flat voids (radii
1 : 1 : 0.17). They cannot do it: a 0° ply's bending stiffness is its fibres'. The last two spread the same
fibres over a thickness that grows by 1 % and by the 2.5 % of Di Landro et al. per 1 % voids. Only the
thickness has the right size. At 2.5 % it
would account for most of the loss of Olivier's second prepreg, two thirds of that of Tang's laminate and
more than half of that of Stamopoulos's, but
Olivier's first prepreg lost less than the added volume alone gives. The three
cross-ply sets lose more than anything here explains. Two of them are of one laminate, whose panels lose only
2 % in tension (Liu 2006); their flexural modulus also depends on more than the voids (0.81 at 1.2 % voids and 0.91 at
1.3 % in one set), and their fibre content ran from 65 to 72 %. None of the seven datasets here records the thickness or the fibre
content of each porous coupon, so this is where the evidence ends.

**A reported flexural modulus carries the cube of the thickness that was entered.**
Zhang et al. (2026)[^zhang] give both for four vacuum-bag fabric laminates with 0.85 to
2.8 % voids. The panels differ by 2 % in mean thickness (1.12 to 1.14 mm), which does not
follow their void content, since the schedules bled different amounts of resin. The
moduli in their figure differ by up to 23 %, where this model gives 2.0 % (for a
$[0/90]_s$ laminate of T700/epoxy). A thickness
entered 8 % too high lowers a modulus by 21 %, and the curves of that laminate suggest its coupons
were about that much thicker than its thickness map (our reading of the figures; the
paper gives no coupon thicknesses). So the paper neither supports nor contradicts the
mapping here, and it is not in the database; it does show why a flexural modulus without
each coupon's thickness cannot settle the question.

[^patlolla]: Patlolla, V. R., Kashani, M., Jabbarnia, A., Brauning, K., Boshers, C., Asmatulu, R. (2012). Effects of porosity on interlaminar tensile strength of curved specimen. SAMPE Fall Technical Conference. Table 1, one laminate against its least porous panel (0.49 % voids, 60.6 MPa); a second, unidirectional one has no void-poor panel (4.09 to 4.75 % voids, 38.9 to 33.4 MPa), and its middle value is 5.64 ksi in the table and 5.10 in Fig. 8 and the text. Vacuum bag in an oven; ASTM D6415; voids by acid digestion of one coupon per panel. The material is not named.
[^zhang]: Zhang, J., Yang, H., Zuo, H., Li, M., Yang, X. (2026). Synergistic regulation of void suppression and mechanical enhancement in VBM-fabricated CFRP laminates. Polymer Composites, doi:10.1002/pc.71877. Moduli of three of the laminates read from Fig. 9c.

[^dilandro]: Di Landro, L., Montalto, A., Bettini, P., Guerra, S., Montagnoli, F., Rigamonti, M. (2017). Detection of voids in carbon/epoxy laminates and their influence on mechanical properties. Polymers and Polymer Composites 25(5), 371-380, doi:10.1177/096739111702500506; accepted manuscript at hdl.handle.net/11311/1026620.

## Directional degradation (opt-in)

The projection of `'isotropic'` and `'diluted'` averages away what a flat void does. A penny void
lying in the ply plane (radii $(3, 3, 0.3)$) barely softens the matrix in
the plane but strongly through the thickness, yet after the projection
$E_{22}$ and $E_{33}$ drop by the same factor. With
`FESolver(..., porosity_degradation='directional')` the Mori-Tanaka tensor
is kept as it is, transversely isotropic about the void axis, and each ply
constant is degraded from the matrix constant of its own direction. The
void radii are read in each ply's material axes: $a_1$ along the fibres,
$a_3$ through the thickness, so a penny lies in the ply plane and a
cylindrical void runs along the fibres.

From the normal block of the porous-matrix compliance,
$\mathbf S^* = (\mathbf C^*_{[1:3,1:3]})^{-1}$:

$$
E^*_i = \frac{1}{S^*_{ii}}, \qquad
\nu^*_{12} = -\frac{S^*_{12}}{S^*_{11}}, \qquad
\nu^*_{13} = -\frac{S^*_{13}}{S^*_{11}}, \qquad
G^*_{23}, G^*_{13}, G^*_{12} = C^*_{44}, C^*_{55}, C^*_{66} .
$$

| Ply constant | Estimate | Matrix constant |
|---|---|---|
| $E_{11}$ | Rule of mixtures | $E^*_1$ |
| $E_{22}$, $E_{33}$ | Halpin-Tsai, $\xi = 2$ | $E^*_2$, $E^*_3$ |
| $G_{12}$, $G_{13}$, $G_{23}$ | Halpin-Tsai, $\xi = 1$ | $G^*_{12}$, $G^*_{13}$, $G^*_{23}$ |
| $\nu_{12}$, $\nu_{13}$ | Rule of mixtures | $\nu^*_{12}$, $\nu^*_{13}$ |
| $\nu_{23}$ | (none) | unchanged |

The ratios are formed and applied exactly as in the table above, against the
same pristine estimates. The constants come from different directions of one
tensor, so the degraded ply compliance is checked with a Cholesky
factorization before it is inverted, and a compliance that is not positive
definite raises `ValueError`. With $\nu_{23}$ held at its pristine value
the condition is $\nu_{23}^2 < E_{22}/E_{33}$: it is met by every preset
for the three preset void shapes and four others (the penny normal to the
fibres, the cylinder across them, a $(1, 1, 0.1)$ penny and a
$(2, 1, 0.5)$ ellipsoid) from $V_p = 10^{-4}$ to the 0.99 clamp. Only a
flat void normal to the transverse in-plane axis, $(3, 0.3, 3)$, a
transverse-crack shape, breaks it, from $V_p \approx 0.4$.

For spherical voids $\mathbf C^*$ is isotropic, and the two mappings agree
to round-off: within $10^{-12}$ in the ply stiffness and, on the production
meshes, within $5 \times 10^{-13}$ in the knockdowns, failure indices and
load factors and $2 \times 10^{-11}$ of their maximum in the fields.
T800/epoxy at $V_p = 0.03$, retention of each constant:

| Void | Mapping | $E_{11}$ | $E_{22}$ | $E_{33}$ | $G_{12}$ | $G_{13}$ | $G_{23}$ |
|---|---|---|---|---|---|---|---|
| penny $(3, 3, 0.3)$ | isotropic | 0.9990 | 0.885 | 0.885 | 0.899 | 0.899 | 0.899 |
| penny $(3, 3, 0.3)$ | directional | 0.9997 | 0.968 | 0.741 | 0.968 | 0.847 | 0.847 |
| cylinder $(3, 1, 1)$ | isotropic | 0.9995 | 0.942 | 0.942 | 0.945 | 0.945 | 0.945 |
| cylinder $(3, 1, 1)$ | directional | 0.9997 | 0.932 | 0.932 | 0.949 | 0.949 | 0.935 |
| sphere | either | 0.9995 | 0.946 | 0.946 | 0.948 | 0.948 | 0.948 |

The penny loses more than twice as much through the thickness as the
projection says ($E_{33}$ 26 % against 11.5 %) and less than a third as
much in the plane ($E_{22}$ 3.2 %). The cylinder along the fibres leaves the
$2$-$3$ plane isotropic and softens $G_{23}$, the shear in that plane, more
than $G_{12}$ and $G_{13}$. On the production meshes with uniform penny
porosity at 3 % the short-beam (ILSS) knockdown drops from the 0.930 of `'isotropic'` to
0.876 and the compression knockdown rises from 0.985 to 0.995, since flat voids
parallel to the load hardly carry it; the solve costs the same. With
`strength_degradation='stiffness'` the interlaminar strengths follow the same tensor; with the default
strength rule no strength depends on the mapping ({doc}`failure`).

The mapping of a solve is recorded on the results,
{attr}`FieldResults.porosity_degradation
<porosity_fe.FieldResults.porosity_degradation>` (`'long_voids'` for a
`FieldResults` built directly), in `summary().details` and in the `solver`
block of the JSON export, next to the element formulation (schema 1.3,
additive: {func}`~porosity_fe.load_results_from_json` gives a file written
before the field existed `'isotropic'`, the only mapping then). The app
offers it as the sidebar's "FE porosity degradation", and
`porosity-analyze` as `--porosity-degradation` of all its FE
solves and its material cards ({doc}`../cli`). The directional mapping is not
calibrated against measured out-of-plane constants of porous laminates.

**Penny-crack limit.** As the aspect ratio $\gamma = c/a$ of aligned
oblate voids goes to zero at a fixed crack density $\rho = N a^3$ (so
$V_p = \tfrac43 \pi \rho \gamma$), the Mori-Tanaka compliance tends to
that of non-interacting parallel penny cracks (Kachanov 1992, *Appl. Mech.
Rev.* 45(8); Budiansky & O'Connell 1976):

$$
\Delta S_{33} = \frac{16 (1 - \nu^2)\,\rho}{3E}, \qquad
\Delta S_{44} = \Delta S_{55} = \frac{32 (1 - \nu^2)\,\rho}{3 (2 - \nu) E},
$$

with no in-plane change (engineering shear; $E$, $\nu$ of the matrix). For
the T800 matrix at $\rho = 0.05$ the computed over the closed-form
$\Delta S_{33}$ is 1.106, 1.010, 1.001, 1.000 at $\gamma = 10^{-1}$,
$10^{-2}$, $10^{-3}$, $10^{-4}$, and $\Delta S_{55}$ 1.239, 1.023, 1.002,
1.000; the error is first order in $\gamma$, and the in-plane change is of
order $V_p$ (`tests/test_homogenization.py`). These are at the exact void
fraction. The Mori-Tanaka cache rounds $V_p$ to $10^{-6}$, so through it the
same ratios read 1.010, 0.999, 1.003 at $\gamma = 10^{-2}$ to $10^{-4}$,
where $V_p$ is $2 \times 10^{-3}$ to $2 \times 10^{-5}$.

The directional mapping is not calibrated. It is selectable in the app
(sidebar "FE porosity degradation") and in `porosity-analyze
--porosity-degradation`.

### Comparison with measured out-of-plane data

A literature pass (November 2026, 15 sources examined) found no static
$E_{33}$, $G_{13}$ or $G_{23}$ measured against void content. It found the
through-thickness stiffness $C_{33} = \rho V^2$ from ultrasonic velocity,
curved-beam $Z_t$ (ASTM D6415) and V-notch $S_{13}$ (ASTM D5379). The
ratios below are against each study's lowest-void specimen. The
predictions use the void shape the study reports, or the assumption
marked, with the preset closest to the material. The columns are the values of
`porosity_degradation=`; the strengths ($Z_t$, $Y_t$, $S_{13}$) are predicted with
`strength_degradation='stiffness'`, the only rule under which they can depend on it:

| Study | Property | Void content | Measured | Default | Diluted | Isotropic | Directional |
|---|---|---|---|---|---|---|---|
| Ishii et al. 2016[^ishii] (UTS50/135 UD) | $C_{33}$ (2.25 MHz) | 0 to 7.1 % | 0.648 at 7.1 % | 0.715 | 0.752 | 0.852 | 0.751 |
| Jeong 1990[^jeong] (carbon/epoxy UD, QI) | $C_{33}$ (2 and 5 MHz) | 0.2 to 6.5 % | 0.56 to 0.63 at 6.5 % (UD) | 0.66 | 0.76 | 0.855 | 0.713 |
| Aratama et al. 2017[^aratama] (UTS50/135 UD) | $Z_t$, curved beam | 0 to 6.0 % | 0.50 at 6.0 % | 0.933 | 0.933 | 0.933 | 0.872 |
| Patlolla et al. 2012[^patlolla] (carbon/epoxy tape, 30 plies, four angles) | $Z_t$, curved beam | 0.5 to 5.8 % | 0.52 at 5.8 % | 0.930 | 0.930 | 0.930 | 0.930 |
| Aratama et al. 2019, the same laminates | $Y_t$, D3039 | 0 to 7.1 % | 0.73 at 7.1 % | 0.922 | 0.922 | 0.922 | 0.922 |
| Ancelotti et al. 2010[^ancelotti] (F584 8HS fabric) | $S_{13}$, V-notch | 0.3 to 8.8 % | 0.838 at 8.8 % | 0.901 | 0.901 | 0.901 | 0.877 |

Shapes, as radii (along the fibres, across them, through the thickness):

- **Ishii and Aratama:** the CT shape, (10, 1.9, 1). The two papers very probably test the same panels.
- **Jeong UD:** an assumed (10, 3, 1).
- **Ancelotti:** an assumed (1, 1, 0.5).
- **Patlolla:** spheres; the shape is not given.

The predictions are the library's own ratios, with `T700_epoxy` standing in for
UTS50 and for the strength tests, and `AS4_3501_6_epoxy` for Jeong's laminates.

- **Stiffness.** The default is the closest of the four in both studies, and still loses a little too
  little. With its own shape instead of the CT one, three times as wide as high, it gives 0.63 for
  Ishii et al. Of the two mappings for voids that replace resin the directional
  one is closer. Their mean absolute error over each $C_{33}$ series is:
  - Ishii: 0.054 directional against 0.109 isotropic;
  - Jeong: 0.011 to 0.095 against 0.087 to 0.170.

  The isotropic option keeps $E_{22}$ and $E_{33}$ in step. On the UTS50
  laminates $E_{22}$ stays at 0.88 or more at 7.1 % voids while $C_{33}$
  falls to 0.65.

  Both of these under-predict the loss with the measured shape. An
  effective penny about 5 to 6 times as wide as it is thick, radii about
  (1, 1, 0.17), fits the $C_{33}$ of both studies with the directional
  option to an rms error of 0.03 to 0.05. That is a fit to dynamic
  velocities and absorbs effects the smeared model leaves out, such as
  interply resin layers that thicken with porosity. It is not adopted.
- **Strength.** No mapping comes near with the square-root rule of the table
  (`strength_degradation='stiffness'`), which reads the softening of the
  resin whatever the mapping, and gives
  about 1 to 2 % of $Y_t$ per 1 % voids against 3.9 % measured. Curved-beam
  $Z_t$ falls 8.3 % per 1 % voids (Aratama) and 9 to 11 % (Patlolla), against about 1 % predicted. The
  calibrated rule, the default, does not read the mapping. It gives $Z_t$ a coefficient of its own, 10.0,
  and keeps 0.55 where Aratama et al. measured 0.50 and 0.59 where Patlolla et al. measured 0.52. That takes a little too
  little: the two series support 11.6 and 12 to 14. It is the opposite of transverse tension
  in the plane, where the studies average 4.2 and 6.6 is in use ({doc}`empirical`): it keeps 0.63 of $Y_t$, against
  0.73 measured. $S_{13}$ follows the law of interlaminar shear and keeps 0.43 at 8.8 % voids, against the 0.838 of
  Ancelotti et al.'s fabric, far beyond the 5 % the law is calibrated to. The
  directional option's extra $Z_t$ penalty goes the right way: with the
  `penny` preset it matches the measured $Z_t / Y_t$ at 3 % voids, 0.855
  against 0.848, but not at 6 %.
- **Not calibrated.** One study gives $Z_t$ and $Y_t$ on the same
  laminates. That is too little to calibrate the directional ratio on, so the
  directional mapping stays opt-in.

[^ishii]: Ishii, Y., Biwa, S., Kuraishi, A. (2016). Compos. Struct. 152, 645, doi:10.1016/j.compstruct.2016.05.054; author manuscript at hdl.handle.net/2433/230378.
[^jeong]: Jeong, H. (1990). Ultrasonic characterization of elastic constants and defects in composite materials. PhD thesis, Iowa State University, doi:10.31274/rtd-180813-12812.
[^aratama]: Aratama, S., Hashizume, R., Koga, K., Nishikawa, M., Hojo, M. (2017). J. Japan Soc. Compos. Mater. 43(5), 181, doi:10.6089/jscm.43.181.
[^ancelotti]: Ancelotti Jr., A.C., Pardini, L.C., Bezerra, E.M., Roach, J.D. (2010). Materials Research 13(1), 63, doi:10.1590/S1516-14392010000100014.

## Verification against a periodic unit cell

Mori-Tanaka is a mean-field estimate: it knows the void volume fraction and
shape, but not how the voids are arranged. To check it, an internal
verification tool (`porosity_fe.fe._rve`, not public API) computes the
stiffness of a periodic array of identical voids with the package's own
elements, and compares it with `_mt_effective_stiffness` for the same
matrix, void shape and void fraction.

### Method

**Cell.** A cube of isotropic matrix (the T800 preset: $E_m = 3500$ MPa,
$\nu_m = 0.35$) with one centred, axis-aligned ellipsoidal void, meshed
with $n^3$ elements. The void is the set of elements whose centroid lies
inside the ellipsoid ({class}`~porosity_fe.VoidGeometry` and the void
elements of {class}`~porosity_fe.CompositeMesh`), with the 1 MPa stiffness
of the explicit-void path; every other element is pristine matrix, with no
smeared porosity. The void is therefore a voxel staircase of the
ellipsoid, and Mori-Tanaka is evaluated at the *voxel* void fraction: on a
$12^3$ cell it differs from the nominal ellipsoid volume by up to 8 % for a
sphere and 20 % for a thin penny. The 1 MPa void raises the cell stiffness
over that of an empty void by at most 0.02 % (sphere) and 0.3 % (crowded
penny).

**Periodic boundary conditions.** The displacement is
$\mathbf u = \bar{\boldsymbol\varepsilon}\,\mathbf x + \mathbf w$ with a
uniform macroscopic strain $\bar{\boldsymbol\varepsilon}$ and a periodic
fluctuation $\mathbf w$. Each node on a maximum face is tied to its image
on the opposite face, $\mathbf u(\mathbf x + \mathbf L) = \mathbf u(\mathbf x)
+ \bar{\boldsymbol\varepsilon}\,\mathbf L$, through the solver's constraint
reduction $\mathbf u = \mathbf T \mathbf u_r + \mathbf g$ ({doc}`fe`, edge
and corner nodes tied in chains that end at the origin corner). That
corner is pinned at $\bar{\boldsymbol\varepsilon}\,\mathbf x$ to remove the
rigid translations; nothing else is constrained, so it carries no force.
The six unit macro-strains (engineering shear, Voigt order
$[11, 22, 33, 23, 13, 12]$) give the six columns of the cell stiffness as
volume-averaged stresses. The tests (`tests/test_rve.py`) check that a
homogeneous cell returns $\mathbf C_m$ to $10^{-14}$ with $\mathbf u =
\bar{\boldsymbol\varepsilon}\,\mathbf x$ at every node, and that a cell
with a void has a mean strain of exactly $\bar{\boldsymbol\varepsilon}$, a
symmetric stiffness equal to $\mathbf u_i^\mathsf{T} \mathbf K \mathbf u_j /
V$ (Hill-Mandel) and no force on the pinned corner, for both element
formulations.

**Cost.** A $24^3$ cell has 41,469 unknowns after the periodic reduction
and takes about 35 s per element formulation. The ties wrap the mesh into
a torus, on which SuperLU's minimum-degree ordering fills poorly; a
geometric nested-dissection ordering cuts the factorization time four- to
sixfold.

### Results

Cell stiffness over Mori-Tanaka, $24^3$ cell, `'hex8i'`. $K$ and $\mu$ are
the isotropic (Voigt-average) projections that the FE path takes from the
Mori-Tanaka tensor (see above); the penny is an oblate spheroid of aspect
5 (radii $1 : 1 : 0.2$), its axis along $z$.

| Void | $V_p$ (voxel) | MT $C_{11}/C_{m,11}$ | MT $C_{33}/C_{m,11}$ | $C_{11}$ | $C_{33}$ | $C_{12}$ | $C_{44}$ | $C_{66}$ | $K$ | $\mu$ |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 0.020 | 0.945 | 0.945 | 0.999 | 0.999 | 0.997 | 0.999 | 0.999 | 0.998 | 0.999 |
| sphere | 0.049 | 0.875 | 0.875 | 0.998 | 0.998 | 0.992 | 0.993 | 0.993 | 0.995 | 0.998 |
| sphere | 0.100 | 0.765 | 0.765 | 1.000 | 1.000 | 0.983 | 0.980 | 0.980 | 0.991 | 0.995 |
| penny | 0.018 | 0.943 | 0.854 | 0.997 | 1.007 | 0.995 | 0.992 | 0.999 | 0.999 | 0.998 |
| penny | 0.051 | 0.859 | 0.666 | 0.991 | 0.994 | 0.981 | 0.968 | 0.996 | 0.986 | 0.988 |
| penny | 0.082 | 0.797 | 0.544 | 0.979 | 0.929 | 0.950 | 0.896 | 0.998 | 0.945 | 0.963 |
| penny | 0.098 | 0.769 | 0.495 | 0.961 | 0.811 | 0.907 | 0.792 | 1.002 | 0.880 | 0.925 |

`'hex8'` reads up to 0.5 % stiffer than `'hex8i'` (up to 1.1 % in $C_{33}$
and $C_{13}$ of the crowded pennies).

Refinement of the cell at $V_p \approx 0.05$ (FE / MT, `'hex8i'`, with
`'hex8'` in parentheses):

| Void | Elements | $V_p$ (voxel) | $C_{11}$ | $C_{33}$ | $C_{12}$ | $C_{44}$ |
|---|---|---|---|---|---|---|
| sphere | $12^3$ | 0.0509 | 0.998 (1.000) | 0.998 (1.000) | 0.991 (0.994) | 0.995 (0.997) |
| sphere | $16^3$ | 0.0508 | 0.996 (0.998) | 0.996 (0.998) | 0.988 (0.991) | 0.992 (0.994) |
| sphere | $24^3$ | 0.0486 | 0.998 (0.999) | 0.998 (0.999) | 0.992 (0.993) | 0.993 (0.994) |
| sphere | $32^3$ | 0.0500 | 0.999 (0.999) | 0.999 (0.999) | 0.992 (0.994) | 0.993 (0.993) |
| penny | $12^3$ | 0.0602 | 1.008 (1.011) | 1.135 (1.143) | 1.018 (1.023) | 1.006 (1.010) |
| penny | $16^3$ | 0.0547 | 0.990 (0.993) | 1.009 (1.016) | 0.978 (0.983) | 0.956 (0.960) |
| penny | $24^3$ | 0.0509 | 0.991 (0.993) | 0.994 (0.999) | 0.981 (0.984) | 0.968 (0.970) |
| penny | $24 \times 24 \times 48$ | 0.0498 | 0.993 (0.994) | 0.982 (0.986) | 0.983 (0.985) | 0.969 (0.971) |

The voxel void fraction does not converge monotonically, and neither do the
ratios. For the sphere they settle within 0.1 % from $24^3$ on (a $32^3$
cell takes about three minutes). The thin penny needs more elements through
its thickness: on a $12^3$ cell it is two elements thick and the cell is
13 % too stiff out of plane, and on the $24^3$ cell $C_{33}$ is still about
1 % high, so the out-of-plane gaps of the pennies below are, if anything,
slightly underestimated.

### Conclusions

- **Spherical voids** (the shape the older rules take unless given one): Mori-Tanaka is
  trustworthy over the calibrated range and beyond. The normal
  stiffnesses agree within 0.2 % up to $V_p = 0.10$, and the bulk and shear
  moduli within 1 %. At $V_p = 0.05$ the $C_{11}$ knockdown is 12.5 % from
  Mori-Tanaka and 12.7 % from the cell. The single shear terms differ by
  up to 2 % because a simple cubic array is not isotropic: at
  $V_p = 0.10$, $C_{44}$ is 2.0 % below the Mori-Tanaka shear modulus and
  $(C_{11} - C_{12})/2$ 1.7 % above it, so the isotropic estimate lies
  between the array's two shear moduli. The cell's bulk modulus stays just
  below Mori-Tanaka's (0.5 % at 0.05), consistent with Mori-Tanaka being
  the Hashin-Shtrikman upper bound for spherical voids.
- **Dilute oblate voids**: for the aspect-5 penny the two agree within
  1 % at $V_p = 0.02$ and within 3.5 % at 0.05 (worst $C_{44}$).
- **Crowded oblate voids**: Mori-Tanaka has no notion of void spacing, and
  once neighbouring pennies come close it overestimates the out-of-plane
  stiffness. At $V_p = 0.08$ (ligament between neighbours 8.6 % of the
  cell, two elements) the cell is 7 % softer in $C_{33}$ (9 % on the
  $24 \times 24 \times 48$ cell) and 10 % in $C_{44}$; at $V_p = 0.10$ the
  pennies span 98.5 % of the cell width, the
  ligament is thinner than one element at any affordable resolution, and
  the voxel voids touch their neighbours on the $24^3$ cell (not on the
  $16^3$ one, where the gap is 13 % in $C_{33}$ instead of 19 %). The
  result then depends on how the cell is designed, not only on the
  micromechanics: Mori-Tanaka is not a reliable estimate for oblate voids
  at a local $V_p$ near 0.1, which clustered porosity reaches at a modest
  mean (the `'clustered'` profile peaks at 2.4 times the mean at the
  mid-plane and 4.8 times at the surface). The isotropic projection of
  `'isotropic'` and `'diluted'` softens the error but keeps it: 5.5 % in $K$ and
  3.7 % in $\mu$ at 0.08, 12 % and 7.5 % at 0.10. With
  `porosity_degradation='directional'` nothing softens it: the out-of-plane
  constants come straight from $C^*_{33}$ and $C^*_{44}$, which are 7 to
  10 % too stiff at a local $V_p$ of 0.08 and about 20 % at 0.10, so the
  directional mapping *underestimates* the out-of-plane loss of crowded
  pennies. The in-plane shear $C_{66}$ of the pennies stays within 0.5 % in
  every case.
