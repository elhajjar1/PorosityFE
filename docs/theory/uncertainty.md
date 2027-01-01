# Uncertainty propagation

## Empirical knockdown

{func}`~porosity_fe.propagate_uncertainty` samples uncertain inputs and
runs each draw through
{meth}`EmpiricalSolver.get_failure_load <porosity_fe.EmpiricalSolver.get_failure_load>`.
It reports percentiles (by default 5/50/95) of the knockdown and the failure
stress. The deterministic pipeline is unchanged.

Three kinds of input can vary:

Material fields
: `covs={'sigma_1c': 0.05, ...}` gives a truncated lognormal with that
  coefficient of variation. `spec={field: (dist, param)}` chooses the
  distribution: `'lognormal'`, `'normal'` (param = CoV) or `'uniform'`
  (param = fractional half-width). Draws are clipped to stay physical:
  moduli and strengths stay positive and $V_f$ stays below the hexagonal
  packing limit $\pi / (2\sqrt3)$.

Porosity
: `vp_cov` makes the specimen-average $V_p$ lognormal about the nominal
  value, clipped to $[0, 1]$.

Knockdown coefficient
: `coef_cov` makes the calibrated coefficient for the mode ($\alpha$, $n$
  or $\beta$) a median-preserving lognormal. The layup scaling
  (`EmpiricalSolver.layup_scale`) is applied on top. `coef_cov='studies'` takes the
  scatter between published studies, below. It is the default of `porosity-analyze --uq`
  and of the web app; in Python nothing scatters unless you name it.

The knockdown is a function of $V_p$ and the coefficient only. Scatter in
the material strengths therefore widens the failure-stress band but leaves
the knockdown band at zero width. The coefficient is usually the dominant
uncertainty.

Sampling is plain Monte Carlo (`method='monte_carlo'`) or Latin hypercube
(`'lhs'`). Both are reproducible with `seed=`. Results can be written to
JSON with {func}`~porosity_fe.save_uq_results_to_json`.
`porosity-analyze --uq` and the web app expose the same calculation for
the strength modes.

Every result also ranks the scattered inputs by their effect on each output
(`result['sensitivity']`, see [Which inputs matter](#which-inputs-matter)),
from their values in every draw (`result['samples']['inputs']`). For the
knockdown $K_D = e^{-\alpha V_p}$ the variance of $\ln K_D$ is
$(\alpha\,\sigma_{V_p})^2 + (V_p\,\sigma_\alpha)^2$ to first order, so with CoVs of
0.2 on $V_p$ and 0.1 on $\alpha$ the shares are 0.8 and 0.2. The ranking gives
0.81 and 0.19 over 400 Latin-hypercube draws (`seed=0`), and puts a strength's
share of the knockdown at zero.

The empirical toughness modes `mode_I_toughness` and `mode_II_toughness`
({doc}`empirical`, "Toughness modes") go through the same function, with
the law as `toughness_knockdown=`: `covs={'G_Ic': ...}` (or `'G_IIc'`)
scatters the pristine toughness, and `coef_cov` the law's $b$ for the mode
about its nominal value (the uncalibrated placeholder by default; the
`'exponential'` or `'linear'` law). `failure_stress` is then the toughness
in N/mm (`failure_stress_units` says so), or `None` when the material has
no pristine toughness, and the result carries `toughness_uncalibrated`,
the flag of the nominal result.

(a-band-for-a-laminate-without-tests)=
### A band for a laminate without tests

The scatter of your own coupons about a fitted law says how well the coefficient is
known *for them*. For a laminate you have not tested, the question is how far its
coefficient may be from the calibrated one, and the published studies answer that:
their coefficients scatter by 45 % (interlaminar shear, transverse tension) to 68 % (tension)
about it ({doc}`empirical`, "What each study supports").

```python
propagate_uncertainty(0.03, 'T800_epoxy', 'ilss', vp_cov=0.1, coef_cov='studies',
                      method='lhs', seed=0)['knockdown']['percentiles']
# p5 0.535, p50 0.743, p95 0.866; with coef_cov=0.1: 0.685, 0.741, 0.788
```

To see whether such a band holds a laminate it has not seen, every study was left out
of the scatter it was compared with. Of the 196 strengths measured up to 5 % voids the
5 to 95 % band then holds 54 %, against 24 % with an assumed CoV of 0.1, and 75 %
against 63 % with a 5 % scatter of the strength added ({doc}`../research`, "Uncertainty of
the empirical knockdown", has the table by strength). That is why it is the default of `--uq`
and of the app, and why it is still not enough: a band that says 90 % should hold 90 %.

Three limits. The scatter comes from 4 to 17 datasets per mode, some of them from one paper,
so it is itself uncertain. In compression, tension and in-plane shear the band holds only 26 to
33 % of the points, and 58 to 75 % with the scatter of the strength added.
It includes the scatter of each study's own coupons. And it is a scatter about the
calibrated value, up to 5 % voids: it does not cover the error of the law beyond that. It
is not a design allowable.

## Delamination load factor

The critical load factor $\lambda_c$ of a delamination
({doc}`delamination`, "Growth criterion and load factor") is a point
value, though its inputs scatter: the pristine toughness $G_{Ic}$,
$G_{IIc}$, $G_{IIIc}$ and the Benzeggagh-Kenane exponent $\eta$ of the
material, and the porosity-toughness coefficients $b_\text{I}$,
$b_\text{II}$, $b_\text{III}$, which are uncalibrated placeholders by
default. {func}`~porosity_fe.fracture_load_factor_uncertainty` and
{meth}`FieldResults.fracture_load_factor_uncertainty <porosity_fe.FieldResults.fracture_load_factor_uncertainty>`
put a band on it.

**One solve.** The analysis is linear, so the energy release rates of the
front from one FE solve do not depend on the toughness. Every draw
re-evaluates the factor of every front node,

$$
\lambda_{c,i} = \sqrt{G_c(\psi_i) / G_{T,i}} ,
$$

with $G_c$ from that draw's inputs, without solving again. Under a thermal
prestress ($\mathbf u = \mathbf u_T + \lambda \mathbf u_M$) the draws are
not a rescaling: each takes the smallest positive root of
$G_T(\lambda) = G_c(\psi(\lambda))$ per node, vectorised over the draws
(bracketed on the grid of the deterministic root, then bisected), which
agrees with {func}`~porosity_fe.fracture_load_factors` on the same inputs
to about $10^{-13}$. The contact set of the applied state is held, as the
deterministic factor already assumes. A combined solve keeps the
mechanical and the residual part of its front (`crack_front.parts`) for
this. The band's value per draw is the smallest factor over the front, and
`governing_fraction` gives the share of the draws in which each node
governs.

```python
r = solver.solve('flexure_3pt', applied_load=-100.0)        # with a Delamination
band = r.fracture_load_factor_uncertainty(
    material, covs={'G_Ic': 0.05, 'G_IIc': 0.07},
    n_samples=2000, method='lhs', seed=0, required_load_factor=1.5)
band.nominal, band.percentiles        # r.fracture_load_factor, {'p5': ..., 'p50': ..., 'p95': ...}
band.probability_below(1.5)           # share of the draws below 1.5
```

The method takes the solve's porosity-toughness law, prestress and
`load_factor_basis`, and refuses a material whose toughness does not
reproduce the solve's load factor.

**Inputs.** The vocabulary is that of the empirical band: `covs={field:
cov}` is a median-preserving lognormal, `spec={field: (dist, param)}` a
lognormal, normal or uniform; Monte Carlo or Latin hypercube, seeded. The
fields are `'G_Ic'`, `'G_IIc'`, `'G_IIIc'`, `'bk_eta'` (clipped to a
positive floor, as {meth}`MaterialProperties.perturb
<porosity_fe.MaterialProperties.perturb>` does) and `'b_I'`, `'b_II'`,
`'b_III'` (clipped at 0, so the law never raises the toughness). An unset
`G_IIIc` follows `G_IIc` and an unset `b_III` follows `b_II`, draws
included; scattering an unset one raises. Naming any other field
(stiffness, strength, porosity) raises: it changes $G$ and would need a
solve per draw. Draws are independent between fields.

**No default scatter.** Nothing scatters unless you name it. Published
scatter is scarce, and what follows are starting points, not defaults:

| Input | CoV | Source |
|---|---|---|
| $G_{Ic}$, IM7/8552 | 1.5 to 5.5 % | Czabaj and Ratcliffe 2013, doi:10.1016/j.compscitech.2013.09.008 |
| $G_{IIc}$, IM7/8552, precracked | 6.5 to 7.6 % | O'Brien et al., NASA/TM-2010-216838 |

Both are one material and one laboratory. The precracking method alone
moves the mean $G_{Ic}$ of IM7/8552 by 13 % (0.206 N/mm fatigue
precracked against 0.237 from the insert), more than the scatter within a
method. The spread of the placeholder coefficients, $b_\text{I}$ from 4.97
to 7.45 and $b_\text{II}$ from 12.7 to 15.9 ({doc}`delamination`, "Porosity
and toughness"), is disagreement between two-point estimates from
different studies, not measured scatter.

**The band.** {class}`~porosity_fe.FractureLoadFactorBand` holds the
nominal value (the deterministic `fracture_load_factor`), the draws per
node and over the front, their mean, standard deviation, extremes and
percentiles (an infinite factor, where a draw drives no node, stays
infinite), `governing_fraction`, the inputs and their scatter, the law and
`load_factor_basis`. `probability_below(r)` is the share of the draws
below a load factor `r` (`probability_below_required` at the
`required_load_factor` passed in): an estimate under the input
distributions that were entered, **not a disposition**. The tool
recommends no disposition for a delamination (the NCR assessment leaves it
to the MRB), and the band does not change that. `summary()` is the
strict-JSON form that
{meth}`FESolver.export_results(..., fracture_uncertainty=band) <porosity_fe.FESolver.export_results>`
writes as the opt-in `fracture_uncertainty` block (schema 1.3, additive).
The web app's sidebar offers the band once the toughness is entered
(CoVs for $G_{Ic}$, $G_{IIc}$, $\eta$, $b_\text{I}$, $b_\text{II}$; 2000
Latin-hypercube draws), and the Research tab's Defects block shows p5, p50
and p95, a histogram and the share of draws below a factor you enter.

**Verification** (`tests/test_fracture_uncertainty.py`). With no scatter
every draw is the deterministic $\lambda_c$ bit for bit, with and without
a prestress. Every draw equals {func}`~porosity_fe.fracture_load_factors`
on that draw's inputs ($10^{-13}$; with a prestress $10^{-11}$). On a pure
mode I front $\lambda_c = \sqrt{G_{Ic} f_\text{I} / G_T}$, so a lognormal
$G_{Ic}$ with $\sigma = \sqrt{\ln(1 + \text{CoV}^2)}$ gives the
percentiles $\lambda_0 \exp(\sigma\,\Phi^{-1}(p) / 2)$. On a 3 mm UD
double-cantilever beam with $\lambda_0 = 5.712$ and 4000 Latin-hypercube
draws:

| CoV of $G_{Ic}$ | p5 / p50 / p95, band | closed form |
|---|---|---|
| 0.1 | 5.262 / 5.712 / 6.200 | 5.262 / 5.712 / 6.200 |
| 0.3 | 4.488 / 5.712 / 7.270 | 4.487 / 5.712 / 7.272 |

**Not covered.** The band is the toughness inputs' share of the
uncertainty only. It leaves out the porosity field and its measurement,
the stiffness and its knockdown, the geometry and planform of the
delamination, the load, the mesh (the front is a staircase on the grid)
and the model form: linear VCCT with a growth-onset criterion, the
B-K interpolation, and the conservative porosity law, which ignores the
rise of mode I propagation toughness with voids through fibre bridging
({doc}`delamination`, "Porosity and toughness"). The inputs are drawn
independently, though $G_{Ic}$ and $G_{IIc}$ of one material are likely
correlated.

## Random porosity fields

The empirical path sees the specimen-average $V_p$ only. A part's voids are
not spread evenly in the plane: a C-scan or a CT slice stack shows patches
richer and poorer in voids. {meth}`PorosityMap.random <porosity_fe.PorosityMap.random>`
draws such a pattern as a seeded realization of a random field, and
{meth}`PorosityField.random <porosity_fe.PorosityField.random>` returns the
field with that map in the plane and the usual through-thickness profile
(`distribution`, `cluster_location`), recording the seed. This is what the
`seed` of a {class}`~porosity_fe.PorosityField` drives; the constructor stays
RNG-free.

A stationary Gaussian field $g(x, y)$ of zero mean and unit variance, with the
correlation $\rho(\Delta x, \Delta y) = \rho_x(\Delta x)\,\rho_y(\Delta y)$, is
mapped to

$$
V_p(x, y) = \bar V_p \exp\!\left(\sigma g - \tfrac{1}{2}\sigma^2\right),
\qquad \sigma^2 = \ln(1 + \mathrm{CoV}^2),
$$

lognormal with mean $\bar V_p$ and coefficient of variation CoV point by
point, so it stays positive. The kernels are the squared exponential
$\rho(d) = e^{-d^2/(2\ell^2)}$, a smooth field, and the exponential
$\rho(d) = e^{-|d|/\ell}$ per axis, a rough one, with $\ell$ the correlation
length, one or one per axis. The correlation is a product over the axes, so
the field is drawn as $A_x Z A_y^\mathsf{T}$ from a matrix $Z$ of standard
normal variates and the factors of the two axes' correlation matrices (from
their eigendecompositions, which tolerate the singular squared-exponential
matrix of a fine grid). The grid spacing is a quarter of the shorter
correlation length by default, at most 401 points per axis. By default the
realization is scaled so its area average is $\bar V_p$ exactly
(`preserve_mean`): the specimen keeps its measured void content and the field
only rearranges it; values above 1 are clipped and the rest rescaled.

Over 300 draws the pointwise mean and CoV are the requested ones (within 3 %
and 5 %), and the correlation of $\ln V_p$ at one correlation length is
$e^{-1/2}$ (squared exponential) or $e^{-1}$ (exponential) within 0.03
(`tests/test_stochastic_porosity.py`).

## FE uncertainty over random fields

{func}`~porosity_fe.fe_porosity_uncertainty` solves the FE coupon
(`compression`, `tension` or `shear`) once per draw, each with its own random
map. The maps' seeds derive from the study's `seed`, so a study repeats. The
draws can also scatter the specimen average (`vp_cov`) and material fields
(`covs`, `spec`, as above). The CoV and the correlation length have no
defaults: they describe the part.

The {class}`~porosity_fe.FEUncertainty` holds every draw of the knockdown,
effective modulus, first-ply-failure load factors (whole coupon and interior),
the largest failure index and, with a delamination and toughness data, the
fracture load factor. It also holds the nominal solve, with the same average
and no in-plane variation, the statistics and percentiles of each output,
`probability_below`, the ranking of the inputs, and a JSON export
({func}`~porosity_fe.save_fe_uncertainty_to_json`, format `porosity-fe.fe-uq`),
which records the stiffness and strength rules, the void shape and the
through-thickness profile it was run with.
The inputs of a draw are its specimen average `Vp`, its map's peak `Vp_peak`
and in-plane CoV `Vp_spatial_cov`, and each scattered material field.

At a fixed average the stiffness barely moves when the voids are
rearranged: on a cross-ply coupon with CoV 0.8 the knockdown of 12 draws
spreads by less than 0.2 % about the nominal. The first-ply failure load,
which the weakest point sets, spreads far more. On an 8-ply QI coupon in
compression (CoV 0.5, 5 mm, 30 draws, seed 0) its interior value averages
19 % below the uniform field's, with a CoV of 9 %, while the knockdown
spreads by 0.04 %. The local void content of those draws reaches 13 %,
beyond the 5 % the strength law is fitted to, and the law was fitted against
specimen averages of coupons whose voids were not uniform either, so read
that drop as an extrapolation that counts some of the scatter twice. With
`strength_degradation='stiffness'`, which barely reacts to the local void
content, the same draws average 0.4 % below with a CoV of 0.4 %
({doc}`failure`, "Calibrated strengths"). Each
draw reassembles and solves the model: about a second on the production mesh
of an 8-ply laminate.

## Which inputs matter

{func}`~porosity_fe.sensitivity_ranking` ranks the inputs of a sampling
study by their effect on one output, from the draws alone. It works on ranks,
so the output need only be monotone in each input, not linear:

- the Spearman rank correlation $\rho_s$ of each input with the output, whose
  sign is the direction of the effect;
- the standardized rank regression coefficients (SRRC) of a linear regression
  of the output's ranks on all the inputs' ranks at once: each input's effect
  with the others held.

The inputs are listed by $|$SRRC$|$. The share is $\text{SRRC}^2 / \sum
\text{SRRC}^2$, and the regression's $R^2$ says how much of the output's rank
scatter they explain together. For independent inputs the squared SRRC are
the shares of the rank variance and sum to $R^2$ (Saltelli et al., *Global
Sensitivity Analysis: The Primer*, 2008, section 1.2.5). An $R^2$ well below 1
means the effect is not monotone in one input at a time, or depends on
something the inputs do not describe.

A study of random fields ranks two numbers of each map, its peak and its
spread, and how much they explain depends on where the load is taken. On the QI
coupon above $R^2$ is 0.91 for the first-ply-failure load of the whole coupon
and 0.61 for that of its interior; over five such studies (seeds 0 to 4) it is
0.62 to 0.92 and 0.18 to 0.74. The interior leaves out the elements within 3 to
4 mm of the edges, nearly half of them, and in 21 of the 30 maps the peak is
among those. The highest void content of the interior's own elements explains
0.91 of the rank scatter of its load (0.86 to 0.94 over the five studies). So the
load follows the highest void content of the region it is taken over. The
map's numbers say how high its peak is and not where it is, and that is most of
what they miss.

The peak and the spread rise together (rank correlation 0.88 in this study), so
the ranking cannot tell their shares apart: read $R^2$, not their order.

An input that does not vary (to round-off) is left out and listed as constant. A
draw with an infinite output is dropped, and the ranking needs more finite draws
than inputs plus two.

`porosity-analyze --uq` prints the input that drives each mode's failure
stress, and `--fe-uq` the one that drives the first-ply failure load. The
app's Uncertainty and FE uncertainty panels show the ranking tables.
