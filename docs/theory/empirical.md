# Empirical strength knockdown

{class}`~porosity_fe.EmpiricalSolver` predicts a porous strength as

$$
\sigma_f = \sigma_0 \cdot KD_\text{por}(\bar V_p) \cdot KD_\text{env} \cdot KD_\text{fat},
$$

where $\sigma_0$ is the pristine strength for the loading mode,
$KD_\text{por}$ is a calibrated porosity knockdown evaluated at the
specimen-average porosity $\bar V_p$, and the hygrothermal and fatigue
factors ({doc}`fatigue_environment`) are 1 unless requested.

## Loading modes

| Mode | Pristine strength | Dominated by |
|---|---|---|
| `compression` | $\sigma_{1c}$ | fiber and matrix (microbuckling) |
| `tension` | $\sigma_{1t}$ | fiber |
| `shear` | $\tau_{12}$ | matrix |
| `ilss` | $\tau_\text{ilss}$ (short-beam shear) | matrix and interface |
| `transverse_tension` | $\sigma_{2t}$ | matrix |

There is no transverse-compression mode: no dataset in the validation
database measures $\sigma_{2c}$ against porosity. The FE failure criteria
still use $\sigma_{2c}$.

Two further modes, `mode_I_toughness` and `mode_II_toughness`, return the
porosity knockdown of the interlaminar toughness instead of a strength
(see [Toughness modes](#toughness-modes)). They are optional: no sweep,
report or app view includes them.

## Knockdown laws

Each law takes $V_p$ as a fraction and returns $KD \in (0, 1]$, with
$KD(0) = 1$. All three live in one table,
`porosity_fe.empirical._KNOCKDOWN_LAWS`, which every code path reads.

Judd-Wright
: $KD = e^{-\alpha V_p}$. For small $V_p$, $KD \approx 1 - \alpha V_p$, so
  $\alpha$ is the fractional strength loss per unit $V_p$. Judd & Wright
  (1978) reported ILSS falling about 7 % per 1 % voids, i.e.
  $\alpha \approx 7$.

Power law
: $KD = (1 - V_p)^n$. The form follows Mackenzie's (1950) spherical-void
  elasticity, generalized empirically (Rice 2005). $n = 1$ is a simple
  area reduction; $n > 1$ adds stress concentration.

Linear
: $KD = \max(1 - \beta V_p,\ 0)$. This is the direct reading of Judd &
  Wright's linear data. It reaches zero at $V_p = 1/\beta$, so it is only
  meaningful at low porosity.

## Calibrated coefficients

The compression and tension coefficients below ({class}`~porosity_fe.Calibration`)
were fitted to an earlier data file for the Elhajjar (2025) $[0/45/90/-45/0]_s$ coupons,
whose 27 points per strength are not in the paper. The coupons themselves were digitized
from its Fig. 5a in December 2026: 22 in compression and 29 in tension, from 0.07 to 11.5 %
voids. With a free intercept ({func}`~porosity_fe.fit_knockdown`) they support:

| Mode | $\alpha$ in use | All coupons | Up to 5 % voids |
|---|---|---|---|
| `compression` | 6.9 | 2.6 ± 0.4 | 2.5 ± 0.8 |
| `tension` | 3.9 | 1.1 ± 0.4 | -0.5 ± 0.7 |

The values in use take more off than these coupons lost: at 10 % voids they keep 0.50 and 0.68
where the curves the paper draws through its coupons keep 0.75 and 0.84. That is the safe side.
These two have not been changed; that is a decision for the owner of the calibration, with the other studies in view
([below](#what-each-study-supports)). The paper has no shear or ILSS strengths.

The coefficients of `shear` and `transverse_tension` are the highest that a study read from its
paper supports up to 5 % voids, Stamopoulos et al. (2016) for both (5.96 and 6.56, and 5.27 and
5.71 in the linear law). They were lowered to it by the owner's decision of 2026-12-30; until
then they were 8.0 and 10.0, above every study, and `transverse_tension` was a copy of `ilss`. The
power-law exponents were below that study's already and stay. What the `ilss` value was fitted to is
not on record.

Every quasi-isotropic and in-plane isotropic layup uses the coefficients unscaled.

| Mode | $\alpha$ (Judd-Wright) | $n$ (power law) | $\beta$ (linear) |
|---|---|---|---|
| `compression` | 6.9 | 2.8 | 5.5 |
| `tension` | 3.9 | 1.8 | 3.5 |
| `shear` | 6.0 | 3.5 | 5.3 |
| `ilss` | 10.0 | 4.5 | 9.0 |
| `transverse_tension` | 6.6 | 4.5 | 5.7 |

The tensile strength through the thickness ($Z_t$), which only the FE path reads, has a coefficient
of its own, 10.0 (`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`): curved-beam tests lose more
than transverse tension in the plane ({doc}`micromechanics`).

**Validity.** The bound is $V_p \lesssim 0.05$, where most of the data lie. Above that
the solver emits a `UserWarning`. Beyond the bound the compression law is
conservative on both datasets that go there: the quasi-isotropic
coupons of Cinquin et al. 2007 (`cinquin_2007_qi`, artificial porosity)
keep 0.79 to 0.83 of their strength at 7.8 to 11 % voids, where
$e^{-6.9 V_p}$ gives 0.46 to 0.58, and those of Elhajjar (2025) 0.72 to 0.94 at 6.5 to 11.5 %.
Within the bound the evidence is mixed: two studies support 8.8 and 9.1, while the
Elhajjar (2025) coupons support 2.5 and the
quasi-isotropic graphite/epoxy of Uhl et al. 1988 (`uhl_1988`) loses
10.6 % from 0.34 to 4.05 % voids: the fit printed in that paper is
$\alpha = 3.1$. {meth}`~porosity_fe.EmpiricalSolver.get_failure_load`
checks the specimen average. {meth}`~porosity_fe.EmpiricalSolver.apply_loading`
also checks the local peak of a clustered or interface profile, because its
per-node field evaluates the law at the local $V_p$.

## What each study supports

The coefficients above are one number per mode. Fitted to each study of the
validation database on its own, up to 5 % voids and with a free void-free strength
({func}`~porosity_fe.fit_knockdown`), the Judd-Wright coefficient is:

| Mode | $\alpha$ used | Datasets | Lowest to highest | Mean ± standard deviation | Scatter about $\alpha$ |
|---|---|---|---|---|---|
| `compression` | 6.9 | 4 | 2.5 to 9.1 | 5.9 ± 3.6 | 0.47 |
| `tension` | 3.9 | 7 | -0.5 to 5.9 | 2.0 ± 2.0 | 0.68 |
| `shear` | 6.0 | 4 | -0.5 to 6.0 | 2.8 ± 2.9 | 0.67 |
| `ilss` | 10.0 | 17 | 2.3 to 14.2 | 7.2 ± 3.6 | 0.45 |
| `transverse_tension` | 6.6 | 5 | 1.7 to 6.6 | 4.2 ± 1.9 | 0.45 |

A study is here one dataset: the coupons of one material and one test condition. A paper with two
materials gives two, so the 17 datasets of interlaminar shear come from 11 papers, the 7 of tension
from 5 and the 5 of transverse tension from 4. With one mean value per paper the last column would
read 0.46, 0.72 and 0.39 for these three.

None of the coefficients in use is a mean of these studies. Those of compression, tension
and interlaminar shear are within one standard deviation of it. Those of in-plane
shear and transverse tension are the highest study's, so on the other laminates the law takes too much
off. That is on purpose: with the mean of the studies 8 of the 26 strengths measured in those two
modes up to 5 % voids would be more than 5 points below the law, against 3 now. In tension six of
the seven studies are below the coefficient in use, and the seventh is not checked against
its paper. What the table shows is how much one laminate
differs from another: by about a half in most modes, and by as much as the
mean is worth in tension and in-plane shear, where one in-plane study (carbon/PEEK) found no loss up to
2.7 % voids and another a loss of 6 % per 1 %. The average void content leaves out what
the sources blame for it: the shape and size of the voids, where they sit, and the resin.
Olivier et al. (1995) cured two prepregs on the same kind of schedule: one lost 37 % of its
interlaminar strength at 8.4 % voids, the other 14 % at 6.8 %. They blame the larger voids of the
first, which their figures show at 4 to 5 % voids but not at the highest void contents, and
conclude that the void content alone is not a suitable input. In Jeong (1997) a tape with
flat voids between the plies supports 9.4 over all its points and two fabrics with round ones 6.5 and 3.4.

### By how the voids were made

Every strength and modulus dataset records how its voids were made (`void_origin`). The table puts the
coefficients of all modes together, each over the one in use for its mode, so 1 is a
study that follows the law and below 1 one that lost less
(`validation.validate_all.coefficients_by_void_origin`):

| Voids from | Entries | Lowest to highest | Mean ± standard deviation |
|---|---|---|---|
| Added agent | 4 | 0.71 to 1.33 | 1.05 ± 0.29 |
| Atmospheric cure | 3 | 0.23 to 1.28 | 0.62 ± 0.57 |
| Consolidation pressure | 22 | -0.13 to 1.52 | 0.55 ± 0.39 |
| Resin infusion | 2 | 0.40 to 0.74 | 0.57 ± 0.24 |
| Not stated | 6 | 0.45 to 1.42 | 0.81 ± 0.39 |

*Consolidation pressure* is a lower or later pressure in the autoclave, press or die;
*atmospheric cure* no more than a vacuum bag; *added agent* a blowing agent or water between
the plies. These classes do not separate the studies: the laminates whose voids come from the
pressure alone span nearly the whole range, and the means of the classes differ by less than the
scatter within them. The laminates with water or a blowing agent lost the most, but they are four
entries from two papers. What the papers that compare laminates point to is finer than the class:
the size and shape of the voids (Olivier et al. 1995, Jeong 1997), which few of them report in
numbers. So the law takes no input for it.

### Which coefficient to use

So for a laminate with tests of its own, fit the coefficient to them. For one without,
the last column, the root mean square of the studies' relative difference from the
$\alpha$ in use, is the scatter to put on the coefficient:
`propagate_uncertainty(..., coef_cov='studies')`
({ref}`its band <a-band-for-a-laminate-without-tests>`). `validate_porosity` writes the
coefficient of every study into its report.

## Layup scaling

Only the fiber-direction laminate modes, `tension` and `compression`, are
layup-scaled. `shear`, `ilss` and `transverse_tension` are ply or
interlaminar matrix properties ($\tau_{12}$, $\tau_\text{ilss}$,
$\sigma_{2t}$), so their scale is $s = 1$ for every layup.

For the fiber-direction modes, `porosity_fe._layup._membrane_energy_partition`
loads the pristine laminate with a unit membrane resultant $N_x$. CLT,
membrane only, gives the mid-plane strain $\varepsilon^0 = A^{-1} N$. In
each ply's material axes, the strain energy then splits into fiber,
transverse and shear parts:

$$
(e_1, e_2, e_6) \propto \sum_k \left(\sigma_{11}\varepsilon_{11},\
\sigma_{22}\varepsilon_{22},\ \tau_{12}\gamma_{12}\right)_k,
\qquad e_1 + e_2 + e_6 = 1 .
$$

The fractions weight the calibrated per-mode coefficients:

$$
\alpha_\text{blend} = e_1\,a_\text{fib} + e_2\,a_2 + e_6\,a_6,
\qquad
s = \max\!\left(1,\ \frac{\alpha_\text{blend}}{\alpha_\text{QI}}\right).
$$

- Tension uses $a_2 = \alpha_\text{QI}(\texttt{transverse\_tension})$ and
  $a_6 = \alpha_\text{QI}(\texttt{shear})$.
- Compression uses $a_2 = a_6 = \alpha_\text{QI}(\texttt{shear})$, because
  no transverse-compression mode is calibrated.
- $a_\text{fib}$ is solved so that $\alpha_\text{blend}(\text{QI}) =
  \alpha_\text{QI}$. The rule adds no fitted constant.

The scaled coefficients are $\alpha s$, $\max(n s, 0.1)$ and $\beta s$.
The same $s$, computed from the Judd-Wright QI table, applies to all three
laws.

Properties of the scale:

- It is 1 for UD, cross-ply, QI and every in-plane isotropic layup (for
  example $[0/\pm60]_s$, which has the same $A$ matrix as QI).
- It is never below 1 and never above the matrix anchors,
  $6.6/3.9 = 1.69$ for tension. For compression it is 1 on every layup, because the shear
  coefficient (6.0) is below the compression one (6.9).
- It is continuous in ply angle and independent of stacking order.

| Layup (T800/epoxy) | $s$ tension | $s$ compression |
|---|---|---|
| $[0]_n$, $[0/90]_s$, $[0_2/90]_s$, $[0/\pm15]_s$, QI, $[0/\pm60]_s$ | 1.00 | 1.00 |
| $[\pm30]_{2s}$ | 1.27 | 1.00 |
| $[\pm45]_{2s}$ | 1.48 | 1.00 |
| $[90]_8$ | 1.69 | 1.00 |

The per-mode values are on the solver's `layup_scale` attribute
({class}`~porosity_fe.EmpiricalSolver`).

```{note}
**Scales above 1 are unvalidated.** None of the 32 bundled strength and
modulus datasets is modelled with an angle-ply, off-axis or 90°-rich layup.
Eighteen are entered as UD (including the three ±45 in-plane shear datasets, given in
lamina axes, and the fabrics), nine are cross-ply, four are QI and one is a $[0/\pm45/0/90]_s$
laminate (with the ply shares of `elhajjar_2025`, $[0/45/90/-45/0]_s$, which is counted as QI), and
all of them get $s = 1$. The amplification
therefore rests only on CLT and the calibrated mode alphas.
{meth}`~porosity_fe.EmpiricalSolver.get_failure_load` records any scale
above 1 in `details['layup_scale']` and emits one `UserWarning` per call.

This rule replaced a binned matrix-dominated fraction, $s = \max(f_\text{md}/0.5,
s_\text{floor})$, with floors of 0.15 and 0.80 that had no traceable source
(issues #139 / #140). That rule made UD tension, compression and shear 85 %
less porosity-sensitive than QI. The validation data do not support that:
fitted on their own up to 5 % voids, the UD datasets support on average 0.67 of the coefficient
in use in tension and 0.47 of it in in-plane shear (four datasets each; none is in compression),
where the floor left 0.15. Replacing the rule lowered the
property-weighted validation MAE from 7.05 % to 4.49 % (on the 13 datasets of
the time, with baseline points counted). The study behind the
change is IMPROVEMENT_PLAN item 2.7. `Calibration.F_MD_REF`, `F_MD_FLOOR` and
`F_MD_FLOOR_ILSS` are deprecated, have no effect, and will be removed in 2.0.
```

User overrides `judd_wright_alpha=`, `power_law_n=` and `linear_beta=` are
per-mode dicts. They replace the QI values for the modes given and are
then scaled the same way (the scale itself always comes from the QI table). A user callable `model(Vp, mode) -> KD` bypasses
the table and the scaling entirely; it is checked on a grid for finite
values in $[0, 1]$.

## Specimen average vs. local porosity

The correlations were fitted to specimen-average void contents, so the
failure load uses $\bar V_p$, and the distribution shape has no effect. The
per-node knockdown field from
{meth}`~porosity_fe.EmpiricalSolver.apply_loading` evaluates the law at
each node's local $V_p$. It is meant for visualizing where the porosity
sits, not as a second failure prediction.

## Allowable porosity

The laws can be read the other way: which void content still leaves a
required share $r$ of the pristine strength? With $f$ the product of the
hygrothermal and fatigue factors (1 without them), the largest
$\bar V_p$ with $KD \, f \ge r$ is

$$
\bar V_p^{\max} = \frac{\ln(f/r)}{\alpha}, \qquad
\bar V_p^{\max} = 1 - (r/f)^{1/n}, \qquad
\bar V_p^{\max} = \frac{1 - r/f}{\beta}
$$

for the Judd-Wright, power and linear laws.
{meth}`~porosity_fe.EmpiricalSolver.allowable_porosity` returns it as a
{class}`~porosity_fe.PorosityAllowable`:

```python
from porosity_fe import MATERIALS, build_empirical_pipeline

_, _, solver = build_empirical_pipeline(MATERIALS['T700_epoxy'], 0.02)
allowable = solver.allowable_porosity(0.9, 'ilss')      # keep 90 % of the ILSS
allowable.Vp            # 0.0105: 1.05 % voids
solver.allowable_porosity(required_stress=1000.0)       # MPa, compression
```

The requirement is a knockdown in $(0, 1]$ or a stress in MPa. The solver
finds the crossing by bisection on the law, so a new law or a user callable
needs no inverse of its own; the result is rounded towards the safe side
and meets the requirement. Three cases are marked on the result:

- `achievable` is false, and `Vp` is `nan`, when the void-free laminate is
  already below the requirement ($r > f$, or a required stress above the
  pristine strength).
- `extrapolated` is true when the allowable lies beyond the
  $V_p \le 0.05$ of the calibration data, and a warning says so.
- `details` carries the layup scale when it is above 1, with its warning.

{meth}`~porosity_fe.EmpiricalSolver.get_all_allowable_porosities` gives the
table for the five strength modes and the three laws; a dict of mode to
requirement sets a different requirement per mode. The smallest entry
governs (`porosity_fe.reporting.governing_allowable`). The toughness modes
are inverted the same way, with the law of `toughness_knockdown`.

The allowable depends on the material, the layup and the coefficients. It
does not depend on the distribution, like every specimen-average result of
this solver. It is the void content at which the *predicted* strength
meets the requirement: the porosity allowable of the released drawing or
process specification remains the acceptance limit.

## Toughness modes

`mode_I_toughness` and `mode_II_toughness` screen the interlaminar
toughness without FE (delamination plan item 4.3), for example for a
nonconformance report:

$$
KD = \frac{G_c(\bar V_p)}{G_{c0}} = f_\text{I}(\bar V_p) \ \text{or}\
f_\text{II}(\bar V_p),
$$

with $f$ the porosity-toughness law of {doc}`delamination` ("Porosity and
toughness"), the same {class}`~porosity_fe.ToughnessKnockdown` the FE
fracture path applies at each crack-front node. The solver takes it as
`EmpiricalSolver(..., toughness_knockdown=...)`; the default
`'exponential'` law, $e^{-b V_p}$ with $b_\text{I} = 6.2$ and
$b_\text{II} = 14$, has uncalibrated placeholder coefficients.
`KD` equals {func}`~porosity_fe.toughness_knockdown_factor` at the same
$\bar V_p$, bit for bit.

```python
import dataclasses
from porosity_fe import MATERIALS, ToughnessKnockdown, build_empirical_pipeline

# IM7/8552 toughness on the T800 preset, for illustration (N/mm).
mat = dataclasses.replace(MATERIALS["T800_epoxy"], G_Ic=0.212, G_IIc=0.774)
_pf, _mesh, emp = build_empirical_pipeline(mat, 0.02)
res = emp.get_failure_load("mode_II_toughness")
res.knockdown          # exp(-14 * 0.02) = 0.756
res.failure_stress     # G_c = 0.774 * 0.756 = 0.585 N/mm, not a stress
res.details["toughness_uncalibrated"]  # True: the placeholder b_II

_pf, _mesh, own = build_empirical_pipeline(
    mat, 0.02, solver_kwargs={"toughness_knockdown": ToughnessKnockdown(b_I=4.0, b_II=10.0)})
```

The result is a {class}`~porosity_fe.FailureResult` like the strength
modes', with these differences:

- `failure_stress` holds the toughness $G_{c0}\,KD$ in N/mm, with $G_{c0}$
  the material's `G_Ic` or `G_IIc`. Both fields are optional. When the
  one needed is `None`, the knockdown is still returned (the law does not
  use the material), `failure_stress` is `nan` and
  `details['pristine_toughness']` is `None`. No preset except
  `IM7_8552_epoxy` sets them.
- `model` names the law used: `'toughness_exponential'`,
  `'toughness_linear'`, `'toughness_none'` or
  `'toughness_<callable name>'`. The `model` argument selects a strength
  law, so a built-in name is accepted and does not change the result; a
  callable is refused, because the toughness law is given once, as
  `toughness_knockdown`.
- `details['toughness_uncalibrated']` is `True` when the law uses a
  placeholder coefficient for the mode and $\bar V_p > 0$, the rule of
  `CrackFront.toughness_uncalibrated` on the FE path; the first such use
  logs one INFO line per process. `details['toughness_knockdown']`
  describes the law.
- The layup scale is 1: the toughness is an interface property, and the
  modes are not keys of `layup_scale`. The discrete-void stress
  concentration is a stress effect and does not apply.
- `environment=` and `cycles=` raise: no hygrothermal or fatigue law of
  the toughness is calibrated.
- Above $\bar V_p = 0.05$ the `'exponential'` and `'linear'` laws warn as
  the strength laws do (the toughness data span $V_p \le 0.05$); a
  callable law and `'none'` do not.

{meth}`~porosity_fe.EmpiricalSolver.apply_loading` gives the per-node
field of the law at the local $V_p$, and
{meth}`~porosity_fe.EmpiricalSolver.local_sensitivities` the closed-form
partials with respect to $V_p$ and $b$ (those of Judd-Wright for the
exponential law, of the linear law for the linear one, 0 for `'none'`; a
callable law has no closed form and goes through
{meth}`~porosity_fe.EmpiricalSolver.sensitivity_fd`).
{func}`~porosity_fe.propagate_uncertainty` takes the modes too
({doc}`uncertainty`).

The modes are in no default sweep:
{meth}`~porosity_fe.EmpiricalSolver.get_all_failure_loads`,
{func}`~porosity_fe.compare_configurations`, `porosity-analyze` (its
`--uq` included), the app and the NCR disposition, whose governing
knockdown is the lowest strength knockdown, use the five strength modes
only. The FE solver refuses them, like `transverse_tension`: the FE
fracture path computes the toughness at the crack front itself. The
validation runner predicts the toughness datasets with
{func}`~porosity_fe.toughness_knockdown_factor`, which gives the same
values (`tests/test_empirical_toughness.py`).

## Calibrating a new material

1. Make a ladder of coupons spanning $V_p \approx 0$–$5\,\%$, for
   example by varying debulk pressure or cure vacuum.
2. Measure void content (ASTM D2734 or D3171) and cross-check it by
   micro-CT or polished sections.
3. Run the strength test for the mode: D2344 (ILSS), D3039 (tension),
   D6641 (compression), and so on.
4. Normalize by the void-free baseline, $KD = \sigma(V_p)/\sigma(0)$.
5. Regress $\ln KD$ against $V_p$ (slope $-\alpha$) for Judd-Wright, or
   $\ln KD$ against $\ln(1 - V_p)$ (slope $n$) for the power law.

{func}`~porosity_fe.fit_knockdown` does steps 4 and 5 and adds what a
hand regression leaves out, the confidence interval:

```python
import numpy as np
from porosity_fe import EmpiricalSolver, fit_knockdown

Vp = np.array([0.004, 0.011, 0.019, 0.032, 0.047])     # fractions
ilss = np.array([78.1, 72.4, 67.9, 59.6, 51.2])        # MPa
fit = fit_knockdown(Vp, ilss, 'judd_wright', mode='ilss')
fit.coefficient, fit.interval       # alpha and its 95 % interval
fit.pristine_strength               # the fitted void-free strength, MPa
solver = EmpiricalSolver(mesh, material, judd_wright_alpha=fit.as_override())
```

The three laws are lines in a transformed variable, so each fit is an
ordinary least-squares line: $\ln\sigma$ on $V_p$ (Judd-Wright),
$\ln\sigma$ on $\ln(1 - V_p)$ (power law), $\sigma$ on $V_p$ (linear,
$\beta = -\text{slope}/\text{intercept}$). By default the void-free
strength is fitted with the coefficient, since the least porous coupons of
a ladder still hold some voids and normalizing by them biases a law forced
through 1; pass `pristine_strength` when it is known. The interval is the
Student-$t$ interval of the line. It measures the scatter of these coupons
about the law, not whether the law has the right form, and the fit holds
up to the largest void content of the data (`fit.max_Vp`).
`fit.cov` is the `coef_cov` of {func}`~porosity_fe.propagate_uncertainty`
({doc}`uncertainty`) and the `--uq-coef-cov` of `porosity-analyze --uq`, which
otherwise takes the scatter between the studies ([above](#which-coefficient-to-use)).

For `shear`, `ilss` and `transverse_tension`, and for `tension` /
`compression` coupons that are UD, cross-ply or quasi-isotropic, the fitted
coefficient is the override as is. For a coupon whose layup scale $s$ is
above 1, divide the fitted coefficient by $s$ before passing it as an
override (`fit.as_override(layup_scale=s)`).

The exponential porosity-toughness law has the Judd-Wright form, so the
$b$ of {class}`~porosity_fe.ToughnessKnockdown` is the $\alpha$ fitted to
toughness values.
