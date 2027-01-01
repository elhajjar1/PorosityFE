# Failure criteria

After the FE solve, the stress at every Gauss point is rotated into ply
axes and checked against porosity-degraded ply strengths. Implementation:
`porosity_fe.fe.failure`. Elements whose mean nodal porosity exceeds 0.95,
and void elements, are skipped.

## Degraded strengths

Each ply strength is lowered by the porosity of its element. Two rules do it,
chosen by `FESolver(..., strength_degradation=...)`, also a keyword of
`solve()`:

- `'empirical'` (the default since 1.3.0): the calibrated Judd-Wright law of
  each strength's mode at the element's own void content
  ([Calibrated strengths](#calibrated-strengths-the-default)).
- `'stiffness'` (the default before): the square root of a stiffness
  retention, an uncalibrated heuristic
  ([Stiffness heuristic](#stiffness-heuristic)).

The change moves every FE strength result of a porous model, and only those.
The interior first-ply-failure load of an 8-ply quasi-isotropic T800/epoxy
coupon at 3 % voids, as a fraction of the pristine one's (Tsai-Wu):

| Load, void distribution | `'stiffness'` | `'empirical'` |
|---|---|---|
| Compression, uniform | 0.998 | 0.812 |
| Tension, uniform | 0.982 | 0.828 |
| Shear, uniform | 0.988 | 0.819 |
| Compression, clustered at the midplane | 0.978 | 0.956 |
| Tension, clustered at the midplane | 1.002 | 0.699 |

A results file or a saved scenario that does not record its rule was written
when `'stiffness'` was the only one, and is read as that.

The through-thickness tensile strength $Z_t$ (`MaterialProperties.sigma_3t`)
and the interlaminar shear strength $S_{13}$ (`tau_13`) are optional and
`None` by default; no preset sets them. When they are `None`, every
criterion keeps the stand-in it always used: $Y_t$ for $Z_t$, and for
$S_{13}$ either $S_{12}$ or $S_{23}$ depending on the criterion (see
[Strengths and their fallbacks](#strengths-and-their-fallbacks)). When they
are set, every criterion uses them for $\sigma_3$ in tension and for
$\tau_{13}$. There is no through-thickness compressive strength input: $Y_c$ stays the
allowable of $\sigma_3$ in compression.

### Calibrated strengths (the default)

Each strength follows the calibrated Judd-Wright law of its mode
({doc}`empirical`), read at the element's own void content:

$$
X = X_0 \, e^{-\alpha V_p},
$$

with $X_0$ the pristine strength, $V_p$ the element's mean porosity and
$\alpha$ the coefficient the empirical solver uses for the mode
(`Calibration.JUDD_WRIGHT_ALPHA_QI`). Only $Z_t$ has one of its own
(`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`), since that solver has no
such mode. Nothing new is fitted.

| Strength | Coefficient of | $\alpha$ | Kept at $V_p = 0.03$ | Stiffness heuristic keeps |
|---|---|---|---|---|
| $X_t$ | tension | 3.9 | 0.890 | 1.000 |
| $X_c$ | compression | 6.9 | 0.813 | 1.000 |
| $Y_t$ | transverse tension | 6.6 | 0.820 | 0.959 |
| $Z_t$ | interlaminar tension | 10.0 | 0.741 | 0.959 |
| $S_{12}$, $Y_c$ | in-plane shear | 6.0 | 0.835 | 0.959 |
| $S_{23}$, $S_{13}$ | interlaminar shear | 10.0 | 0.741 | 0.959 |

(The last column is T800/epoxy with spherical voids.) The coefficients of transverse tension
and in-plane shear are the highest that a study supports ({doc}`empirical`). $Z_t$ has a
higher one than $Y_t$, because
curved-beam tests support 11.6 and 12 to 14 ({doc}`micromechanics`). The void shape and
`porosity_degradation` do not enter the strengths under this rule; they
still set the stiffness. Three choices go beyond the calibration:

- **No layup scale.** The empirical solver scales the tension and
  compression coefficients with the layup ({doc}`empirical`). Here the FE
  model resolves the layup, so each ply takes the plain coefficient.
- **Transverse compression.** No dataset measures $Y_c$. It takes the
  in-plane shear coefficient, transverse compression being a matrix shear
  failure. Giving it the compression or the transverse-tension coefficient
  instead moves the overall errors below by less than 0.01 percentage points.
- **Interlaminar strengths.** $Z_t$ and $S_{13}$ take the coefficient of
  their own mode whether the material sets `sigma_3t` / `tau_13` or a
  stand-in fills them
  ([Strengths and their fallbacks](#strengths-and-their-fallbacks)). So
  the $\tau_{13}$ of a short beam follows the law fitted to short-beam
  tests under every criterion, although Tsai-Wu and maximum stress read
  its pristine value from $\tau_{12}$.

Only the failure indices, the first-ply-failure load factors and the
interface onset depend on the rule. The stiffness, the stresses, the
knockdown and the fracture results do not, so changing it on a solver
reuses the factorization.

Against the validation datasets, mean absolute error of the FE strength, averaged by dataset: at the
ultimate load, which is what a coupon test measures (`validate_porosity --fe`; [below](#progressive-failure-ultimate-load)),
and at the first ply failure (`--fe-first-ply`):

| Property | Datasets | Calibrated rule, ultimate load | first ply | Stiffness heuristic, ultimate load | first ply | Empirical solver |
|---|---|---|---|---|---|---|
| Compression | 4 | 14.1 % | 14.1 % | 21.8 % | 21.8 % | 14.1 % |
| Tension | 7 | 8.9 % | 12.5 % | 8.9 % | 7.7 % | 8.9 % |
| In-plane shear | 4 | 7.8 % | 7.8 % | 13.1 % | 13.1 % | 7.8 % |
| Interlaminar shear (first ply in both) | 19 | 15.2 % | 15.2 % | 30.6 % | 30.6 % | 16.0 % |
| Transverse tension | 5 | 9.1 % | 9.1 % | 9.9 % | 9.9 % | 9.1 % |
| All strengths | 39 | 12.4 % | 13.0 % | 21.4 % | 21.2 % | 12.8 % |

Read these numbers with three limits in mind:

- **Not an independent check.** The FE path takes the coefficients of the
  empirical knockdowns, so the table shows that it reproduces those knockdowns.
  Whether the coefficients are right is another matter: those of tension and
  compression are above what the coupons they were meant for support
  ([Calibrated coefficients](empirical.md#calibrated-coefficients)).
- **First-ply failure is not ultimate strength.** In a multidirectional
  laminate under tension the first failure is a transverse ply cracking,
  which takes the transverse-tension coefficient (6.6), while the
  laminate's ultimate strength follows the tension one (3.9). That is why
  tension is further off than the empirical solver, and than the heuristic, whose strengths hardly fall. Following the
  failures to the ultimate load brings it to the empirical solver's error
  ([Progressive failure](#progressive-failure-ultimate-load)), which is also that of
  assuming that voids do nothing (8.9 %).
- **Local void content.** The coefficients were fitted against the
  specimen-average void content, and here each element reads them at its
  own. For a uniform field the two agree: an 8-ply quasi-isotropic
  T800/epoxy coupon in compression at 3 % keeps 0.812 of its pristine
  first-ply-failure load, where the empirical solver gives 0.813. For the
  same average the result now depends on where the voids are: 0.956 with
  them clustered at the midplane, away from the 0° plies that govern. With the
  voids at the ply interfaces the coupon keeps 0.873 on the default mesh, whose
  one element layer per ply evens them out, and 0.803 with four layers per ply
  ([Porosity field](porosity.md#through-thickness-profiles)). With a random in-plane
  field (point-to-point CoV 0.5, correlation length 5 mm) the weakest
  element governs and 30 draws average 19 % below the uniform field's
  value, with local void contents up to 13 %. The datasets report only the
  average, and their coupons' voids were not uniform either, so some of
  that scatter is already in the coefficients. This dependence is a
  prediction of the model that the validation does not test, and with a
  strongly non-uniform field it is an extrapolation.

**The void content of the whole ply instead.** With
`FESolver(..., strength_porosity='ply')` each strength reads the mean void content
through the thickness of its ply, at the element's place in the plane
({data}`~porosity_fe.StrengthPorosity`). The coupons behind the coefficients had
their voids between and inside the plies too, and only an average was measured, so
the peak inside one ply is not what the laws were fitted to. How much of that peak an
element sees also depends on the mesh. With 3 % voids gathered at the ply interfaces of
a 16-ply T800/epoxy laminate:

| Element layers per ply | Highest void content, element | Interlaminar shear strength kept there | Highest void content, ply | Strength kept |
|---|---|---|---|---|
| 1 | 3.20 % | 0.726 | 3.20 % | 0.726 |
| 4 | 3.49 % | 0.706 | 3.20 % | 0.726 |
| 8 | 3.69 % | 0.692 | 3.20 % | 0.726 |
| 16 | 3.75 % | 0.687 | 3.20 % | 0.726 |

The void content of the ply is the same on every mesh. That of the elements climbs
towards the profile's peak at the interface, 3.78 %. With one element layer per ply,
the default mesh, or with a void content that does not vary through a ply, the two rules
are the same number to the last bit. So the option keeps the strengths of the default
mesh when the mesh is refined through the ply.

On the laminate it matters less than on the strength itself. The first-ply-failure load of
a quasi-isotropic, a unidirectional and a blocked cross-ply $[0_4/90_4]_s$ laminate,
in tension and compression with gripped edges, is 0.5 to 1.5 % higher with the ply rule on
four layers and 1.0 to 2.8 % higher on sixteen. No dataset can tell the two rules
apart, since every one is modelled with a uniform field. The stiffness and the
interface onset criteria always read the local value.

The coefficients are fitted up to 5 % voids. A solve logs a warning when an
element is beyond that, which a clustered field reaches at a lower
average; a study of many solves (`fe_porosity_uncertainty`,
`refinement_study`) logs it once, with the number of solves concerned and
the largest local void content. The rule is recorded as {attr}`FieldResults.strength_degradation
<porosity_fe.FieldResults.strength_degradation>`, in `summary().details`
and in the `solver` block of the JSON export, and the interface onset
follows the recorded value by default. `material_cards`,
`refinement_study` and `fe_porosity_uncertainty` take the same keyword.
The app offers both as the sidebar's "FE strength rule" and the CLI as
`porosity-analyze --strength-degradation`.

### Stiffness heuristic

`strength_degradation='stiffness'` was the only rule before 1.3.0 and is kept
for comparison with earlier results. The six ply strengths are scaled by the square root of a stiffness
retention ratio computed from the element's mean porosity. With
$\mathbf C_m$ the pristine matrix stiffness and $\mathbf C^*$ its
Mori-Tanaka degraded counterpart ({doc}`micromechanics`):

$$
r_m = \sqrt{C^*_{11} / C_{m,11}},
\qquad
r_f = \sqrt{\frac{V_f E_f + V_m E_m r_m^2}{V_f E_f + V_m E_m}} .
$$

| Strength | Pristine value | Scaled by |
|---|---|---|
| $X_t$, $X_c$ | $\sigma_{1t}$, $\sigma_{1c}$ | $r_f$ |
| $Y_t$, $Y_c$ | $\sigma_{2t}$, $\sigma_{2c}$ | $r_m$ |
| $S_{12}$ | $\tau_{12}$ | $r_m$ |
| $S_{23}$ | $\tau_\text{ilss}$ | $r_m$ |
| $Z_t$ (optional) | `sigma_3t` | $r_m$ |
| $S_{13}$ (optional) | `tau_13` | $r_m$ |

Each strength is floored at $10^{-3}$ MPa.

```{note}
The square-root rule is not derived from a published model or fitted to
degraded-strength data; it is loosely motivated by Puck-style
strength–stiffness coupling. Checked against the validation datasets
(`validate_porosity --fe --fe-strength stiffness`), it loses too little
strength: the FE strengths are off by 21.4 % on average over the
39 entries, and by 21.2 % at the first ply failure. For the first unidirectional laminate of Olivier et al.
1995 at 10 % voids, $r_f$ is 0.9990 where the coupons have lost 6 % of
their tensile strength, and $r_m$ is 0.87, which leaves the short beam
0.91 of its failure load where the coupons have lost a quarter. Only in
tension is it as close as the calibrated rule at the ultimate load, and closer
at the first ply failure, but so is assuming that voids do nothing. Use it to
see where and in which mode a laminate fails first, not for how much
strength the porosity costs.
```

### Directional strengths (opt-in)

With `FESolver(..., porosity_degradation='directional')` the stiffness keeps
the transversely isotropic Mori-Tanaka tensor ({doc}`micromechanics`). Under
the default strength rule that is all it changes: the calibrated laws do not
know the void shape. The rest of this section needs
`strength_degradation='stiffness'` as well. The three interlaminar strengths
then take their own direction's stiffness retention. With $\rho_{kk} = C^*_{kk} / C_{m,kk}$ the diagonal retention of
the porous-matrix tensor in the ply axes (Voigt order):

$$
r_{Z_t} = r_m \sqrt{\rho_{33} / \rho_{22}}, \qquad
r_{S_{13}} = r_m \sqrt{\rho_{55} / \rho_{66}}, \qquad
r_{S_{23}} = r_m \sqrt{\rho_{44} / \rho_{66}} .
$$

$Z_t$ (`sigma_3t`, or its stand-in $\sigma_{2t}$) is scaled by $r_{Z_t}$,
$S_{13}$ (`tau_13`, or the stand-in of the criterion, see
[Strengths and their fallbacks](#strengths-and-their-fallbacks)) by
$r_{S_{13}}$ and $S_{23}$ ($\tau_\text{ilss}$) by $r_{S_{23}}$; the fibre and
in-plane strengths keep $r_f$ and $r_m$. The scaling is relative to the
in-plane $r_m$ on purpose: for spherical voids $\rho_{33} = \rho_{22}$ and
$\rho_{44} = \rho_{55} = \rho_{66}$, so every ratio is $r_m$ and the results do
not change, whereas a literal $\sqrt{\rho_{55}}$ would (0.972 against
$r_m = 0.959$ at $V_p = 0.03$). For a penny in the ply plane
$\rho_{22} = \rho_{11}$, so $r_{Z_t} = \sqrt{\rho_{33}}$, the $C_{33}$ rule.
The interface onset criteria use the same ratios, and an interlaminar
compressive strength `Zc` takes $r_{Z_t}$.

| T800/epoxy, $V_p = 0.03$ | $Y_t$, $Y_c$, $S_{12}$ | $Z_t$ | $S_{13}$ | $S_{23}$ |
|---|---|---|---|---|
| penny, any other mapping | 0.935 | 0.935 | 0.935 | 0.935 |
| penny, directional | 0.935 | 0.800 | 0.873 | 0.873 |
| cylinder $(3, 1, 1)$, directional | 0.967 | 0.967 | 0.967 | 0.960 |
| sphere, either | 0.959 | 0.959 | 0.959 | 0.959 |

Every criterion then evaluates its through-thickness terms with these
strengths (for Tsai-Wu and maximum stress as if `sigma_3t` and `tau_13`
were set, with the stand-in values), and Hashin's matrix-compression mode,
which divides $\sigma_2$ by $2 S_{23}$, follows $r_{S_{23}}$ too. On the
production short-beam specimen with uniform penny porosity at 3 % the Hashin
first-ply-failure factor drops 13 % against `'isotropic'` (274 to 239) and the
Brewer-Lagace onset factor from 338 to 309. Like the stiffness mapping it is uncalibrated. The
results record it, as {attr}`FieldResults.porosity_degradation
<porosity_fe.FieldResults.porosity_degradation>`, in `summary().details` and
in the `solver` block of the JSON export, and the onset follows the
recorded value by default (`delamination_onset(results, mesh, material)`;
pass `porosity_degradation=` to evaluate it with another mapping). The app offers the option as the sidebar's "FE porosity
degradation" and the CLI as `--porosity-degradation directional`; for the strengths of this
section choose the stiffness heuristic too (`--strength-degradation stiffness`).

## Tsai-Wu (default)

With $\sigma_i$ the ply-axis stresses in Voigt order:

$$
FI ={}& F_1 \sigma_1 + F_2 (\sigma_2 + \sigma_3)
 + F_{11} \sigma_1^2 + F_{22} (\sigma_2^2 + \sigma_3^2)
 + F_{44} \sigma_4^2 + F_{55} \sigma_5^2 + F_{66} \sigma_6^2 \\
&+ 2 F_{12} \sigma_1 \sigma_2 + 2 F_{13} \sigma_1 \sigma_3 + 2 F_{23} \sigma_2 \sigma_3 ,
$$

$$
F_1 = \tfrac{1}{X_t} - \tfrac{1}{X_c}, \quad
F_2 = \tfrac{1}{Y_t} - \tfrac{1}{Y_c}, \quad
F_{11} = \tfrac{1}{X_t X_c}, \quad
F_{22} = \tfrac{1}{Y_t Y_c}, \quad
F_{44} = \tfrac{1}{S_{23}^2}, \quad
F_{55} = F_{66} = \tfrac{1}{S_{12}^2} .
$$

The direction-3 terms copy direction 2 (transverse isotropy). The
interaction terms are

$$
F_{12} = F_{13} = F^*_{12} \sqrt{F_{11} F_{22}},
\qquad
F_{23} = -\tfrac12 F_{22},
$$

When `sigma_3t` is set, $Z_t$ replaces $Y_t$ in the direction-3 terms:
$F_3 = 1/Z_t - 1/Y_c$, $F_{33} = 1/(Z_t Y_c)$, and through them
$F_{13} = F^*_{12}\sqrt{F_{11}F_{33}}$ and
$F_{23} = -\tfrac12\sqrt{F_{22}F_{33}}$. When `tau_13` is set,
$F_{55} = 1/S_{13}^2$.

where $F^*_{12}$ is `MaterialProperties.tsai_wu_F12`. By default it is
$-0.5$, Tsai's recommendation (Tsai & Wu 1971). It must lie in
$[-0.5, 0]$. The normal-stress block of the normalized coefficients,
$\begin{bmatrix} 1 & F^*_{12} & F^*_{12} \\ F^*_{12} & 1 & -\tfrac12 \\
F^*_{12} & -\tfrac12 & 1 \end{bmatrix}$, has determinant
$0.75 - 3 F^{*2}_{12}$: below $-0.5$ it is indefinite and the envelope
opens under triaxial normal stress, so the plane-stress bound $[-1, 0]$
does not carry over to 3-D. The default sits on the bound, where the block
is semi-definite and the linear terms close the envelope. The default is an empirical choice; when
comparing with another code, check its $F_{12}$ convention, and calibrate
$F^*_{12}$ from biaxial tests when they exist. Tsai-Wu does not separate
failure modes, so the per-mode indices are reported as `NaN` (`null` in
the JSON export).

## Hashin

The four in-plane modes of Hashin (1980), on $(\sigma_1, \sigma_2, \tau_{12})$:

| Mode | Active when | Index |
|---|---|---|
| Fibre tension | $\sigma_1 \ge 0$ | $(\sigma_1/X_t)^2 + (\tau_{12}/S_{12})^2$ |
| Fibre compression | $\sigma_1 < 0$ | $(\sigma_1/X_c)^2$ |
| Matrix tension | $\sigma_2 \ge 0$ | $(\sigma_2/Y_t)^2 + (\tau_{12}/S_{12})^2$ |
| Matrix compression | $\sigma_2 < 0$ | $\left(\frac{\sigma_2}{2S_{23}}\right)^2 + \left[\left(\frac{Y_c}{2S_{23}}\right)^2 - 1\right]\frac{\sigma_2}{Y_c} + \left(\frac{\tau_{12}}{S_{12}}\right)^2$ |

The matrix-compression form matches the 1980 paper; commercial codes ship
variants, so check before comparing. Because these modes ignore
$\sigma_3$, $\tau_{13}$ and $\tau_{23}$, a fifth mode adds the Brewer &
Lagace (1988) delamination-initiation criterion:

$$
FI_\text{delam} = \left(\frac{\langle \sigma_3 \rangle}{Z_t}\right)^2
 + \left(\frac{\tau_{13}}{S_{13}}\right)^2 + \left(\frac{\tau_{23}}{S_{23}}\right)^2,
\qquad \langle \sigma_3 \rangle = \max(\sigma_3, 0),
$$

with $Z_t = Y_t$ and $S_{13} = S_{23}$ unless `sigma_3t` and `tau_13` are
set, so by default
$FI_\text{delam} = (\langle\sigma_3\rangle/Y_t)^2 + (\tau_{13}^2 + \tau_{23}^2)/S_{23}^2$.

The reported index is the maximum over the five modes.

```{note}
The delamination mode is a stress-based *initiation* screen and nothing
more. It is evaluated at the ply Gauss points, which sit about
$0.21\,t_\text{ply}$ inside each ply with one element per ply, not on the
interfaces, and without the averaging distance of the original criterion.
It knows nothing of an explicit delamination ({doc}`delamination`), whose
growth is judged by energy release rates instead. Unless `sigma_3t` and
`tau_13` are set, $Y_t$ (from $\sigma_{2t}$) stands in for $Z_t$, and both
interlaminar shears are checked against the apparent short-beam strength
$\tau_\text{ilss}$. The stand-ins give the pristine values only: by default $Z_t$
is lowered by the calibrated law of interlaminar tension and both shears by that of
interlaminar shear
([Calibrated strengths](#calibrated-strengths-the-default)). The interface criteria of
[Interlaminar stresses and delamination onset](#interlaminar-stresses-and-delamination-onset)
evaluate the same quadratic form on the interface tractions, averaged.
```

## Reported modes

`FieldResults.failure_mode_indices` is the breakdown of the modes **at the
Gauss point of the overall maximum**. `FieldResults.failure_mode_maxima`
is each mode's own maximum over the model, so a mode that does not govern,
such as delamination onset in a compression solve, is still visible. The
VTK and VTU exports write each mode's per-element maximum as
`failure_index_<mode>` next to `failure_index`, and the JSON export writes
`failure.mode_maxima`. Both are `None` (`null`) for Tsai-Wu. The web app's
Results tab shows the governing mode and, for every criterion but Tsai-Wu,
the per-mode maxima.

## Maximum stress

Each component is compared with its allowable: $\sigma_1$ against $X_t$ or
$X_c$; the worse of $\sigma_2$ and $\sigma_3$ against $Y_t$ or $Y_c$ ($Z_t$
for $\sigma_3$ in tension when `sigma_3t` is set);
$\lvert\tau_{12}\rvert$ against $S_{12}$, $\lvert\tau_{13}\rvert$ against
$S_{12}$ (or $S_{13}$ when `tau_13` is set); and
$\lvert\tau_{23}\rvert$ against $S_{23}$. The index is the largest ratio.
The interlaminar components fall into the matrix and shear modes, so the
`delamination` entry is always 0.

## LaRC04 (fibre kinking)

`failure_criterion='larc04'` uses the criteria of Pinho, Dávila, Camanho,
Iannucci and Robinson (NASA/TM-2005-213530, 2005), which build on Dávila
and Camanho (NASA/TM-2003-212663, 2003), with a linear shear law.
Implementation: `porosity_fe.fe.larc`.

**Fibre compression is kinking.** The other criteria compare $\sigma_1$
with a compressive strength $X_c$ that porosity has to be told to lower.
Here the fibres have a small initial misalignment $\varphi_0$. Under
compression they rotate further, which puts shear on the matrix between
them, and the ply kinks when that shear reaches the matrix's strength. In
the frame $m$ of the rotated fibres:

$$
\varphi = \frac{\varphi_0 G_{12} + |\tau_{12}|}{G_{12} + \sigma_1 - \sigma_2},
\qquad
\left( \frac{\tau_{12}^m}{S_{12} - \eta_L \min(\sigma_2^m, 0)} \right)^2 = 1 .
$$

The friction coefficient $\eta_L$ follows from $S_{12}$, $Y_c$ and the
53° fracture plane of transverse compression. $\varphi_0$ is the
misalignment at which the *pristine* ply kinks at its own $X_c$ (2° to 6°
for the presets).

**What porosity does.** $\varphi_0$ and $\eta_L$ stay those of the pristine
ply. $S_{12}$ and $G_{12}$ are the porous element's: a weaker matrix kinks at
less shear, and a softer one lets the fibres rotate more. The compressive
strength of the porous ply is then a result, not an input. The degraded
$X_c$ is not used, so no coefficient fitted to compression data enters. With
$S_{12}$ on the calibrated in-plane shear law (the default rule,
$\alpha = 6.0$), at 3 % voids:

| Ply | $\varphi_0$ | $G_{12}$ kept | Compressive strength kept | Equivalent $\alpha$ |
|---|---|---|---|---|
| T800/epoxy | 2.8° | 0.960 | 0.867 | 4.7 |
| IM7/8552 | 2.1° | 0.960 | 0.872 | 4.6 |
| AS4/3501-6 | 2.3° | 0.960 | 0.857 | 5.1 |
| Glass/epoxy | 6.3° | 0.960 | 0.847 | 5.6 |

Most of the loss comes from $S_{12}$ (0.835 kept); the softer $G_{12}$
alone would cost about 1 %. The compression coefficient in use
is 6.9, which keeps 0.813. Over the four compression datasets (`validate_porosity --fe --fe-first-ply
--fe-criterion larc04`), where kinking governs the
first failure in all four, the mean absolute error is:

| FE criterion and strength rule | Compression coefficient | Error |
|---|---|---|
| LaRC04, calibrated shear law | none | 12.8 % |
| Tsai-Wu, calibrated laws | 6.9 | 14.1 % |
| Empirical solver | 6.9 | 14.1 % |
| LaRC04, stiffness heuristic | none | 15.1 % |
| Tsai-Wu, stiffness heuristic | none | 21.8 % |

So the shear law in use implies a smaller loss in compression than the compression law
in use, one below the mean of the compression studies (5.9), and it comes closer to
three of the four. It takes too little off the fourth (`nettles_2013`, 19.3 against 8.5 %
for Tsai-Wu). On each of the four it is closer than assuming that voids do nothing.
That is a prediction across failure modes, unlike the other comparisons on
this page. It still rests on four datasets and on a shear coefficient that one
study sets. The other large error is
`cinquin_2007_qi` (16.1 %), whose three high-void points lose less strength
than every calibrated model predicts. At the ultimate load the first figure is 12.9 %.

**What it takes for granted.** A real ply's shear curve bends over,
$\gamma = \tau/G_{12} + \beta\tau^3$, and the report allows for it: the ply then kinks when the
matrix reaches its strength, or earlier, when the fibres find no equilibrium (its eq. 97).
That is not built in, because the answer turns on something nobody has measured: how voids change
the curved part. IM7/8552 with its own $\beta = 2.98 \times 10^{-8}$ MPa$^{-3}$, and voids that lower $S_{12}$
and $G_{12}$ as above:

| What voids do to the curved part | Compressive strength kept at 3 % voids | Equivalent $\alpha$ |
|---|---|---|
| It shrinks with the shear strength: the same extra strain at failure | 0.873 | 4.5 |
| The stress in it rises as the stiffness falls | 0.960 | 1.3 |
| Nothing | 0.987 | 0.4 |

The linear law gives the first row, 0.872, and does so for any $\beta$: an extra strain that is the same with and
without voids drops out, because $\varphi_0$ makes up for it. So the prediction above rests on that
assumption, not on straight shear curves. The studies average 5.9, which speaks for the first row, but they scatter
from 2.5 to 9.1. Shear curves of porous $[\pm45]$ coupons up to failure would settle it.

**The other modes**, reported under the same names as Hashin's:

- `matrix_c`: transverse compression on the plane parallel to the fibres
  where a Mohr-Coulomb index is largest,
  $(\tau_T / (S_T - \eta_T \sigma_n))^2 + (\tau_L / (S_{12} - \eta_L
  \sigma_n))^2$. Compression on the plane raises its shear strength, an
  effect Hashin's criterion captures only in part. Beyond $\sigma_1 < -Y_c$ the same check
  runs in the frame of the misaligned fibres too.
- `matrix_t`: $(1 - g)\,\sigma_2/Y_t + g\,(\sigma_2/Y_t)^2 + (\Lambda
  G_{12} \tau_{23}^2 + \tau_{12}^2)/S_{12}^2$ with the toughness ratio $g$
  of the ply.
- `fiber_t`: $\sigma_1 / X_t$.
- `delamination`: Hashin's interlaminar mode above. The report's
  matrix-tension criterion has no $\sigma_3$ or $\tau_{13}$.

**Verification.** The constants of the 2003 report's worked example
($\eta_L = 0.304$, $\varphi_C = 5.3°$, $k = 1.07$) and the
biaxial-compression envelope of the 2005 report's Fig. 12(a), read off the
figure, to 1.5 %. Every preset fails at its own uniaxial strengths.

**Choices and limits.**

- The report puts the kink plane at a principal direction of the transverse
  stresses, which is undefined when there are none. Every direction is tried
  instead and the worst one governs, so transverse compression does not
  strengthen a ply that can kink the other way.
- The report drops $\tau_{23}$ once the rotation turns the transverse stress
  in the fibre frame from tension to compression, so its index would fall
  while the load grows. The shear stays in here.
- Shear is linear. Real plies soften in shear, which the report shows
  matters most under combined compression and shear.
- The strengths are the ply's as given unless you ask for the report's
  in-situ strengths (next section).
- A ply whose $X_c$ is not below its $G_{12}$ (or whose $S_{12}$ is too
  large a part of $X_c$) cannot kink at $X_c$ and is refused.
- The load factor has no closed form and is searched numerically: a second
  or two per solve on the production mesh.

## In-situ strengths

A ply held between plies of other angles cracks later than on its own, the
thinner its block of equal plies the later: a crack in it cannot open freely.
The transverse tensile and in-plane shear strengths of a unidirectional
laminate, which every criterion above takes, are then too low for it.
`in_situ_stack` gives the laminate with the strengths each ply has where it is
(opt-in, FE path only):

```python
from porosity_fe import MATERIALS, in_situ_stack

angles = [0, 45, -45, 90, 90, -45, 45, 0]
ply = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=8, t_ply=0.125)
laminate = in_situ_stack(ply, angles, shear_nonlinearity=2.98e-8)
# `laminate` in place of `ply` in PorosityField, CompositeMesh and FESolver
```

or `porosity-analyze --in-situ 2.98e-8`. {func}`~porosity_fe.material_cards` takes
the same laminate, and writes a material for each strength.

**Method.** The slit-crack analysis of the LaRC04 report (its section 3.1,
after Dvorak and Laws), with
$\Lambda = 2\,(1/E_2 - \nu_{21}^2/E_1)$ and $t$ the thickness of the block:

| Block | $Y_t$ | $S_{12}$ |
|---|---|---|
| Between others | the higher of $\sqrt{8 G_{Ic}/(\pi t \Lambda)}$ and $1.12\sqrt2\,Y_t$ | root of eq. 61 or 55, the higher |
| At a face | the higher of $1.79\sqrt{G_{Ic}/(\pi t \Lambda)}$ and $Y_t$ | half the energy of eq. 61, or $S_{12}$ |
| The whole laminate | $Y_t$ | $S_{12}$ |

It needs the ply's $G_{Ic}$, and for the shear strength its $G_{IIc}$ and
the non-linearity $\beta$ of $\gamma = \tau/G_{12} + \beta\tau^3$. Without
$\beta$ the shear strength stays the ply's: the formula of a linear ply
gives 291 MPa for IM7/8552 where the measured $\beta$ gives 130.

**What they enter.** $Y_t$ and $S_{12}$ of every criterion, and through them the
envelopes and progressive failure. The through-thickness strengths stay the
ply's, because the neighbours do not hold a crack between the plies closed. So do
the constants of LaRC04 (its eq. 135 and 141), whose criteria take the in-situ
strengths as in the report's Table 6. If you have measured in-situ strengths, set
`sigma_2t_in_situ` and `tau_12_in_situ` of the material yourself.

**What they change.** IM7/8552 $[0/45/-45/90]_s$ of 0.125 mm plies at 3 %
uniform voids, maximum stress, MPa (fraction of the pristine laminate's in
brackets):

| Load | First ply | with $Y_t$ in situ | with $S_{12}$ too | Ultimate | with $Y_t$ in situ | with $S_{12}$ too |
|---|---|---|---|---|---|---|
| Tension | 321 (0.835) | 552 (0.835) | 552 (0.835) | 742 (0.890) | 742 (0.890) | 819 (0.889) |
| Compression | 533 (0.812) | 533 (0.812) | 533 (0.812) | 533 (0.812) | 533 (0.812) | 533 (0.812) |
| Shear | 321 (0.836) | 345 (0.842) | 404 (0.842) | 360 (0.813) | 366 (0.812) | 404 (0.842) |

The load at the first crack rises by up to 70 %. The share voids take of it does
not, unless another mode comes first.

**Checks.** The four in-situ strengths of IM7/8552 in Camanho, Maimí and Dávila
(2007, Table 4: 160.2, 101.4, 130.2 and 107.0 MPa) come out to 0.1 MPa.

**Limits.**

- **Thick blocks.** The 90° blocks of three AS4/3501-6 $[0/90_n]_s$ laminates (NASA
  CR-4472, Fig. 2.10) crack at 97, 77 and 66 MPa for 0.25, 0.51 and 1.02 mm. A
  $G_{Ic}$ of 0.19 N/mm, chosen to give the first, gives 90 for the other two by
  the rule for thick blocks, 17 and 37 % too high. Do not count on it for blocks
  of more than two or three plies.
- **Porosity** multiplies the in-situ strengths by the same factor as the ply's
  own. No data say whether it should.
- **LaRC04 in compression.** The higher shear strength holds the fibres better,
  so with $\beta$ a ply kinks above its $X_c$: 637 MPa instead of 572 for the
  laminate above. That follows from the report's criteria; it has not been compared
  with tests here.
- **Coupons with a hole.** They do not improve the open-hole predictions below.
  On the 8 x 8 mesh the 2, 6 and 10 mm holes go from 528, 436 and 385 MPa to 557,
  446 and 426, against 556, 439 and 374 measured: closer for the smallest, 14 %
  too high for the largest.
- The empirical solver takes no in-situ strengths: its laws are fitted to
  laminates.

## First-ply-failure load factor

The analysis is linear, so scaling the applied load by $\lambda$ scales
every stress by $\lambda$. At each Gauss point the failure index becomes a
polynomial in $\lambda$: linear for maximum stress, quadratic for Tsai-Wu
and the Hashin modes. (LaRC04's kinking and fracture-plane modes are not
polynomials; their first crossing is searched numerically.)
`first_ply_failure_load_factor` is the smallest
positive $\lambda$ at which any checked point reaches an index of 1. The
margin of safety is $\lambda - 1$.

## Progressive failure (ultimate load)

First-ply failure is not the strength of a multidirectional laminate. Its
transverse plies crack early and its fibres carry on.
`FESolver.progressive_failure` follows the failures after the first one
(`porosity_fe.fe.progressive`):

```python
fe = FESolver(mesh, material, field)
r = fe.progressive_failure(resultants=(1, 0, 0))    # tension along x
r.first_ply_stress, r.ultimate_stress               # 400, 831 MPa
r.retention                                         # 0.890 of the pristine laminate's
fe.ultimate_envelope(('Nx', 'Ny'))                  # the same around a plane
```

**The method** is ply discount. The model is linear between failures, so
each step is one solve: scale it to the strain at which the next element
fails, cut the stiffness that failure takes away, solve again. The strain
never goes back, as in a displacement-controlled test. The highest load on
the way is the ultimate one, and the analysis ends when the load at the
strain reached falls below half of it. What a failure takes is Table 3 of
Sleight (NASA/TP-1999-209107, 1999), with the third direction this 3-D model
adds:

| Failure | Moduli lost | Poisson's ratios that fall with them |
|---|---|---|
| Fibre | $E_{11}$, $G_{12}$, $G_{13}$ | $\nu_{12}$, $\nu_{13}$ |
| Matrix | $E_{22}$, $G_{12}$, $G_{23}$ | $\nu_{21}$, $\nu_{23}$ |
| Interlaminar | $E_{33}$, $G_{13}$, $G_{23}$ | $\nu_{31}$, $\nu_{32}$ |

A mode that has failed in an element is not checked there again; the others
are. An element that reaches several modes at once takes the governing one,
and the rest are judged after the load has moved.

**Two ways to load it.**

- `resultants=(N_x, N_y, N_xy)`: all four edges follow the laminate strain,
  as for the failure envelopes ({doc}`fe`). There is no free edge. Where
  porosity does not vary in the plane this is lamination theory, and one
  column of elements is exact, so it takes a fraction of a second. **Use it
  for the strength of an unnotched laminate.**
- `loading='tension'`, `'compression'` or `'shear'`: the coupon of `solve`
  with its free edges, or the open-hole coupon. Elements fail one by one, so
  this takes many solves: on the production mesh, about four minutes for a
  quasi-isotropic coupon in tension and six seconds in compression, twice
  that with the pristine reference (`reference=False` leaves it out).

**What the numbers say.** T800/epoxy at 3 % uniform voids with the
default (calibrated) strength rule, gripped edges, MPa (fraction of the pristine
laminate's in brackets):

| Laminate, load | First ply | Ultimate |
|---|---|---|
| $[0/45/-45/90]_s$, tension | 400 (0.835) | 831 (0.890) |
| $[0/45/-45/90]_s$, compression | 466 (0.812) | 466 (0.812) |
| $[0/45/-45/90]_s$, shear | 359 (0.811) | 359 (0.811) |
| $[0/90]_{2s}$, tension | 512 (0.836) | 1246 (0.890) |
| $[45/-45]_{2s}$, tension | 167 (0.835) | 167 (0.835) |

Where fibres carry the load to the end, the ultimate load falls with the
ply's fibre strength, not with its transverse strength. Where the first
failure is a fibre failure, or the laminate has no fibres along the load, it
is also the last.

Over the seven tension datasets (`validate_porosity --fe`,
against `--fe-first-ply`) the error falls from 12.5 % at first-ply failure to
8.9 %, the empirical solver's. All of it comes from the three laminates that
crack early (`rojek_2019` 20.5 to 11.6 %, `liu_2018_md` 18.2 to 6.4 %, `elhajjar_2025` 12.6
to 8.3 %).
Compression, shear and transverse tension do not gain. Assuming that voids do nothing to the
ultimate load is as close (8.9 %), because the tension coefficient behind it takes too much off.

With the voids clustered at the midplane the two loads part: the first ply
cracks at 0.716 of the pristine laminate's load, but the ultimate load keeps
0.977. The voids sit in the 90° plies, which carry little at the end. No
dataset tests this.

**The stiffness a cracked ply keeps is an assumption.** `PlyDiscount`
defaults to a thousandth, all but nothing, as in Sleight's analyses. A real
cracked ply between intact neighbours keeps some. Ultimate tension of the
quasi-isotropic laminate above, MPa (retention):

| A cracked ply keeps | Gripped edges | Coupon, free edges (20 mm wide, 8 x 4 elements) |
|---|---|---|
| 0.001 | 831 (0.890) | 664 (0.840) |
| 0.05 | 837 (0.889) | 781 (0.887) |
| 0.2 | 855 (0.889) | 826 (0.888) |
| what its crack density leaves (below) | 883 (0.882) | 860 (0.889) |

With gripped edges the choice hardly matters. On the coupon it does, because
±45° fibres that end at a free edge are loaded through the matrix: with the
matrix gone, the 0° plies are nearly alone. (A wider coupon comes closer to
the gripped value: 715 MPa at 80 mm.) For a coupon's ultimate load use the
crack density below, or run a second value. Fractions at or above `collapse`
are refused, since the leftover stiffness would then carry a laminate without
fibres along the load to any stress.

**Crack density instead of an assumption.** `matrix_cracking='density'`
works out what a cracked ply keeps ({mod}`porosity_fe.fe.ply_cracking`). Its
neighbours load it again over a short distance from every crack, so it goes
on carrying load between the cracks, and cracks further as the strain grows.
In the one-dimensional analyses reviewed in Nairn (NASA CR-4472, 1992) the
stress between two cracks $2a$ apart is $s\,(1 - \cosh\phi x/\cosh\phi a)$.
With $X = \phi a$ the ply keeps the fraction $1 - \tanh X / X$ of its modulus,
and the stress midway, where the next crack forms, is $s\,(1 - 1/\cosh X)$.
Setting that to the ply's strength ties $X$ to the strain, and the
stress-transfer constant $\phi$ drops out:

| Strain over the one at first cracking | Fraction of its stiffness kept | Average stress over its strength |
|---|---|---|
| 1 | 1 | 1 |
| 1.1 | 0.68 | 0.75 |
| 1.5 | 0.47 | 0.70 |
| 2 | 0.34 | 0.68 |
| 2.5 | 0.27 | 0.68 |

So there is no fraction to choose, and the last column says why it matters: a
cracked ply does not let go of its load, it holds about 0.7 of it. In shear
the same law runs on its own, longer $X$. Cracks held closed carry
compression but no shear. `PlyDiscount` is left for the plies that are
crushed, split from the next, or have no neighbour of another angle.

$\phi$ is needed only to turn $X$ into a density, `crack_density` in cracks per
mm: $\phi / (2 X t)$, with $t$ half the thickness of the block of equal plies
(all of it at a surface). It comes from the ply's own moduli, with one length
(the depth to which the neighbour is sheared) chosen to match finite-element
cells with explicit cracks.

How it was checked:

- **Cells with explicit cracks.** The fraction kept is within 0.03 for
  opening and 0.04 for shear of a separate finite-element model, for carbon
  and glass plies at spacings from 1.5 block thicknesses up.
- **Measured crack densities.** For three AS4/3501-6 $[0/90_n]_s$ laminates
  (the report's Fig. 2.10), the load at each density is about 6 % off on
  average while the density rises 4 to 19 times, given the strength of the 90°
  plies in each laminate. That strength is 97, 77 and 66 MPa for $n$ = 1, 2 and 4:
  thin plies crack later than their own strength says, which this law does not
  predict. "In-situ strengths" above goes part of the way.
- **Measured moduli.** For a glass $[0/90_3]_s$ laminate (Highsmith and
  Reifsnider, the report's Fig. 2.9) the predicted laminate modulus is 8 % too
  high on average. The explicit-crack cells are 7 % too high there too, so
  the gap is in what they share, such as a perfect bond between the plies,
  and not in this law.
- **The load path** runs at most 3 % below lamination theory with the
  continuous law, because the cracking is followed in steps of 10 % in strain.

What it changes, for the laminate of the table above: 860 MPa on the coupon,
where the assumed fractions gave anything from 664 to 826, and 883 MPa with
gripped edges instead of 831. A cracked ply holds a share of its *transverse*
strength, which porosity lowers more than the fibres', so the gripped
laminate retains a little less (0.882 against 0.890). The seven tension
datasets do not tell the two models apart (8.8 and 8.9 % off). It takes
several times the solves of ply discount on a coupon.

**It does not remove the dependence on the element size**, below, and with a
hole that is worse than with ply discount. For the strength of a coupon with
a hole give the fibres a fracture energy as well, next, or use the
notched-strength criteria of {doc}`fe`, "Open-hole coupons".

### Strength of a coupon with a hole

At the edge of a hole the fibres pass their strength long before the coupon
fails. An element whose fibres let go at once therefore breaks too early, at a
load that falls with the element size and is the same for a small hole and a
large one. `fiber_fracture_energy=` makes the fibres take that energy, in N/mm,
for every mm² of them that breaks ({mod}`porosity_fe.fe.fiber_fracture`):

```python
mesh = CompositeMesh.for_open_hole(field, material, hole_diameter=6.0, width=36.0,
                                   length=72.0, n_circumferential=8, n_radial=8,
                                   ply_angles=[90, 0, 45, -45, -45, 45, 0, 90],
                                   band_width=1.0)
path = FESolver(mesh, material, field, ply_angles=...).progressive_failure(
    'tension', matrix_cracking='density', fiber_fracture_energy=81.5)
path.ultimate_stress        # over the gross section
```

or `porosity-analyze --fe tension --open-hole 6 --fiber-fracture-energy 81.5`.

**The law** is the exponential softening of Maimí, Camanho, Mayugo and Dávila
(NASA/TM-2006-214282, 2006). Beyond the strain $\varepsilon_0$ at which it
reaches its strength $X$ a ply carries
$X \exp[-A(\varepsilon/\varepsilon_0 - 1)]$ along its fibres, with
$A = 2 l X^2 / (2 E_1 G_f - l X^2)$ so that an element $l$ long along the
fibres takes $G_f / l$ per volume, whatever $l$ is (Bažant's crack band). It is
followed in steps of 10 % in strain whose peaks lie on the law, and $A$ is
adjusted so that the steps take the energy exactly. The law reads the
element's mean fibre stress. Elements near the hole longer than
$2 E_1 G_f / X^2$ (5.2 mm for IM7/8552) are refused.

**The fibres may break only across the net section**, in one band of elements
through the centre of the hole; matrix failure is free everywhere. That is an
assumption, and the result does not converge without it. A 0° ply that
softens is still held by the plies that do not. On fine elements its softening
is too gentle to overcome them, so it spreads instead of gathering in one
crack, every element it reaches takes the energy of a crack, and the strength
rises with every refinement (374 to 489 MPa over four meshes in a
two-dimensional trial). The tests
below all broke across the net section. `band_width=` gives the mesh a band of
constant width there, about 1 mm.

**The energy is a measured property and has no default.** Published values,
N/mm:

| Material | Tension | Compression | Source |
|---|---|---|---|
| IM7/8552 | 81.5 | 106.3 | Camanho, Maimí and Dávila (2007), compact tension and compression |
| IM7/8552 | | 61 | the property set of the NASA Advanced Composites Project (NASA/TM-20205009618, Table 3) |
| T300/913 | 89.8 | 78.3 | Pinho, quoted in NASA/TM-2006-214282 |

**Tension against tests, with nothing fitted.** Open-hole tension of IM7/8552
$[90/0/\pm45]_{3s}$ laminates, width six times the hole (Camanho, Maimí and
Dávila, 2007, NTRS 20070035071, Tables 1, 2, 5 and 7). Gross-section strength,
MPa, from half of $[90/0/45/-45]_s$ held flat at its mid-plane,
`matrix_cracking='density'`, with 12 x 12 and 8 x 8 elements per quarter of the
ring:

| Hole, mm | Measured | 12 x 12 | Difference | 8 x 8 | Difference |
|---|---|---|---|---|---|
| 2 | 555.7 | 504 | -9 % | 528 | -5 % |
| 4 | 480.6 | 446 | -7 % | 477 | -1 % |
| 6 | 438.7 | 411 | -6 % | 436 | -1 % |
| 8 | 375.7 | 381 | +1 % | 406 | +8 % |
| 10 | 373.7 | 367 | -2 % | 385 | +3 % |

The mean error is 5.2 % on the finer mesh; the model of that paper has 5.0 % on
the same tests. The 8 x 8 mesh is 5 to 7 % higher and closer to these tests
(3.5 %) by that much luck. It is the one `--fiber-fracture-energy` uses, for a
quarter of the time. At the 6 mm hole the finer mesh has converged, where
fibres that let go at once give a strength that keeps falling:

| Elements per quarter of the ring | Fracture energy, MPa | Fibres let go at once, MPa |
|---|---|---|
| 8 x 8 | 436 | 390 |
| 12 x 12 | 411 | 300 |
| 16 x 16 | 409 | 263 |

The width of the band matters less: 426, 436 and 449 MPa for 0.5, 1 and 2 mm
on the 8 x 8 mesh.

A second material, T300/1034-C with a 6.35 mm hole in a 25.4 mm wide coupon and
the energy of T300/913 (Tables 1 to 3 and 5 of the report), on the 8 x 8 mesh:

| Laminate | Measured | Predicted | Difference |
|---|---|---|---|
| $[0/(\pm45)_3/90_3]_s$ | 235.8 | 230 | -2 % |
| $[0/(\pm45)_2/90_5]_s$ | 185.8 | 205 | +10 % |
| $[0/\pm45/90_7]_s$ | 160.0 | 158 | -1 % |

With ply discount in place of the crack density the 2, 6 and 10 mm holes give
458, 389 and 388 MPa: cracked plies then slide free of their neighbours at the
edges.

In a separate two-dimensional laminate model (with ply discount) the strength
at the 6 mm hole stays between 437 and 455 MPa for bands 0.25 to 1 mm wide on
meshes of 8 x 8 to 24 x 24 elements per quarter; there, fibres that let go at
once give 308 to 284 MPa, falling with refinement, and the same strength for
every hole size.

**Compression against tests, with nothing fitted.** Open-hole compression of six
IM7/8552 coupons with measured ply properties: $[45/90/-45/0]_{4s}$ with three
hole sizes, width five times the hole (Lee and Soutis, 2008, Table 1 and Fig. 6),
and NASA's quasi-isotropic, hard $[(45/-45/0_2)_3]_s$ and soft
$[45/-45/0/45/-45/90/(45/-45)_2]_s$ laminates, 6.35 mm hole and 38.1 mm wide
(NASA/TM-20205009618, Tables 1 to 4). One repeat of the laminate (half of the
soft one) held flat at its mid-plane, `matrix_cracking='density'`, 12 x 12
elements per quarter of the ring, MPa, for both energies above:

| Coupon | Measured | 61 N/mm | Difference | 106.3 N/mm | Difference | NASA's model |
|---|---|---|---|---|---|---|
| 6.35 mm hole | 351 | 314 | -11 % | 370 | +5 % | |
| 12.7 mm hole | 301 | 271 | -10 % | 310 | +3 % | |
| 25.4 mm hole | 285 | 253 | -11 % | 277 | -3 % | |
| NASA, quasi-isotropic | 334 | 344 | +3 % | 387 | +16 % | 321 |
| NASA, hard | 456 | 447 | -2 % | 512 | +12 % | 430 |
| NASA, soft | 280 | 311 | +11 % | 342 (8 x 8) | +22 % | 252 |

With 61 N/mm the mean error is 8.0 %, and the largest hole has 0.81 of the
strength of the smallest, as measured. With 106.3 N/mm it is 10 %, mostly too
high (its soft laminate on the coarser mesh). Use the lower energy unless you have
your own. NASA's detailed model (elements of 0.2 mm, delamination included) is
6.7 % off on its three. The two published energies are for the same material and one
is 1.7 times the other: 10 to 18 % in strength, which is the uncertainty of such a
prediction.

- **Mesh.** NASA's quasi-isotropic coupon gives 353, 344, 332 and 330 MPa with 8,
  12, 16 and 20 elements per side (61 N/mm), the 6.35 mm hole of Lee and Soutis
  329, 314 and 308 with 8, 12 and 16: the strength settles, 2 to 4 % below the
  table. The 8 x 8 mesh of `--fiber-fracture-energy` is up to 10 % above the
  table (the hard laminate, 492 MPa). A band half as wide gives 3 % less.
- **Fibres let go at once** give 234 and 225 MPa for NASA's quasi-isotropic
  coupon (8 x 8, 12 x 12), a third too low.
- **The compressive strength** matters less than the energy but is as uncertain:
  1200 MPa (Camanho's coupons) in place of the 1690 of Lee and Soutis lowers the
  6.35 mm hole from 389 to 336 MPa (106.3 N/mm, 8 x 8).
- **Without a hole** the ply of Lee and Soutis gives 647 MPa for their laminate,
  against 644 to 675 measured.

**What voids do to a coupon with a hole** is a prediction of this model alone: no
test of a porous notched laminate is in the validation database. At 3 % uniform
voids, on the 8 x 8 mesh:

| Coupon | No voids, MPa | 3 % voids, MPa | Retention | The laminate without a hole |
|---|---|---|---|---|
| Tension, 6 mm hole (Camanho's) | 436 | 409 | 0.94 | 0.88 |
| Compression, 6.35 mm hole (NASA's quasi-isotropic) | 353 | 309 | 0.88 | 0.81 |
| Compression, 25.4 mm hole (Lee and Soutis's) | 267 | 228 | 0.85 | 0.81 |

A hole hides part of the effect of the voids, because the strength then depends on
the fracture energy as well as on the strength of the fibres. The energy is
taken as given at every void content: if voids lower it too, the loss is larger.

**What it leaves out.** Porosity's effect on the energy. Splitting and
delamination at the hole, which govern laminates with blocks of equal plies. The
predictions above have no residual stress: with `delta_T=-155` the 6 mm hole in
tension goes from 436 to 446 MPa (8 x 8 mesh). A run takes minutes for a few plies:
model one repeat of a repeated layup.

**With a residual stress.** `progressive_failure(..., delta_T=-125.0)`, also on
`ultimate_envelope`, starts from the cooled laminate. The residual stress is
solved again after every failure, because a cracked ply lets go of its share of
it. That also moves the unloaded laminate, which grows a little longer along
the 0° plies it had held in compression: `released_strain`, with
`stress = modulus * (strain - released_strain)`. With `resultants` it is the
residual stress of the laminate held flat, with `loading` that of the coupon
standing free ({doc}`thermal`). A first failure at zero load is one the residual
stress causes by itself.

It moves the first crack a lot and the ultimate load hardly at all.
AS4/3501-6 $[0/45/-45/90]_s$ at 3 % uniform voids, $\Delta T = -125$ K, MPa
(fraction of the pristine laminate's in brackets):

| Load | First ply | with $\Delta T$ | Ultimate | with $\Delta T$ |
|---|---|---|---|---|
| Tension | 282 (0.835) | 102 (0.671) | 677 (0.890) | 674 (0.889) |
| Compression | 366 (0.842) | 366 (0.842) | 408 (0.812) | 404 (0.811) |
| Shear | 183 (0.842) | 101 (0.671) | 303 (0.812) | 297 (0.810) |

The strength of the fibres decides the ultimate load, and the residual stress
along them is small. Every step of the load path of four laminates under four
loads, from a 300 K cool-down to a 60 K warming, matches an independent
lamination-theory calculation to $10^{-8}$.

**The criterion** has to say which mode fails, so Tsai-Wu is refused.
Maximum stress is the default. Hashin's fibre-tension mode contains the
in-plane shear, so shear in a 0° ply helps break its fibres. Under
$N_{xy} = 0.4\,N_x$ its ultimate load is 28 % below maximum stress, with
which LaRC04 agrees. Knight (*Factors Influencing Progressive Failure
Analysis Predictions for Laminated Composite Structure*, NASA, 2008, Table 1)
finds the same against tests of two open-hole laminates in tension: maximum
stress within 2 %, Hashin 23 to 26 % low. For the same reason a fibre mode
that shear has driven to 1 counts as a matrix failure: for Hashin where the
shear term is the larger one, for LaRC04 where the fibre stress is below half
its strength.

**Verification.** Every step of the load path of five laminates under five
loads, porous and pristine, with two discounts and two criteria, matches an
independent lamination-theory ply-discount calculation to $10^{-9}$.

**Limits.**

- By default a failed ply loses its stiffness at once and through the whole
  element. With either model of the matrix the strengths are the ply's own
  unless you give an `in_situ_stack`, there is no
  delamination growing from the cracks, and without `fiber_fracture_energy`
  failure that starts at a stress concentration (a hole, a free edge) depends
  on the element size. Ultimate tension, MPa:

  | Model | Elements | Ply discount, 0.001 | Ply discount, 0.2 | Crack density |
  |---|---|---|---|---|
  | The coupon above | 8 x 4 x 8 | 664 | 826 | 860 |
  | | 16 x 6 x 8 | 636 | | 837 |
  | | 30 x 10 x 8 | 589 | | 800 |
  | $[0/45/-45/90]$ with a 6 mm hole, no voids | 1024 | 408 | 458 | 487 |
  | | 2304 | 412 | 371 | 376 |

- With `strength_degradation='stiffness'` porosity hardly lowers the ply
  strengths, so the ultimate load hardly falls either.
- No delamination (a mesh with one is refused) and no buckling. In
  compression the ultimate load is a material one. No residual stress unless
  you give a `delta_T`.

## Interlaminar stresses and delamination onset

The criteria above check the ply stresses at the Gauss points, which sit
inside the plies. Delamination starts at a ply interface, so
{func}`~porosity_fe.interface_tractions` recovers the stress vector on the
interfaces themselves, and {func}`~porosity_fe.delamination_onset` checks it
with the stress-based onset criteria of the literature. Both are
post-processing of a solve: nothing {meth}`FESolver.solve
<porosity_fe.FESolver.solve>` computes changes. Implementation:
`porosity_fe.fe.interlaminar`. An explicit delamination, once present, is
judged by its energy release rates instead ({doc}`delamination`).

```python
from porosity_fe import (MATERIALS, CompositeMesh, FESolver, PorosityField,
                         delamination_onset)

mat = MATERIALS['T800_epoxy']
pf = PorosityField(mat, 0.02)
mesh = CompositeMesh(pf, mat, nx=30, ny=10, nz=24)
result = FESolver(mesh, mat, pf).solve('tension')

tr = result.interface_tractions(mesh)      # per interface node
tr.traction, tr.jump                       # (tau_xz, tau_yz, sigma_zz), MPa
onset = delamination_onset(result, mesh, mat)
onset.max_index, onset.critical_interface, onset.critical_location
onset.onset_load_factor                    # onset at this multiple of the load
onset.interior_onset_load_factor           # away from the free edges
onset.grid(onset.index, onset.critical_interface)   # (ny+1, nx+1) map
```

### Interface tractions

Interface $k$ lies between ply $k$ and ply $k + 1$ from the bottom face. It
is a node layer of the mesh when $(k+1)\,n_z/n_\text{plies}$ is an integer:
every interface is when $n_z$ is a multiple of $n_\text{plies}$, the
production resolution. At each such interface the traction is

$$
\mathbf t = \boldsymbol\sigma \cdot \mathbf e_z = (\tau_{xz},\ \tau_{yz},\ \sigma_{zz})
$$

in the laminate frame. It is the stress vector acting on the interface
plane, the same physical vector whichever ply it is computed from, so its
two sides can be compared directly.

Each side is recovered from its own element layer. The eight Gauss-point
stresses of an element are extrapolated to its corners with the trilinear
extrapolation of {func}`~porosity_fe.extrapolate_to_nodes`,
$\mathbf v_n = \mathbf N_{gp}^{-1}\mathbf v_{gp}$. On the face the element
shares with the interface, that gives a bilinear traction field. At each
interface node the face values of each side are averaged, giving
$\mathbf t^-$ from below and $\mathbf t^+$ from above. The result reports
both, their average $\bar{\mathbf t} = (\mathbf t^- + \mathbf t^+)/2$ and the
jump $\mathbf t^+ - \mathbf t^-$.

The exact traction is continuous across a bonded interface (equilibrium),
so the jump measures how well the mesh resolves the interlaminar stress.
On a 1 mm $[0/90]_s$ T800 laminate in tension, the RMS jump at the $0/90$
interface, 0.5 to 2 mm in from the free edge, falls from 90 % to 58 % to
31 % of the RMS traction as the mesh goes from 10 to 20 to 40 elements
across the 5 mm width and from 1 to 2 to 4 element layers per ply
(`tests/test_interlaminar.py`). At the free edge itself the stress is
singular: the jump does not vanish there, and the edge value grows under
refinement.

The recovered tractions satisfy equilibrium with lamination theory. On the
$[45/-45]_s$ laminate in tension, $\tau_{xz}$ at the $45/-45$ interface is
$-\partial N_{xy}/\partial y$ of the $+45$ ply, so its integral from
mid-width to the free edge equals the ply's in-plane shear force of
lamination theory. The finest of the three meshes above is 12 % low, the
error halves with each refinement (first-order convergence near the
singularity), and the Richardson extrapolation of the two finest meshes is
within 0.3 %. The same holds for $\tau_{yz}$ and the transverse force
$N_{yy}$ of the $0°$ ply of the $[0/90]_s$ laminate.

On a delaminated interface only the faces whose four corner pairs are
bonded are used. The crack faces are traction free, or carry a contact
pressure (in {attr}`FieldResults.interface_forces
<porosity_fe.FieldResults.interface_forces>`), and the extrapolated stress
next to the front is not an interface traction. Nodes inside a delamination
are therefore reported as not valid (`NaN`), and so are nodes whose faces
all touch a void element or an element the criteria skip (mean porosity
above 0.95).

### Averaging

At a free edge the interlaminar stress is singular, so a criterion on the
point stress depends on the mesh. Brewer & Lagace (1988) evaluated their
criterion on stresses averaged over a characteristic distance from the
edge, $x_\text{avg}$; the default here is one ply thickness, the averaging
distance usually attributed to Kim & Soni (1984). It is a calibration
parameter: the averaged edge stress, and with it the predicted onset load,
depends on it.

`delamination_onset` averages the two-sided traction over a square in-plane
window of side $x_\text{avg}$. The window is centred on each node and
shifted inward where it would cross a plate edge, so at a straight free
edge it spans exactly $x_\text{avg}$ from the edge, Brewer & Lagace's
averaging distance. The average is the exact integral of the bilinear face
fields over the part of the window on valid faces. `x_avg=0` uses the nodal
traction without averaging. The averaged stress converges under refinement
only once the elements are smaller than $x_\text{avg}$.

### Onset criteria

`criterion='brewer_lagace'` (default) is the quadratic criterion of Brewer &
Lagace (1988) on the averaged traction, in the laminate frame:

$$
FI = \left(\frac{\langle\bar\sigma_{zz}\rangle}{Z_t}\right)^2
 \left[+ \left(\frac{\langle-\bar\sigma_{zz}\rangle}{Z_c}\right)^2\right]
 + \left(\frac{\bar\tau_{xz}}{S_{13}}\right)^2 + \left(\frac{\bar\tau_{yz}}{S_{23}}\right)^2 ,
$$

with $\langle\cdot\rangle$ the positive part and onset at $FI = 1$. The
compression term is included only when `Zc` (an interlaminar compressive
strength, MPa) is passed; by default through-thickness compression does not
drive onset.

`criterion='ye'` is the quadratic criterion usually attributed to Ye (1988),
$(\langle\sigma_{33}\rangle/Z_t)^2 + (\tau_{13}/S_{13})^2 + (\tau_{23}/S_{23})^2$,
without a compression term. PorosityFE evaluates it with the averaged
shears rotated into the material axes of each of the two plies at the
interface and takes the larger index. With the default strengths
($S_{13} = S_{23} = \tau_\text{ilss}$) the shear term does not depend on the
in-plane axes, and the two criteria coincide.

```{note}
We did not re-read Brewer & Lagace (1988), Kim & Soni (1984) or Ye (1988)
for this implementation. The forms above are the ones these papers are
cited for, and the evaluation of Ye's criterion in the ply axes, the window
and its edge rule are PorosityFE's choices.
```

### Strengths and their fallbacks

The interface criteria use $Z_t$ = `sigma_3t`, $S_{13}$ = `tau_13` and
$S_{23}$ = `tau_ilss`, degraded at the porosity of the interface node (the
local $V_p$ at the interface) by the rule of the solve: the calibrated laws
of [Calibrated strengths](#calibrated-strengths-the-default), or with
`strength_degradation='stiffness'` the matrix ratio $r_m$ of
[Stiffness heuristic](#stiffness-heuristic), or its
[directional ratios](#directional-strengths-opt-in) with
`porosity_degradation='directional'`.
When the optional strengths are `None` each criterion falls back as
before:

| Criterion | $\sigma_{33}$ in tension | $\tau_{13}$ | $\tau_{23}$ |
|---|---|---|---|
| Tsai-Wu | `sigma_3t`, else `sigma_2t` | `tau_13`, else `tau_12` | `tau_ilss` |
| Maximum stress | `sigma_3t`, else `sigma_2t` | `tau_13`, else `tau_12` | `tau_ilss` |
| Hashin and LaRC04 delamination mode | `sigma_3t`, else `sigma_2t` | `tau_13`, else `tau_ilss` | `tau_ilss` |
| Interface (Brewer-Lagace, Ye) | `sigma_3t`, else `sigma_2t` | `tau_13`, else `tau_ilss` | `tau_ilss` |

The defaults are inconsistent: Tsai-Wu and maximum stress check $\tau_{13}$
against the in-plane shear strength $\tau_{12}$, while Hashin and the
interface criteria check it against the short-beam strength
$\tau_\text{ilss}$. They are kept so that no existing result changes;
setting `tau_13` makes every criterion use the same value. In the
Brewer-Lagace criterion $\bar\tau_{xz}$ meets $S_{13}$ and $\bar\tau_{yz}$
meets $S_{23}$, with $x$ the $0°$ direction of the laminate; with the
defaults both are $\tau_\text{ilss}$.

The stand-ins of the table give the pristine value. By default porosity lowers it by
the law of the slot it fills, whatever the void shape: $Z_t$ by that of
interlaminar tension, $S_{13}$ and $S_{23}$ by that of interlaminar shear, all with
$\alpha = 10.0$. With `strength_degradation='stiffness'` every interlaminar strength
is lowered by the same $r_m$, the square root of the in-plane matrix stiffness
ratio, unless `porosity_degradation='directional'` gives each its own direction's
ratio, so that flat voids weaken the interface more
([Directional strengths](#directional-strengths-opt-in)). Without the stiffness
heuristic the directional option changes no strength.

### Onset load factor

The analysis is linear, so the averaged traction at a multiple $\lambda$ of
the load is $\bar{\mathbf t}_\text{th} + \lambda\,\bar{\mathbf t}_m$. The
prestress $\bar{\mathbf t}_\text{th}$ is the thermal residual traction of a
combined solve (`load_factor_basis='mechanical_with_residual'`, recovered
from {attr}`FieldResults.residual_stress_local
<porosity_fe.FieldResults.residual_stress_local>`), and zero for a
mechanical or a thermal-only solve. The onset index is then quadratic in
$\lambda$:

- without a prestress the normal term keeps its branch for $\lambda > 0$,
  so $\lambda = 1/\sqrt{FI}$;
- with one, $\sigma_{zz}$ can change sign as $\lambda$ grows, so each branch
  of the normal term is solved on the interval of $\lambda$ where its sign
  holds, with the rationalized root of `_positive_root_offset`, as for the
  Hashin load factor above. The factor is 0 where the prestress alone has
  reached onset.

`onset_load_factor` is the smallest factor over the evaluated nodes and
`critical_location` the node of the largest index. The interior variant
(`interior_max_index`, `interior_onset_load_factor`) leaves out the nodes
closer than `interior_margin` to a lateral face, by default
$\max(h, 2\ \text{element widths})$ per in-plane direction as for the
interior failure metrics of the in-plane loading modes. For the short-beam
and flexure specimens pass `interior_margin` explicitly: the shear-span
interior of their ply criteria is not applied here.

### Free-edge delamination (O'Brien)

A laminate in tension that delaminates from its free edges loses axial
stiffness in proportion to the delaminated area. From this rule of
mixtures, O'Brien derived a strain energy release rate independent of the
delamination size (his eq. 10),

$$
G = \frac{\varepsilon^2 t}{2}\left(E_\text{LAM} - E^*\right),
\qquad
E^* = \frac{1}{t}\sum_i E_i\, t_i ,
$$

with $\varepsilon$ the nominal strain, $t$ the laminate thickness,
$E_\text{LAM}$ the axial modulus of the intact laminate and $E^*$ that of
the laminate completely delaminated along the chosen interfaces, from the
moduli $E_i$ and thicknesses $t_i$ of the sublaminates it then falls into
(each at the same axial strain, free to take its own transverse strain).
{func}`~porosity_fe.obrien_edge_delamination` computes it from lamination
theory with the pristine ply stiffness:

- By default every modulus is $1/(t\,a_{11})$ with $\mathbf a = \mathbf
  A^{-1}$ (O'Brien's eq. 1). This neglects the bending-extension coupling
  of the unsymmetric sublaminates, as O'Brien did for his predictions.
- `bending_coupling=True` uses the in-plane block of the inverse of the full
  $\mathbf{ABD}$ matrix of each stack about its own mid-plane (his
  eq. B1), which lowers $E^*$ and raises $G$.

Equation (10) assumes one delamination growing from each edge, moving
between the interfaces as O'Brien observed. With $m$ interfaces delaminating
together, each crack front releases $G/m$
(`EdgeDelamination.G_simultaneous`); O'Brien states the $m = 2$ case in his
Appendix A, where he doubles his finite-element values to compare them
with eq. (10). Compare $G$ with a toughness in the same convention. The
rule of mixtures holds once the delamination has grown a short distance
from the edge, below which his finite-element $G$ is smaller; $G$ is the
total, without a mode split.

O'Brien's edge-delamination specimen is $[\pm30/\pm30/90/\overline{90}]_s$:
11 plies, the centre $90°$ ply not repeated, delaminated at both $-30/90$
interfaces (interfaces 3 and 6 from the bottom). With his T300/5208 ply
($E_{11} = 138$ GPa, $E_{22} = 15$ GPa, $G_{12} = 5.9$ GPa,
$\nu_{12} = 0.21$) and 1.51 mm thickness:

| Quantity | O'Brien (NASA TM-81940) | `obrien_edge_delamination` |
|---|---|---|
| $E^*/E_\text{LAM}$, no coupling (eq. 1) | 0.743 | 0.745 |
| $E^*/E_\text{LAM}$, with coupling (eq. B1) | 0.69 | 0.693 |
| $G$ at the measured onset strain $3470\ \mu\varepsilon$ | 137 J/m² ($G_c$) | 135 J/m² |

His measured stiffness loss extrapolated to $E^* = 0.742\,E_0$, which the
uncoupled value matched.

The FE model gives a cross-check. A $3 \times 6$ mm coupon of the specimen
in tension, one element per ply and 0.125 mm elements across the width,
with explicit delaminations 1.5 mm in from the free edge in both $-30/90$
interfaces along the whole length ({doc}`delamination`):

- releases 0.9 % less energy per crack front than $G/2$, the value for two
  interfaces growing together (from the effective modulus at two
  delamination widths, fixed grip);
- has a VCCT $G_T$ at mid-length 5 % below $G/2$, with
  $G_\text{I}/G_T = 0.58$ and $G_\text{III}$ negligible.

```python
# t300: a MaterialProperties with the ply constants above, t_ply = 1.51 / 11
layup = [30, -30, 30, -30, 90, 90, 90, -30, 30, -30, 30]
edt = obrien_edge_delamination(t300, layup, [3, 6], 3470e-6)
edt.E_star / edt.E_LAM, edt.G              # 0.745, 0.135 N/mm
edt.critical_strain(0.137)                 # onset strain for G_c = 0.137 N/mm
```

Source: T. K. O'Brien, "Characterization of delamination onset and growth
in a composite laminate", NASA TM-81940, January 1981 (NTRS 19810009574),
for the equations and numbers above. It was published in *Damage in
Composite Materials*, ASTM STP 775 (1982), which we did not access.

### Limits

- The model is linear with smeared porosity. The onset criteria are
  stress-based screens, not fracture mechanics, and their free-edge values
  depend on $x_\text{avg}$ and, until the elements are smaller than
  $x_\text{avg}$, on the mesh. Check the jump and refine.
- The strengths follow the rule of the solve. The default one
  ([Calibrated strengths](#calibrated-strengths-the-default)) is fitted to
  laminate coupons, with the limits listed there. The heuristic one
  ([Stiffness heuristic](#stiffness-heuristic)) is the same in every
  direction unless `porosity_degradation='directional'` is chosen with it, and is
  uncalibrated against measured interlaminar strengths of porous laminates.
- `sigma_2t` and `tau_ilss` stand in for the interlaminar strengths unless
  `sigma_3t` and `tau_13` are set, and no preset sets them.
- The interface onset is computed on request, never by the solve: in the
  app with the sidebar option "Interface delamination onset"
  (Brewer-Lagace, its averaging length an input), in the JSON export as a
  `delamination_onset` block (`FESolver.export_results(..., onset=onset)`)
  and in the VTU as the point field `onset_index`
  (`FieldResults.to_vtu(..., onset=onset)`). The default exports do not
  carry it.
- O'Brien's $G$ uses the pristine ply stiffness, the laminate as given (not
  tiled to `n_plies`) and a uniaxial tensile strain.
