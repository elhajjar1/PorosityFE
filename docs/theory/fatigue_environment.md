# Fatigue and hygrothermal knockdowns

{meth}`~porosity_fe.EmpiricalSolver.get_failure_load` can multiply the
porosity knockdown by two more factors. Both are screening-level models;
design allowables should come from test data (for example CMH-17 Vol. 2
protocols). Both factors are 1 unless asked for, and when active they are
reported separately in `FailureResult.details`. The FE solver does not
apply either one.

## S-N fatigue

{class}`~porosity_fe.FatigueModel` uses the log-linear (Mandell) form

$$
KD_\text{fat} = \max\!\left(0.01,\ 1 - b \log_{10} N\right),
$$

where $N \ge 1$ is the number of cycles (`cycles=`). The default slopes
$b$ ({attr}`Calibration.FATIGUE_B_QI <porosity_fe.Calibration>`) are:

| Mode | $b$ per decade |
|---|---|
| `tension`, `compression`, `transverse_tension` | 0.10 |
| `shear`, `ilss` | 0.08 |

The tension and compression value follows Mandell's (1991) review of
IM-class CFRP. The shallower matrix-dominated slope follows Curtis (1989).
A per-mode dict `FatigueModel(b=...)` overrides them.

The slopes are calibrated at stress ratio $R = 0.1$ (tension-tension). By
default no mean-stress correction is applied: another `R` does not change
the result, and the model warns that it was ignored. Below the 1 % floor
the value is clamped, with a warning.

### Mean-stress correction (opt-in)

`FatigueModel(mean_stress='goodman')` moves the curve to another stress
ratio along a straight constant-life line, the Goodman construction. In
mean stress $m$ and amplitude $a$, both over the static strength $S_0$,
the line runs from the calibrated point at $r_0 = 0.1$,

$$
(m_0, a_0) = \left(x\,\frac{1 + r_0}{2},\ x\,\frac{1 - r_0}{2}\right),
\qquad x = KD_\text{fat}(N),
$$

to the static strength $(1, 0)$. A cycle at load ratio $r$ with maximum
$s$ has $m = s(1 + r)/2$ and $a = s(1 - r)/2$, so on the line

$$
KD_\text{fat}(N, r) = \frac{2k}{(1 - r) + k(1 + r)},
\qquad k = \frac{a_0}{1 - m_0} = \frac{x(1 - r_0)}{2 - x(1 + r_0)} .
$$

At $r = r_0$ it is the calibrated curve, and at $r = 1$ (no cycling) it is
1. $r$ is the ratio of the smaller to the larger load magnitude, so the
correction covers same-sign cycling only:

| Mode | Accepted `R` | $r$ |
|---|---|---|
| `tension`, `shear`, `ilss`, `transverse_tension` | $0 \le R \le 1$ | $R$ |
| `compression` | $R \ge 1$ (compression-compression) | $1/R$ |

Reversed loading ($R < 0$) raises: it needs fatigue data at $R = -1$.
The compression slope has no ratio of its own in the table; $R = 10$, the
same load-magnitude ratio as $R = 0.1$, is taken as its calibration ratio.
No single `R` suits both families, so `R=` also takes a mapping of mode to
`R` (`R={'tension': 0.5, 'compression': 2.0}`); a mode left out takes its
calibration ratio.

A linear constant-life line is conservative for many carbon-fibre
laminates, whose constant-life diagrams bulge outwards (and are often
shifted towards compression). It is not calibrated against porous-laminate
fatigue data here.

### Porosity-dependent slope (opt-in)

`FatigueModel(porosity_slope=K)` steepens the curve with the void content:

$$
b(V_p) = b\,(1 + K\,V_p),
$$

with $V_p$ a fraction. `K = 0` (the default) keeps the slope independent
of porosity. No value of `K` is shipped: the validation database holds no
fatigue data to fit it on, so pass one fitted to your own tests. Pass the
model to the solver as `EmpiricalSolver(..., fatigue_model=...)` (or
`build_empirical_pipeline(..., solver_kwargs={'fatigue_model': ...})`): the
failure load takes the slope at the specimen-average `Vp`, and
{meth}`~porosity_fe.EmpiricalSolver.allowable_porosity` at each trial void
content, so a porosity-dependent slope lowers the allowable.

### The durability table

{func}`porosity_fe.reporting.durability_record` lists every strength mode
and law with the porosity knockdown, the fatigue and hygrothermal factors
and their product. `porosity-analyze --cycles N` (with `--mean-stress`,
`--stress-ratio`, `--compression-stress-ratio`, `--fatigue-porosity-slope`)
and `--service-temperature` / `--moisture` / `--tg-dry` write it to
`porosity_durability_<Vp>.json` and hold the allowable porosity of
`--required-knockdown` at the same conditions; the app's Research tab has a
"Fatigue and environment" panel.

## Hygrothermal conditioning

{meth}`MaterialProperties.environment_knockdown
<porosity_fe.MaterialProperties.environment_knockdown>` implements the
Chamis (1983) matrix-property ratio, with the Springer rule of thumb for
the wet glass transition:

$$
KD_\text{env} = \min\!\left(1,\ \sqrt{\frac{T_g(M) - T}{T_g(M_\text{ref}) - T_\text{ref}}}\right),
\qquad
T_g(M) = T_{g,\text{dry}} - 25\,M ,
$$

with temperatures in °C and moisture $M$ in wt%. $T$ and $M$ come from
`environment={'T': ..., 'M': ...}` or from the material's `T_service` /
`M_service`. The factor is 1 at the material's reference condition, `T_ref`
(23 °C by default) and `M_ref` (0, dry). If $T$, $M$ or
$T_{g,\text{dry}}$ is unset, the factor is 1. When the service temperature
reaches $T_g(M)$, the factor is clamped to 0.01.

Tension is treated as fibre-dominated and always returns 1. Compression,
shear, ILSS and transverse tension get the full ratio. Compression is
included because fibre microbuckling depends on the matrix shear
stiffness; this is conservative for a fibre-failure mode.

**Against one set of hot tests.** Wen et al. (2023)[^wen] tested a unidirectional T700/TDE-85 epoxy
($T_{g,\text{dry}}$ = 187 °C) at 23, 70, 120 and 170 °C. Share of the strength at 23 °C kept, read from
their figures (about 1 % of the 23 °C value), beside the factor for dry coupons:

| | 70 °C | 120 °C | 170 °C |
|---|---|---|---|
| Factor | 0.84 | 0.64 | 0.32 |
| Interlaminar shear | 0.70 | 0.46 | 0.15 |
| Compression along the fibres | 0.39 | | |
| In-plane shear | 1.07 | 0.94 | 0.66 |
| Transverse tension | 0.98 | 0.87 | 0.84 |
| Tension along the fibres (factor 1) | 0.82 | 0.65 | 0.29 |

```{warning}
On this material the factor is **unsafe in interlaminar shear, in compression and, near
$T_g$, in tension along the fibres**: the coupons lost more than it says, already at 70 °C. It is
too severe in in-plane shear and transverse tension. One square root cannot describe these modes
together. This is one material with at least three coupons per condition and an unstated moisture
content, so it does not give a better law; use tests of your own laminate at temperature.
```

**Against one set of hot, wet tests, with voids.** Koushyar (2011)[^koushyar] tested short beams of IM7/977-2
dry at room temperature and, from the same panels, at 82 °C after 30 days at 71 °C and 85 % relative
humidity (datasets AO and AP). Three things can be read from them.

*Level.* Below 0.35 % voids the hot, wet coupons kept 0.65 of the strength. With the glass transition
of the panels, 172 °C dry, the factor is 0.78 without moisture, 0.66 with 1 % and 0.52 with 2 %, so it
gives what was measured at 1.1 %. The moisture the coupons took up is not reported. This does not
contradict the factor, and does not confirm it.

*Glass transition.* Five void-free panels were cured at 182 to 149 °C, and their glass transition fell with it:

| $T_{g,\text{dry}}$ | 175 °C | 172 °C | 150 °C | 137 °C | 94 °C |
|---|---|---|---|---|---|
| Kept hot and wet | 0.67 | 0.68 | 0.65 | 0.62 | 0.59 |
| Factor, no moisture | 0.78 | 0.78 | 0.73 | 0.69 | 0.41 |
| Factor, 1 % moisture | 0.67 | 0.66 | 0.58 | 0.51 | 0.01 |

The strength hardly followed the glass transition, where the factor drops steeply towards it. So for a resin
that is not fully cured the factor is far too severe near $T_g$. (The glass transition is that after the cure;
30 days at 71 °C may have cured those panels further.)

*Voids.* The package multiplies the factor by the knockdown of the voids. The porous coupons lost less to heat
and moisture than the void-free ones, so here that is on the safe side:

| Void content | Below 0.35 % | 0.5 to 1.5 % | 2 to 5 % | 5 to 12 % |
|---|---|---|---|---|
| Coupons, dry and hot, wet | 27 and 24 | 12 and 10 | 3 and 3 | 4 and 4 |
| Hot, wet over dry | 0.65 | 0.65 | 0.73 | 0.76 |

Beyond 2 % voids these are few coupons with a wide scatter. The fits the thesis prints, 6.7 % per 1 % voids dry and
5.9 % hot and wet, say the same.

Porosity was measured in the paper of Wen et al. too, but only on pieces of the broken coupons, so it says nothing
about what voids cost, and the paper is not in the validation database.

[^wen]: Wen, J., Wu, Y., Hou, X., Yan, M., Xiao, Y. (2023). Effect of high temperature on mechanical properties and porosity of carbon fiber/epoxy composites. Journal of Reinforced Plastics and Composites 42(19-20), 990-1005, doi:10.1177/07316844221143747. Figs. 3, 6, 9, 15 and 18.

[^koushyar]: Koushyar, H. (2011). Effects of variation in autoclave pressure, cure temperature, and vacuum-application time on the porosity and mechanical properties of a carbon/epoxy composite. M.S. thesis, Wichita State University. Fig. 10 (glass transition, values printed), Table 3 (cure temperatures), Table 4 (strengths of the panels) and Figs. 25 to 28.
