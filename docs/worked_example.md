# Worked example: from a process route to a strength

PorosityFE starts from a void content. This page follows seven laminates from the
way they were made, through their measured void content, to what the package says
about them, and sets that beside the strength that was measured. The package is too
severe on these laminates, which is as useful to know as a good match.

The laminates are those of Zhu et al. (2026)[^zhu]: unidirectional T300/epoxy, about
3 mm thick, of a thick prepreg (600 g/m²), a thin one (135 g/m²) or both, cured at
130 °C. Run it with `python examples/process_route.py`.

| Route | Voids | Strength kept by the law | Path the example bands suggest | Measured, over the 3:1 laminate | The law, over the 3:1 laminate |
|---|---|---|---|---|---|
| Autoclave, thick plies | 0.87 % | 0.917 | Use-As-Is with Engineering Evaluation | not measured | |
| Vacuum bag, 3 thin : 1 thick | 1.53 % | 0.858 | Engineering Evaluation / Repair | 1.000 | 1.000 |
| Vacuum bag, 4 thin : 1 thick | 3.36 % | 0.715 | Repair or Scrap | 0.950 | 0.833 |
| Vacuum bag, thin plies | 4.23 % | 0.655 | Repair or Scrap | 0.943 | 0.763 |
| Vacuum bag, 2 thin : 1 thick | 5.02 % | 0.605 | Repair or Scrap | 0.880 | 0.705 |
| Vacuum bag, thick plies | 5.47 % | 0.579 | Repair or Scrap | 0.882 | 0.674 |
| Vacuum bag, thick plies not rolled | 14.69 % | 0.230 | Repair or Scrap | not measured | |

The strength is that of the short beam (ASTM D2344), and the law is Judd-Wright with
the coefficient for interlaminar shear, 10.

**What it shows.** The void content does order the measured strengths, to within the
two that are level. But from 1.5 to 5.5 % voids the laminates lost 12 % where the law
takes 33 %. Fitted to these five, the coefficient is 3.3 (95 % interval 1.5 to 5.2).
Fifteen of the seventeen sets of interlaminar shear tests in the validation database
support a higher one. The two that do not are a fabric cured under a vacuum bag alone
(Bender et al. 2020, 2.3) and coupons tested hot and wet (Koushyar et al. 2011, 2.5)
([What each study supports](theory/empirical.md#what-each-study-supports)).

**What it does not show.** That the law is wrong by that much for one laminate. Each
point is a different mix of plies, there is no void-free or autoclave strength to
compare with, and the paper does not say where on the panel the coupons were cut. That
is why these strengths are not in the validation database.

**What to do with it.**

- For a laminate you can test, fit the coefficient to your own coupons
  ({func}`~porosity_fe.fit_knockdown`). For these it would have changed the answer.
- For one you cannot, put the scatter between studies on the coefficient
  (`coef_cov='studies'`, {doc}`theory/uncertainty`).
- The disposition path comes from illustrative bands. Your drawing or process
  specification decides ({class}`~porosity_fe.reporting.DispositionPolicy`).

**The void content is itself uncertain.** Three panels were made for each route and one
section was measured at each of seven places. At one place, panels made alike differ by
6 to 14 % of the void content (coefficient of variation), and along a panel it varies by
5 to 13 %, highest in the middle. The 10 % that `--uq` assumes for the void content is of
that size.

[^zhu]: Zhu, D., Chen, H., Man, J., Yue, G. (2026). Analysis of the mechanism of void
    formation in vacuum-bag-only process of high areal weight carbon fiber
    unidirectional prepregs. Materials Research Express 13, 215312,
    doi:10.1088/2053-1591/aec4a7. Void contents: Tables 3 to 5, the mean of the seven
    places; strengths: Fig. 14. CC BY 4.0.
