"""Numbers of docs/theory/fatigue_environment.md."""

import dataclasses

import numpy as np
from _strength import T800
from doc_numbers import Quote, case

from porosity_fe import FatigueModel
from validation.validate_all import run_all_datasets

PAGE = 'docs/theory/fatigue_environment.md'
RESEARCH = 'docs/research.md'


@case
def slopes():
    """Slope of the fatigue factor per decade, by mode."""
    model = FatigueModel()
    slope = {mode: 1.0 - model.knockdown_factor(mode, 10.0)
             for mode in ('tension', 'compression', 'transverse_tension', 'shear', 'ilss')}
    for modes in (('tension', 'compression', 'transverse_tension'), ('shear', 'ilss')):
        assert max(slope[m] for m in modes) - min(slope[m] for m in modes) < 1e-12
        yield Quote(PAGE, '| ' + ', '.join(f'`{m}`' for m in modes) + ' | {} |',
                    (slope[modes[0]],))


@case
def hot_dry_factor():
    """Hygrothermal factor at the temperatures of Wen et al. (2023)."""
    ply = dataclasses.replace(T800, T_g_dry=187.0)
    yield Quote(PAGE, '| Factor | {} | {} | {} |',
                [ply.environment_knockdown('ilss', T=T, M=0.0) for T in (70.0, 120.0, 170.0)])


@case
def hot_wet_short_beams():
    """The factor beside the dry and the hot, wet short beams of Koushyar (2011)."""
    def factor(T_g, M):
        ply = dataclasses.replace(T800, T_g_dry=T_g)
        return ply.environment_knockdown('ilss', T=82.0, M=M)

    levels = [factor(172.12, M) for M in (0.0, 1.0, 2.0)]
    yield Quote(PAGE, 'the factor is {} without moisture, {} with 1 % and {} with 2 %', levels)
    yield Quote(RESEARCH, 'The factor gives {} without moisture and {} with 1 %', levels[:2])
    # The glass transition of the five cure temperatures (Fig. 10 of the thesis).
    T_g = (175.0, 172.12, 150.16, 136.59, 94.04)
    for label, M in (('no moisture', 0.0), ('1 % moisture', 1.0)):
        yield Quote(PAGE, f'| Factor, {label} | ' + ' | '.join(['{}'] * 5) + ' |',
                    [factor(t, M) for t in T_g])
    yield Quote(RESEARCH, 'far too severe: {} even without moisture', (factor(T_g[-1], 0.0),))

    results = run_all_datasets()
    dry, wet = (results[f'koushyar_2011_{name}']['ilss'] for name in ('rtd', 'hw'))
    base = 58.57 / 89.85                # MPa, the coupons below 0.35 % voids
    yield Quote(PAGE, 'the hot, wet coupons kept {} of the strength', (base,))

    def mean(entry, low, high):
        vp, kept = np.asarray(entry['vp_pcts']), np.asarray(entry['experimental'])
        return kept[(vp > low) & (vp < high)].mean()

    yield Quote(PAGE, '| Hot, wet over dry | {} | {} | {} | {} |',
                (base, *(base * mean(wet, *r) / mean(dry, *r)
                         for r in ((0.4, 1.5), (1.9, 5.0), (5.0, 12.0)))))
