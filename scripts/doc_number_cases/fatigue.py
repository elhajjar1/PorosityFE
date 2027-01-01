"""Numbers of docs/theory/fatigue_environment.md."""

import dataclasses

from _strength import T800
from doc_numbers import Quote, case

from porosity_fe import FatigueModel

PAGE = 'docs/theory/fatigue_environment.md'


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
