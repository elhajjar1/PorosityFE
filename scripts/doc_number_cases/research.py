"""Numbers of docs/research.md and porosity_fe/methods/research.py."""

import dataclasses
import math

from _evidence import ANGLES, IM7, T800, solver
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    Calibration,
    build_empirical_pipeline,
    degraded_ply,
    fe_porosity_uncertainty,
    propagate_uncertainty,
)
from porosity_fe.fe.failure import degraded_interlaminar_strengths, empirical_strength_factor
from porosity_fe.fe.larc import kinking_strength, larc04_constants
from porosity_fe.homogenization import _degraded_composite_stiffness
from porosity_fe.reporting import disposition_loads

PAGE = 'docs/research.md'
LIST = 'porosity_fe/methods/research.py'
TENSION = {'resultants': (1, 0, 0)}


@case
def envelope_and_progressive_failure():
    """The snippets that load the IM7/8552 laminate of the page to failure."""
    fe = solver(IM7)
    yield Quote(PAGE, "envelope.axes['-Nx']['retention'] # compression, {} of the void-free",
                (fe.failure_envelope(('Nx', 'Ny')).axes['-Nx']['retention'],))
    path = fe.progressive_failure(**TENSION)
    yield Quote(PAGE, "path.first_ply_stress, path.ultimate_stress # {}, {} MPa path.retention "
                      "# {} of the void-free",
                (path.first_ply_stress, path.ultimate_stress, path.retention))
    density = fe.progressive_failure(matrix_cracking='density', **TENSION)
    yield Quote(PAGE, "the laminate of this page keeps {} of its ultimate load instead of {}",
                (density.retention, path.retention))


@case
def buckling():
    """The buckling snippet."""
    buckled = solver(IM7).buckling('compression')
    yield Quote(PAGE, "buckled.critical_strain, buckled.critical_stress # {}, {} MPa",
                (buckled.critical_strain, buckled.critical_stress))


@case
def voids_at_the_midplane():
    """Progressive failure of the T800 laminate with clustered voids."""
    clustered = solver(T800, distribution='clustered').progressive_failure(**TENSION)
    sound = solver(T800, 0.0).progressive_failure(**TENSION)
    yield Quote(PAGE, "the T800 laminate of the theory page keeps {} of its ultimate load and {} "
                      "of its first-ply load",
                (clustered.ultimate_stress / sound.ultimate_stress,
                 clustered.first_ply_stress / sound.first_ply_stress))


@case
def laws_and_factors():
    """What the empirical laws, the kinking model and the stiffness rules keep."""
    z_t = [empirical_strength_factor('sigma_3t', vp) for vp in (0.06, 0.05, 0.058, 0.005)]
    yield Quote(PAGE, "0.50 kept at 6.0 % voids against {} (Aratama et al. 2017), and 0.53 and "
                      "0.52 at 5.0 and 5.8 % against {} and {} (Patlolla",
                (z_t[0], z_t[1] / z_t[3], z_t[2] / z_t[3]))
    yield Quote(PAGE, "strength with one of its own, {}. No dataset",
                (Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION,))
    constants = larc04_constants(IM7)
    kinks = kinking_strength(
        constants, IM7.tau_12 * math.exp(-0.03 * Calibration.JUDD_WRIGHT_ALPHA_QI['shear']),
        IM7.G12 * degraded_ply(IM7, 0.03).retention['G12'])
    yield Quote(PAGE, "strength at 3 % voids, not {} %", (100 * (1 - kinks / IM7.sigma_1c),))
    ply = MATERIALS['T700_epoxy']

    def c33(rule, shape, vp, base):
        values = [_degraded_composite_stiffness(v, shape, ply, porosity_degradation=rule)[2, 2]
                  for v in (vp, base)]
        return values[0] / values[1]

    measured = [c33(rule, shape, vp, base) for shape, vp, base in (
        ((10, 1.9, 1), 0.071, 0.0), ((10, 3, 1), 0.065, 0.002))
        for rule in ('directional', 'long_voids')]
    yield Quote(PAGE, "where it gives {} and the default {} with the void shape of the CT scans, "
                      "and 0.56 to 0.63 at 6.5 %, where it gives {} and the default {}",
                tuple(measured))
    curved = dataclasses.replace(ply, sigma_3t=1.0, tau_13=1.0)
    old, _ = degraded_interlaminar_strengths(
        curved, (10, 1.9, 1), 0.06, porosity_degradation='directional',
        strength_degradation='stiffness')
    yield Quote(PAGE, "with the stiffness-based rule it keeps {} of the", (old,))
    yield Quote(LIST, "Together the two keep {} of the through-thickness strength", (old,))


@case
def empirical_options():
    """Layup scale, fatigue and the uncertainty band."""
    _, _, off_axis = build_empirical_pipeline(IM7, 0.03, ply_angles=[45, -45, -45, 45] * 2)
    yield Quote(PAGE, "solver.layup_scale['tension'] # {}", (off_axis.layup_scale['tension'],))
    wet = dataclasses.replace(IM7, T_g_dry=200.0)
    _, _, laws = build_empirical_pipeline(wet, 0.03, ply_angles=ANGLES)
    voids = laws.get_failure_load('ilss').knockdown
    yield Quote(PAGE, "get_failure_load('ilss', cycles=1e5).knockdown # {} for voids x {}",
                (voids, laws.get_failure_load('ilss', cycles=1e5).knockdown / voids))
    band = propagate_uncertainty(0.03, IM7, 'compression', vp_cov=0.1, coef_cov='studies',
                                 method='lhs', seed=0)['knockdown']['percentiles']
    yield Quote(PAGE, "band['knockdown']['percentiles'] # p5 {}, p50 {}, p95 {}",
                (band['p5'], band['p50'], band['p95']))
    known = propagate_uncertainty(0.03, 'T800_epoxy', 'compression', vp_cov=0.2, coef_cov=0.1,
                                  n_samples=2000, method='lhs', seed=0)
    share = {row['input']: 100 * row['share']
             for row in known['sensitivity']['knockdown']['ranking']}
    yield Quote(PAGE, "the void content and the coefficient cause {} and {} % of the scatter, and "
                      "2000 Latin-hypercube draws give the same",
                (share['Vp'], share['judd_wright_alpha']))


@case
def disposition():
    """The void contents at which each load reaches the last band."""
    _, _, laws = build_empirical_pipeline(T800, 0.03, ply_angles=ANGLES)

    def limit(mode, kept):
        """In percent; the NCR record reads the lowest of the three laws."""
        return 100 * min(laws.allowable_porosity(kept, mode, model=law).Vp
                         for law in ('judd_wright', 'power_law', 'linear'))

    modes = ('ilss', 'compression', 'transverse_tension', 'shear', 'tension')
    yield Quote(PAGE, "below which the path is repair or scrap, at {} % voids. Compression "
                      "follows at {} %, transverse tension at {} % and in-plane shear at {} %. "
                      "Tension comes last, at {} %", tuple(limit(mode, 0.8) for mode in modes))
    yield Quote(PAGE, "the short-beam strength falls to 90 % at {} % voids", (limit('ilss', 0.9),))
    # Without interlaminar shear it is compression that decides, at any void content.
    lowest = set()
    for tenth in range(1, 51):
        _, _, laws = build_empirical_pipeline(T800, tenth / 1000, ply_angles=ANGLES)
        table = {mode: {law: laws.get_failure_load(mode, model=law).knockdown
                        for law in ('judd_wright', 'power_law', 'linear')} for mode in modes}
        lowest.add(disposition_loads(table, tenth / 10, loads=modes[1:])['considered'][0]['load'])
    if lowest != {'compression'}:
        raise AssertionError(f"{PAGE}: without interlaminar shear {lowest} decide.")


@case(slow=True)
def random_maps():
    """30 random maps of the T800 coupon in compression."""
    study = fe_porosity_uncertainty(T800, 0.03, 'compression', cov=0.5, correlation_length=5.0,
                                    n_samples=30, seed=0, ply_angles=ANGLES)
    name = 'interior_first_ply_failure_load_factor'
    below = 100 * (1 - study.summary()['statistics'][name]['mean'] / study.nominal[name])
    yield Quote(PAGE, "30 random maps average {} % below evenly spread voids", (below,))
    yield Quote(LIST, "30 random maps give a compression load {} % below that of evenly", (below,))
