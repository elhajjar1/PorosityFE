"""Numbers of docs/theory/fe.md that depend on the porous model.

The void-free benchmarks of the page move with no default and are left to the tests.
"""

import dataclasses
import math

import numpy as np
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    FlexureGeometry,
    PorosityField,
    compute_degraded_clt_flexural_modulus,
    linear_buckling,
    rotate_stiffness_3d,
    short_beam_shear,
)
from porosity_fe.fe.flexure import transverse_shear_stiffness
from porosity_fe.homogenization import _degraded_composite_stiffness

PAGE = 'docs/theory/fe.md'
T800 = MATERIALS['T800_epoxy']
#: The page's four production cases: label in its table, average, field options.
PRODUCTION = (('uniform $V_p = 0.03$', 0.03, {}),
              ('uniform $V_p = 0.06$', 0.06, {}),
              ('midplane clustered 0.03', 0.03, {'distribution': 'clustered'}),
              ('interface penny 0.03', 0.03, {'distribution': 'interface', 'void_shape': 'penny'}))
CLUSTERED = PRODUCTION[2]


def _span(changes):
    """Smallest and largest of some relative changes, in per cent."""
    return 100 * min(changes), 100 * max(changes)


@case
def flexural_theory():
    """What 5 % voids cost the transverse shear stiffness of the QI beam."""
    quarter = [0, 90, 45, -45, -45, 45, 90, 0]
    edges = np.linspace(0.0, T800.n_plies * T800.t_ply, T800.n_plies + 1)

    def shear_stiffness(Vp):
        C = _degraded_composite_stiffness(Vp, None, T800)
        return transverse_shear_stiffness(
            np.array([rotate_stiffness_3d(C, math.radians(a)) for a in quarter * 3]), edges)

    yield Quote(PAGE, '($K_s$ drops about {} % at $V_p = 0.05$)',
                (100 * (1 - shear_stiffness(0.05) / shear_stiffness(0.0)),))


@case(slow=True)
def flexure():
    """The flexure table with 5 % voids, the interior indices and the coarsest study level."""
    quasi_isotropic = [0, 90, 45, -45, -45, 45, 90, 0] * 3

    def solve(Vp, angles, load, **config):
        voids = PorosityField(T800, Vp, **config)
        mesh = CompositeMesh.for_flexure(voids, T800, ply_angles=angles)
        solver = FESolver(mesh, T800, voids, ply_angles=angles)
        return [solver.solve(mode, applied_load=load) for mode in ('flexure_3pt', 'flexure_4pt')]

    for label, angles in (('UD', [0] * 24), ('QI', quasi_isotropic)):
        theory, porous_theory = (compute_degraded_clt_flexural_modulus(T800, angles, Vp)['Ef_x']
                                 for Vp in (0.0, 0.05))
        sound = solve(0.0, angles, -100.0)[0]
        three, four = solve(0.05, angles, -100.0)
        yield Quote(PAGE, f'| {label} | 0.05 | {{}} | {{}} | {{}} | {{}} | {{}} |',
                    (three.effective_modulus / porous_theory, four.effective_modulus / porous_theory,
                     three.knockdown, three.effective_modulus / sound.effective_modulus,
                     porous_theory / theory))
    three, four = solve(0.03, 'QI', -100.0)
    yield Quote(PAGE, 'creeps up by 0.2 to 1.1 % per level: {},', (three.interior_max_failure_index,))
    yield Quote(PAGE, r'(all $\times 24$), and {},', (four.interior_max_failure_index,))
    three, four = solve(CLUSTERED[1], 'QI', -10.0, **CLUSTERED[2])
    for name, result in (('3-point', three), ('4-point', four)):
        rest = {'3-point': ('64,872 | 64,839', '12.088 | 12.141', '56.66 | 56.43'),
                '4-point': ('64,849 | 64,818', '6.176 | 6.190', '110.50 | 110.35')}[name]
        yield Quote(PAGE, f'| {name} flexural modulus (MPa) | {{}} | {rest[0]} |',
                    (result.effective_modulus,))
        yield Quote(PAGE, f'| {name} interior maximum failure index ($10^{{-3}}$) | {{}} | '
                          f'{rest[1]} |', (1e3 * result.interior_max_failure_index,))
        yield Quote(PAGE, f'| {name} interior first-ply-failure load factor | {{}} | {rest[2]} |',
                    (result.interior_first_ply_failure_load_factor,))


@case(slow=True)
def short_beam():
    """The D2344 specimen: the four cases, the element formulations and the loading band."""
    def solve(Vp, config, formulation='hex8i', **specimen):
        voids = PorosityField(T800, Vp, **config)
        mesh = CompositeMesh.for_ilss(voids, T800, **specimen)
        result = FESolver(mesh, T800, voids, formulation=formulation).solve('ilss',
                                                                            applied_load=-10.0)
        return result, short_beam_shear(result, mesh)

    sound, beam = solve(0.0, {})
    yield Quote(PAGE, '| no voids | 1 | {} ({}) | {} |',
                (sound.first_ply_failure_load_factor, sound.interior_first_ply_failure_load_factor,
                 beam.interior_apparent_strength))
    changes = {'knockdown': [], 'tau_13': [], 'domain': [], 'interior': []}
    middle = {}
    for label, Vp, config in PRODUCTION:
        result, beam = solve(Vp, config)
        yield Quote(PAGE, f'| {label} | {{}} | {{}} ({{}}) | {{}} |',
                    (result.knockdown, result.first_ply_failure_load_factor,
                     result.interior_first_ply_failure_load_factor,
                     beam.interior_apparent_strength))
        middle[label] = abs(beam.midplane_shear / beam.apparent_shear)
        plain = solve(Vp, config, 'hex8')[0]
        changes['knockdown'].append(result.knockdown - plain.knockdown)
        changes['tau_13'].append(1 - np.abs(result.stress_local[..., 4]).max()
                                 / np.abs(plain.stress_local[..., 4]).max())
        changes['domain'].append(result.first_ply_failure_load_factor
                                 / plain.first_ply_failure_load_factor - 1)
        changes['interior'].append(result.interior_first_ply_failure_load_factor
                                   / plain.interior_first_ply_failure_load_factor - 1)
        if label == CLUSTERED[0]:
            yield Quote(PAGE, '| knockdown | {} | 0.92431 | 0.92492 |', (result.knockdown,))
            yield Quote(PAGE, '| interior maximum failure index ($10^{-3}$) | {} | 1.531 | 1.598 |',
                        (1e3 * result.interior_max_failure_index,))
            yield Quote(PAGE, '| interior first-ply-failure load factor | {} | 273.3 | 273.3 |',
                        (result.interior_first_ply_failure_load_factor,))
        if label == PRODUCTION[0][0]:
            yield Quote(PAGE, 'the mesh ({}, 327 and 316',
                        (result.interior_first_ply_failure_load_factor,))
        if Vp == 0.06:
            wide = result.knockdown
    yield Quote(PAGE, 'ILSS knockdown moves by ${}$ to ${}$', (min(changes['knockdown']),
                                                              max(changes['knockdown'])))
    yield Quote(PAGE, r'peak $\lvert\tau_{13}\rvert$ drops by {} to {} %', _span(changes['tau_13']))
    yield Quote(PAGE, 'interior first-ply-failure load factor rises by {} to {} %',
                _span(changes['interior']))
    yield Quote(PAGE, 'the domain one changes by ${}$ to ${}$ %', _span(changes['domain']))
    yield Quote(PAGE, 'moves it a little ({} at uniform $V_p = 0.06$, {} for midplane clustering',
                (middle[PRODUCTION[1][0]], middle[CLUSTERED[0]]))
    yield Quote(PAGE, '$w = 0$, 0.77 and 2.2 mm give knockdowns of {}, {} and {}',
                (solve(0.06, {}, load_width=0.0)[0].knockdown, wide,
                 solve(0.06, {}, load_width=2.2)[0].knockdown))
    # The production coupon with the supports on its nearest node lines.
    voids = PorosityField(T800, 0.06)
    coupon = CompositeMesh(voids, T800, nx=30, ny=10, nz=T800.n_plies)
    dx = coupon.L_x / 30
    coupon.ilss_geometry = FlexureGeometry(support_x=(10 * dx, 21 * dx), load_span=5.5 * dx,
                                           load_width=0.771)
    snapped = FESolver(coupon, T800, voids).solve('ilss').knockdown
    yield Quote(PAGE, 'make the span ${}h$ and the knockdown at uniform $V_p = 0.06$ {} instead of '
                      '{} ({} % of the stiffness loss)',
                (11 * dx / coupon.L_z, snapped, wide, 100 * (snapped - wide) / (1 - wide)))


@case(slow=True)
def compression_coupon():
    """The production coupon: element formulations and the coarsest level of the study."""
    result = {}
    for layers in (12, 24):
        changes = []
        for label, Vp, config in PRODUCTION:
            voids = PorosityField(T800, Vp, **config)
            mesh = CompositeMesh(voids, T800, nx=30, ny=10, nz=layers)
            for formulation in ('hex8i', 'hex8'):
                result[formulation, label, layers] = FESolver(
                    mesh, T800, voids, formulation=formulation).solve('compression')
            changes.append(result['hex8i', label, layers].max_failure_index
                           / result['hex8', label, layers].max_failure_index - 1)
        result['changes', layers] = _span(changes)[::-1]
    yield Quote(PAGE, '| compression maximum failure index | ${}$ to ${}$ % | ${}$ to ${}$ % |',
                (*result['changes', 12], *result['changes', 24]))
    coarse, fine = (result['hex8i', CLUSTERED[0], layers] for layers in (12, 24))
    yield Quote(PAGE, '| compression knockdown | {} | {} | 0.96812 |',
                (coarse.knockdown, fine.knockdown))
    yield Quote(PAGE, '| compression interior maximum failure index | {} | {} | 1.737 (1.717) |',
                (coarse.interior_max_failure_index, fine.interior_max_failure_index))
    yield Quote(PAGE, '| compression maximum failure index | {} | {} | 3.59 (mesh-dependent) |',
                (coarse.max_failure_index, fine.max_failure_index))
    for row, value in (
            ('| knockdown | {} | 0.96814 | 0.96812 |', fine.knockdown),
            ('| effective modulus (MPa) | {} | 59,279 | 59,253 |', fine.effective_modulus),
            ('| maximum failure index | {} | 3.112 | 3.587 |', fine.max_failure_index),
            ('| interior maximum failure index | {} | 1.755 | 1.737 |',
             fine.interior_max_failure_index),
            ('| first-ply-failure load factor | {} | 0.552 | 0.486 |',
             fine.first_ply_failure_load_factor),
            ('| interior first-ply-failure load factor | {} | 0.688 | 0.693 |',
             fine.interior_first_ply_failure_load_factor)):
        yield Quote(PAGE, row, (value,))


@case(slow=True)
def in_plane_loads():
    """First-ply failure under combined loads, and with a residual stress."""
    def response(material, Vp, angles, delta_T=None, **config):
        options = {'strength_degradation': config.pop('strength_degradation')} if (
            'strength_degradation' in config) else {}
        voids = PorosityField(material, Vp, **config)
        mesh = CompositeMesh(voids, material, nx=30, ny=10, nz=8, ply_angles=angles)
        return FESolver(mesh, material, voids, ply_angles=angles, **options).in_plane(
            delta_T=delta_T)

    def load(state, resultants, **options):
        return state.results(resultants=resultants, **options
                             ).interior_first_ply_failure_load_factor

    t800 = dataclasses.replace(T800, n_plies=8)
    angles = [0, 45, -45, 90, 90, -45, 45, 0]
    directions = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    sound = response(t800, 0.0, angles)
    for label, config in (
            ("Uniform, `strength_degradation='stiffness'`", {'strength_degradation': 'stiffness'}),
            ('Uniform', {}),
            ('Clustered at the midplane', {'distribution': 'clustered'})):
        porous = response(t800, 0.03, angles, **config)
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} |',
                    tuple(load(porous, d) / load(sound, d) for d in directions))

    as4 = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=8)
    residual = []
    for label, delta_T in (('Load alone', None), ('With the residual stress', -125.0)):
        states = [response(as4, Vp, angles, delta_T) for Vp in (0.0, 0.03)]
        loads = [load(s, directions[0], failure_criterion='max_stress') for s in states]
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} |', (*loads, loads[1] / loads[0]))
        if delta_T is not None:
            residual = [np.abs(s.results(resultants=(1e-9, 0.0, 0.0)).stress_local[..., 1]).max()
                        for s in states]
    yield Quote(PAGE, 'across the fibres is {} MPa without voids and {} MPa with them',
                tuple(residual))


@case(slow=True)
def buckling():
    """Buckling load of the cross-ply strip by where 4 % voids sit."""
    material = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=8)
    angles = [0, 90, 0, 90, 90, 0, 90, 0]

    def solve(Vp, **config):
        voids = PorosityField(material, Vp, **config)
        mesh = CompositeMesh(voids, material, nx=40, ny=4, nz=8, ply_angles=angles)
        return linear_buckling(FESolver(mesh, material, voids, ply_angles=angles))

    sound = solve(0.0)
    yield Quote(PAGE, 'the critical load keeps {} % of the void-free value with the voids clustered '
                      'at the surfaces, {} % with uniform voids and {} % with them at the mid-plane',
                tuple(100 * solve(0.04, **config).knockdown(sound) for config in (
                    {'distribution': 'clustered', 'cluster_location': 'surface'}, {},
                    {'distribution': 'clustered', 'cluster_location': 'midplane'})))


@case(slow=True)
def thermal_mesh_study():
    """Residual failure index of the AS4 laminate on the coarsest mesh of the study."""
    material = MATERIALS['AS4_3501_6_epoxy']
    index = []
    for Vp, config in ((CLUSTERED[1], CLUSTERED[2]), (0.0, {})):
        voids = PorosityField(material, Vp, **config)
        mesh = CompositeMesh(voids, material, nx=30, ny=10, nz=material.n_plies)
        result = FESolver(mesh, material, voids).solve('thermal', delta_T=-157.0)
        index.append((result.max_failure_index, result.interior_max_failure_index))
    yield Quote(PAGE, 'at the free edges ({}, 1.07, 1.11: mesh-dependent)', (index[0][0],))
    yield Quote(PAGE, 'per level ({}, 1.018, 1.010:', (index[0][1],))
    yield Quote(PAGE, 'without voids it is {} and {} on the coarsest mesh', index[1])
