"""Numbers of docs/theory/failure.md."""

import dataclasses
import math

import numpy as np
from _strength import PLY, QI, T800, load_kept, path_loads, solver
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PlyDiscount,
    PorosityField,
    degraded_ply,
    delamination_onset,
    in_situ_stack,
    in_situ_strengths,
)
from porosity_fe.fe import failure, larc, ply_cracking

PAGE = 'docs/theory/failure.md'
#: Resultants of the gripped paths: tension, compression, shear.
TENSION, COMPRESSION, SHEAR = (1, 0, 0), (-1, 0, 0), (0, 0, 1)
PRESETS = {'T800/epoxy': 'T800_epoxy', 'IM7/8552': 'IM7_8552_epoxy',
                'AS4/3501-6': 'AS4_3501_6_epoxy', 'Glass/epoxy': 'glass_epoxy'}
#: Shear non-linearity of IM7/8552, MPa^-3.
BETA = 2.98e-8
IM7 = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=8, t_ply=0.125)


# ----------------------------------------------------------------------
# Degraded strengths
# ----------------------------------------------------------------------
@case
def strengths_kept():
    """Share of each ply strength kept at 3 % voids, by strength rule."""
    kept = {name: failure.empirical_strength_factor(name, 0.03)
            for name in failure.EMPIRICAL_STRENGTH_MODES}
    rm, rf = failure._strength_ratios(T800, (1.0, 1.0, 1.0), 0.03)

    def alpha(name):
        return -math.log(kept[name]) / 0.03
    for label, field, heuristic in (
            ('$X_t$ | tension', 'sigma_1t', rf), ('$X_c$ | compression', 'sigma_1c', rf),
            ('$Y_t$ | transverse tension', 'sigma_2t', rm),
            ('$Z_t$ | interlaminar tension', 'sigma_3t', rm),
            ('$S_{12}$, $Y_c$ | in-plane shear', 'tau_12', rm),
            ('$S_{23}$, $S_{13}$ | interlaminar shear', 'tau_ilss', rm)):
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} |',
                    (alpha(field), kept[field], heuristic))
    assert kept['sigma_2c'] == kept['tau_12'] and kept['tau_13'] == kept['tau_ilss']
    yield Quote(PAGE, r'all with $\alpha = {}$', (alpha('sigma_3t'),))
    yield Quote(PAGE, 'takes the transverse-tension coefficient ({}), while the laminate\'s '
                'ultimate strength follows the tension one ({})',
                (alpha('sigma_2t'), alpha('sigma_1t')))


@case
def directional_strengths():
    """Interlaminar strengths of the directional option with the stiffness heuristic."""
    ply = dataclasses.replace(T800, sigma_3t=T800.sigma_2t, tau_13=T800.tau_12)

    def ratios(shape, mapping):
        options = {'porosity_degradation': mapping, 'strength_degradation': 'stiffness'}
        Yt, S23 = (failure.degraded_strengths(ply, shape, 0.03, **options)[i] for i in (2, 5))
        Zt, S13 = failure.degraded_interlaminar_strengths(ply, shape, 0.03, **options)
        return Yt / ply.sigma_2t, Zt / ply.sigma_3t, S13 / ply.tau_13, S23 / ply.tau_ilss
    penny, cylinder, sphere = (3.0, 3.0, 0.3), (3.0, 1.0, 1.0), (1.0, 1.0, 1.0)
    for label, shape, mapping in (('penny, any other mapping', penny, 'isotropic'),
                                  ('penny, directional', penny, 'directional'),
                                  ('cylinder $(3, 1, 1)$, directional', cylinder, 'directional'),
                                  ('sphere, either', sphere, 'directional')):
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} | {{}} |', ratios(shape, mapping))
    matrix = T800.get_isotropic_matrix_stiffness()
    porous = failure._mt_effective_stiffness(matrix, 0.03, sphere, T800.matrix_poisson)
    yield Quote(PAGE, 'would ({} against $r_m = {}$ at $V_p = 0.03$)',
                (math.sqrt(porous[4, 4] / matrix[4, 4]), ratios(sphere, 'isotropic')[0]))


@case
def stiffness_heuristic():
    """Ratios of the stiffness heuristic at 10 % voids."""
    # The laminate of Olivier et al. 1995 as the validation models it.
    material = dataclasses.replace(MATERIALS['T700_epoxy'], fiber_volume_fraction=0.63)
    rm, rf = failure._strength_ratios(material, None, 0.10)
    yield Quote(PAGE, 'at 10 % voids, $r_f$ is {} where the coupons have lost', (rf,))
    yield Quote(PAGE, 'and $r_m$ is {}, which leaves the short beam', (rm,))


@case(slow=True)
def coupon_by_rule():
    """First-ply-failure load of the quasi-isotropic coupon at 3 % voids, by strength rule."""
    for loading in ('compression', 'tension', 'shear'):
        for distribution, label in (('uniform', 'uniform'),
                                    ('clustered', 'clustered at the midplane')):
            if (loading, distribution) == ('shear', 'clustered'):
                continue
            yield Quote(PAGE, f'| {loading.capitalize()}, {label} | {{}} | {{}} |', tuple(
                load_kept(loading, distribution, strength=rule)
                for rule in ('stiffness', 'empirical')))
    even, interface, midplane = (load_kept('compression', d)
                                 for d in ('uniform', 'interface', 'clustered'))
    yield Quote(PAGE, 'at 3 % keeps {} of its pristine first-ply-failure load, where the '
                'empirical solver gives {}',
                (even, failure.empirical_strength_factor('sigma_1c', 0.03)))
    yield Quote(PAGE, 'where the voids are: {} with them clustered at the midplane', (midplane,))
    yield Quote(PAGE, 'the coupon keeps {} on the default mesh', (interface,))


@case
def void_content_of_the_ply():
    """Void content and strength of the element and ply rules, by element layers per ply."""
    ply = dataclasses.replace(T800, n_plies=16)
    field = PorosityField(ply, 0.03, distribution='interface')
    for layers in (1, 4, 8, 16):
        mesh = CompositeMesh(field, ply, nx=1, ny=1, nz=16 * layers, ply_angles='QI')
        element = mesh.porosity[mesh.elements].mean(axis=1).max()
        whole = failure.ply_porosity(mesh).max()
        shear = [failure.empirical_strength_factor('tau_ilss', v) for v in (element, whole)]
        yield Quote(PAGE, f'| {layers} | {{}} % | {{}} | {{}} % | {{}} |',
                    (100 * element, shear[0], 100 * whole, shear[1]))
    z = np.linspace(0.0, 16 * ply.t_ply, 20_001)
    yield Quote(PAGE, "the profile's peak at the interface, {} %",
                (100 * float(np.max(field._distributed(0.0, 0.0, z))),))
    gains = {}
    for layers in (4, 16):
        found = []
        for angles in ('QI', 'UD', [0] * 4 + [90] * 8 + [0] * 4):
            loads = []
            for rule in ('element', 'ply'):
                envelope = solver(ply, 0.03, angles, (1, 1, 16 * layers),
                                  {'strength_porosity': rule}, distribution='interface'
                                  ).in_plane().failure_envelope(('Nx', 'Ny'))
                loads.append([envelope.axes[a]['load'] for a in ('+Nx', '-Nx')])
            found += [100 * (b / a - 1) for a, b in zip(*loads, strict=True)]
        gains[layers] = min(found), max(found)
    yield Quote(PAGE, 'with gripped edges, is {} to {} % higher with the ply rule on four '
                'layers and {} to {} % higher on sixteen', (*gains[4], *gains[16]))


@case(slow=True)
def directional_short_beam():
    """Load factors of the short beam with penny voids and the directional option."""
    field = PorosityField(T800, 0.03, void_shape='penny')
    mesh = CompositeMesh.for_ilss(field, T800)
    first, onset = [], []
    for mapping in ('isotropic', 'directional'):
        result = FESolver(mesh, T800, field, porosity_degradation=mapping,
                          strength_degradation='stiffness',
                          failure_criterion='hashin').solve('ilss')
        first.append(result.first_ply_failure_load_factor)
        onset.append(delamination_onset(result, mesh, T800).onset_load_factor)
    yield Quote(PAGE, "factor drops {} % against `'isotropic'` ({} to {}) and the Brewer-Lagace "
                "onset factor from {} to {}",
                (100 * (1 - first[1] / first[0]), *first, *onset))


# ----------------------------------------------------------------------
# LaRC04 and in-situ strengths
# ----------------------------------------------------------------------
def _kinking(material):
    """``(constants, porous shear strength, porous G12, share of X_c kept)`` at 3 % voids."""
    constants = larc.larc04_constants(material)
    S = material.tau_12 * failure.empirical_strength_factor('tau_12', 0.03)
    G = material.G12 * degraded_ply(material, 0.03).retention['G12']
    return constants, S, G, larc.kinking_strength(constants, S, G) / material.sigma_1c


@case
def kinking():
    """Compressive strength LaRC04 predicts at 3 % voids, by material."""
    for label, name in PRESETS.items():
        material = MATERIALS[name]
        constants, _, G, kept = _kinking(material)
        yield Quote(PAGE, f'| {label} | {{}}° | {{}} | {{}} | {{}} |',
                    (math.degrees(constants.phi_0), G / material.G12, kept,
                     -math.log(kept) / 0.03))
    yield Quote(PAGE, 'Most of the loss comes from $S_{12}$ ({} kept)',
                (failure.empirical_strength_factor('tau_12', 0.03),))
    yield Quote(PAGE, 'is {}, which keeps {}. Over the four compression datasets',
                (-math.log(failure.empirical_strength_factor('sigma_1c', 0.03)) / 0.03,
                 failure.empirical_strength_factor('sigma_1c', 0.03)))


@case
def kinking_with_a_curved_shear_law():
    """The same of IM7/8552 with a cubic term in the shear strain."""
    constants, S, G, linear = _kinking(IM7)
    tau = np.linspace(1e-3, 300.0, 60_001)

    def strength(phi_0, G12, beta, S12):
        # Failure of the matrix (eq. 88) or no equilibrium (eq. 97), whichever is first.
        phi = phi_0 + tau / G12 + beta * tau ** 3
        t, phi = tau[phi < 0.7], phi[phi < 0.7]
        load = 2.0 * t / np.sin(2.0 * phi)
        failed = load * (np.sin(phi) * np.cos(phi)
                         - constants.eta_L * np.sin(phi) ** 2) >= S12
        first = int(np.argmax(failed)) if failed.any() else t.size
        return load[min(first, int(np.argmax(load)))]
    lo, hi = 1e-6, 0.2                  # phi_0 at which the pristine ply kinks at its X_c
    for _ in range(40):
        middle = 0.5 * (lo + hi)
        lo, hi = (middle, hi) if strength(middle, IM7.G12, BETA, IM7.tau_12) > IM7.sigma_1c \
            else (lo, middle)
    for label, beta in (
            ('It shrinks with the shear strength: the same extra strain at failure',
             BETA * (IM7.tau_12 / S) ** 3),
            ('The stress in it rises as the stiffness falls', BETA * (IM7.G12 / G) ** 3),
            ('Nothing', BETA)):
        kept = strength(lo, G, beta, S) / IM7.sigma_1c
        yield Quote(PAGE, f'| {label} | {{}} | {{}} |', (kept, -math.log(kept) / 0.03))
    yield Quote(PAGE, 'The linear law gives the first row, {}, and does so', (linear,))


@case
def in_situ():
    """First-ply and ultimate loads with in-situ strengths, IM7/8552 at 3 % voids."""
    def loads(material, resultants, **options):
        porous, pristine = (solver(material, Vp, QI, (1, 1, 8)).progressive_failure(
            resultants=resultants, reference=False, **options) for Vp in (0.03, 0.0))
        return path_loads(porous, pristine)
    both = in_situ_stack(IM7, QI, shear_nonlinearity=BETA)
    materials = (IM7, in_situ_stack(IM7, QI), both)
    for label, resultants in (('Tension', TENSION), ('Compression', COMPRESSION),
                              ('Shear', SHEAR)):
        rows = [loads(material, resultants) for material in materials]
        yield Quote(PAGE, f'| {label} | ' + ' | '.join(['{} ({})'] * 6) + ' |',
                    tuple(v for r in rows for v in r[:2]) + tuple(v for r in rows for v in r[2:]),
                    section='**What they change.** IM7/8552')
    kinked = [loads(material, COMPRESSION, failure_criterion='larc04')[2]
              for material in (both, IM7)]
    yield Quote(PAGE, 'a ply kinks above its $X_c$: {} MPa instead of {} for', kinked)


@case
def in_situ_check():
    """In-situ strengths of the paper's IM7/8552 ply."""
    ply = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], E11=171420.0, E22=9080.0,
                              G12=5290.0, nu12=0.32, sigma_2t=62.3, tau_12=92.3,
                              G_Ic=0.2774, G_IIc=0.7879)
    held, face = (in_situ_strengths(ply, 0.125, place, shear_nonlinearity=BETA)
                  for place in ('embedded', 'surface'))
    yield Quote(PAGE, 'Table 4: {}, {}, {} and {} MPa', (held[0], face[0], held[1], face[1]))
    yield Quote(PAGE, 'for IM7/8552 where the measured $\\beta$ gives {}', (held[1],))


# ----------------------------------------------------------------------
# Progressive failure
# ----------------------------------------------------------------------
@case
def ultimate_loads():
    """First-ply and ultimate loads of gripped laminates at 3 % voids."""
    def loads(angles, resultants, **field):
        porous = solver(PLY, 0.03, angles, (1, 1, 8), **field)
        pristine = solver(PLY, 0.0, angles, (1, 1, 8))
        return path_loads(*(s.progressive_failure(resultants=resultants, reference=False)
                            for s in (porous, pristine)))
    section = '**What the numbers say.** T800/epoxy'
    for label, angles, resultants in (
            ('$[0/45/-45/90]_s$, tension', QI, TENSION),
            ('$[0/45/-45/90]_s$, compression', QI, COMPRESSION),
            ('$[0/45/-45/90]_s$, shear', QI, SHEAR),
            ('$[0/90]_{2s}$, tension', [0, 90, 0, 90, 90, 0, 90, 0], TENSION),
            ('$[45/-45]_{2s}$, tension', [45, -45, 45, -45, -45, 45, -45, 45], TENSION)):
        yield Quote(PAGE, f'| {label} | {{}} ({{}}) | {{}} ({{}}) |',
                    loads(angles, resultants), section=section)
    qi = loads(QI, TENSION)
    yield Quote(PAGE, "r.first_ply_stress, r.ultimate_stress # {}, {} MPa", (qi[0], qi[2]))
    yield Quote(PAGE, "r.retention # {} of the pristine laminate's", (qi[3],))
    stress, hashin = (solver(PLY, 0.03, QI, (1, 1, 8)).progressive_failure(
        resultants=(1, 0, 0.4), reference=False, failure_criterion=criterion).ultimate_stress
        for criterion in ('max_stress', 'hashin'))
    yield Quote(PAGE, 'its ultimate load is {} % below maximum stress',
                (100 * (1 - hashin / stress),))
    _, first, _, ultimate = loads(QI, TENSION, distribution='clustered')
    yield Quote(PAGE, "cracks at {} of the pristine laminate's load, but the ultimate load "
                'keeps {}', (first, ultimate))


@case(slow=True)
def cracked_plies():
    """Ultimate tension by the stiffness a cracked ply keeps, gripped and on the coupon."""
    def ultimate(kept, coupon):
        options = {'matrix_cracking': 'density'} if kept is None else \
            {'discount': PlyDiscount(matrix=kept)}
        load = {'loading': 'tension'} if coupon else {'resultants': TENSION}
        res = (8, 4, 8) if coupon else (1, 1, 8)
        porous, pristine = (solver(PLY, Vp, QI, res).progressive_failure(
            reference=False, **load, **options).ultimate_stress for Vp in (0.03, 0.0))
        return porous, porous / pristine
    rows = {kept: (*ultimate(kept, False), *ultimate(kept, True))
            for kept in (0.001, 0.05, 0.2, None)}
    for kept, row in rows.items():
        label = 'what its crack density leaves (below)' if kept is None else kept
        yield Quote(PAGE, f'| {label} | {{}} ({{}}) | {{}} ({{}}) |', row)
    density = rows[None]
    yield Quote(PAGE, 'for the laminate of the table above: {} MPa on the coupon, where the '
                'assumed fractions gave anything from {} to {}, and {} MPa with gripped edges '
                'instead of {}',
                (density[2], rows[0.001][2], rows[0.2][2], density[0], rows[0.001][0]))
    yield Quote(PAGE, 'laminate retains a little less ({} against {})',
                (density[1], rows[0.001][1]))
    yield Quote(PAGE, '| The coupon above | 8 x 4 x 8 | {} | {} | {} |',
                (rows[0.001][2], rows[0.2][2], density[2]))


@case
def crack_density_law():
    """Stiffness and average stress of a cracked ply by its strain."""
    for ratio in (1.1, 1.5, 2.0, 2.5):
        X = ply_cracking.spacing_at(ratio)
        kept = float(ply_cracking.fraction_kept(X))
        yield Quote(PAGE, f'| {ratio:g} | {{}} | {{}} |', (kept, ratio * kept),
                    section='**Crack density instead of an assumption.**')


@case
def residual_stress():
    """First-ply and ultimate loads with a residual stress, AS4/3501-6 at 3 % voids."""
    ply = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=8)
    porous, pristine = (solver(ply, Vp, QI, (1, 1, 8)) for Vp in (0.03, 0.0))
    for label, resultants in (('Tension', TENSION), ('Compression', COMPRESSION),
                              ('Shear', SHEAR)):
        dry, cooled = (path_loads(*(s.progressive_failure(
            resultants=resultants, reference=False, **options) for s in (porous, pristine)))
            for options in ({}, {'delta_T': -125.0}))
        yield Quote(PAGE, f'| {label} | ' + ' | '.join(['{} ({})'] * 4) + ' |',
                    (*dry[:2], *cooled[:2], *dry[2:], *cooled[2:]),
                    section='It moves the first crack a lot')
