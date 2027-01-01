"""Numbers of docs/theory/micromechanics.md."""

import dataclasses
import math
from pathlib import Path

import numpy as np
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PorosityField,
    compute_degraded_clt_flexural_modulus,
    degraded_ply,
    rotate_stiffness_3d,
)
from porosity_fe.fe.flexure import transverse_shear_stiffness
from porosity_fe.homogenization import (
    _DEFAULT_POROSITY_DEGRADATION,
    _degraded_composite_stiffness,
    _long_void_factors,
)

PAGE = 'docs/theory/micromechanics.md'
MODULI = ('E11', 'E22', 'E33', 'G12', 'G13', 'G23')
#: Columns of the comparison with measured data.
RULES = (_DEFAULT_POROSITY_DEGRADATION, 'diluted', 'isotropic', 'directional')


def _kept(material, Vp, shape=None, rule=_DEFAULT_POROSITY_DEGRADATION):
    """Share of the ply constants kept."""
    return degraded_ply(MATERIALS[material], Vp, void_shape=shape,
                        porosity_degradation=rule).retention


@case
def long_void_rule():
    """Factors k of the default rule, and its rows beside the cell with every fibre."""
    t800 = MATERIALS['T800_epoxy']
    voigt = ('E11', 'E22', 'E33', 'G23', 'G13', 'G12')
    round_, flat = (dict(zip(voigt, _long_void_factors(w, t800), strict=True)) for w in (1, 3))
    for row, name in (('$1 + 2/w$', '$E_{22}$'), ('$1 + 2w$', '$E_{33}$'),
                      ('$1 + 1/w$', '$G_{12}$'), ('$1 + w$', '$G_{13}$'),
                      (r'$2 G_{23} (w + 1/w + 2) / E_{22}$', '$G_{23}$')):
        key = name[1] + name[4:-2]
        yield Quote(PAGE, f'| {name} | {row} | {{}} | {{}} |', (round_[key], flat[key]))
    for Vp, w, cells in (
            (0.03, 1, '0.97 | 0.91 | 0.91 | 0.95 | 0.94 | 0.91'),
            (0.06, 1, '0.94 | 0.84 | 0.84 | 0.89 | 0.89 | 0.82'),
            (0.03, 3, '0.97 | 0.94 | 0.83 | 0.96 | 0.91 | 0.88'),
            (0.06, 3, '0.94 | 0.89 | 0.70 | 0.90 | 0.83 | 0.77')):
        kept = _kept('T700_epoxy', Vp, (10, w, 1))
        yield Quote(PAGE, f'| {100 * Vp:.0f} %, {w} | Cells | {cells} | | | Rule | '
                    + ' | '.join(['{}'] * 6) + ' |', tuple(kept[k] for k in MODULI))


@case
def losses_beside_measurements():
    """Shear and through-thickness losses, and the estimate of E22 across the fibres."""
    shear = lambda Vp: _kept('T700_epoxy', Vp)['G12']   # noqa: E731
    yield Quote(PAGE, 'voids, where the default gives {} %, and Cinquin et al. 2007 7 % at 5.9 %, '
                      'where it gives {} %',
                (100 * (1 - shear(0.0343) / shear(0.0082)), 100 * (1 - shear(0.0587))))

    def C33(material, Vp, shape, rule):
        return _degraded_composite_stiffness(Vp, shape, MATERIALS[material],
                                             porosity_degradation=rule)[2, 2]

    def across(material, low, high, shape):
        return [C33(material, high, shape, rule) / C33(material, low, shape, rule)
                for rule in RULES]

    ishii = across('T700_epoxy', 0.0, 0.071, (10, 1.9, 1))
    yield Quote(PAGE, '| 0.648 at 7.1 % | {} | {} | {} | {} |', tuple(ishii))
    yield Quote(PAGE, '| 0.56 to 0.63 at 6.5 % (UD) | {} | {} | {} | {} |',
                tuple(across('AS4_3501_6_epoxy', 0.002, 0.065, (10, 3, 1))))
    own_shape = across('T700_epoxy', 0.0, 0.071, None)[0]
    yield Quote(PAGE, 'it gives {} of the stiffness $C_{33}$ at 7.1 % voids', (own_shape,))
    yield Quote(PAGE, '1.9 times as wide as high, it gives {}', (ishii[0],))
    yield Quote(PAGE, 'three times as wide as high, it gives {} for Ishii', (own_shape,))

    def estimate(material):
        """Halpin-Tsai with the fibre as stiff across as along, over the preset's E22."""
        r = material.fiber_modulus / material.matrix_modulus
        eta, Vf = (r - 1) / (r + 2), material.fiber_volume_fraction
        return material.matrix_modulus * (1 + 2 * eta * Vf) / (1 - eta * Vf) / material.E22

    carbon = [estimate(m) for name, m in MATERIALS.items() if name != 'glass_epoxy']
    yield Quote(PAGE, "$E_{22}$ {} % above the preset's for T700 and up to {} % above it",
                (100 * (min(carbon) - 1), 100 * (max(carbon) - 1)))


@case
def strengths_beside_measurements():
    """Interlaminar and transverse strengths kept, by strength rule and mapping."""
    def kept(slot, high, low, shape, rule=_DEFAULT_POROSITY_DEGRADATION, **strength_rule):
        material = dataclasses.replace(
            MATERIALS['T700_epoxy'], sigma_3t=MATERIALS['T700_epoxy'].sigma_2t,
            tau_13=MATERIALS['T700_epoxy'].tau_ilss)
        dense, porous = (getattr(degraded_ply(
            material, Vp, void_shape=shape, porosity_degradation=rule, **strength_rule), slot)
            for Vp in (low, high))
        return porous / dense

    heuristic = {'strength_degradation': 'stiffness'}
    tests = (('0.50 at 6.0 %', 'Zt', 0.06, 0.0, (10, 1.9, 1)),
             ('0.52 at 5.8 %', 'Zt', 0.058, 0.0049, 'spherical'),
             ('0.73 at 7.1 %', 'Yt', 0.071, 0.0, (10, 1.9, 1)),
             ('0.838 at 8.8 %', 'S13', 0.088, 0.003, (1, 1, 0.5)))
    calibrated = []
    for measured, slot, high, low, shape in tests:
        yield Quote(PAGE, f'| {measured} | {{}} | {{}} | {{}} | {{}} |',
                    tuple(kept(slot, high, low, shape, rule, **heuristic) for rule in RULES))
        calibrated.append(kept(slot, high, low, shape))
    yield Quote(PAGE, 'keeps {} where Aratama et al. measured 0.50 and {} where Patlolla et al. '
                      'measured 0.52', tuple(calibrated[:2]))
    yield Quote(PAGE, 'it keeps {} of $Y_t$, against 0.73 measured. $S_{13}$ follows the law of '
                      'interlaminar shear and keeps {} at 8.8 % voids', tuple(calibrated[2:]))
    Zt, Yt = (kept(slot, 0.03, 0.0, 'penny', 'directional', **heuristic) for slot in ('Zt', 'Yt'))
    yield Quote(PAGE, 'at 3 % voids, {} against 0.848', (Zt / Yt,))


@case
def older_rules():
    """'diluted', 'isotropic' and 'directional': the cell rows and the directional table."""
    for section, material, Vp, constants in (
            ('| 5 %, in the resin between the fibres |', 'T700_epoxy', 0.05,
             (('E11', '0.951'), ('E22', '0.779'), ('G12', '0.805'))),
            ('| 3 %, 1.8 fibres wide |', 'T700_epoxy', 0.03,
             (('E11', '0.970'), ('E22', '0.886 ± 0.007'), ('G12', '0.918 ± 0.010'),
              ('G23', '0.895 ± 0.010'))),
            ('| 6 %, 2.6 fibres wide |', 'T700_epoxy', 0.06,
             (('E11', '0.940'), ('E22', '0.819 ± 0.007'), ('G12', '0.867 ± 0.009'),
              ('G23', '0.807 ± 0.009')))):
        diluted, isotropic = (_kept(material, Vp, 'cylindrical', rule)
                              for rule in ('diluted', 'isotropic'))
        for name, cell in constants:
            yield Quote(PAGE, f'$ | {cell} | {{}} | {{}} |', (diluted[name], isotropic[name]),
                        section=section)
    for shape, label in (('penny', 'penny $(3, 3, 0.3)$'), ('cylindrical', 'cylinder $(3, 1, 1)$')):
        for rule in ('isotropic', 'directional'):
            kept = _kept('T800_epoxy', 0.03, shape, rule)
            yield Quote(PAGE, f'| {label} | {rule} | ' + ' | '.join(['{}'] * 6) + ' |',
                        tuple(kept[k] for k in MODULI))
    kept = _kept('T800_epoxy', 0.03, 'spherical', 'directional')
    yield Quote(PAGE, '| sphere | either | ' + ' | '.join(['{}'] * 6) + ' |',
                tuple(kept[k] for k in MODULI))


@case
def flexural_modulus_explained():
    """What could explain the measured losses of flexural modulus, and the fabric of Zhang."""
    from validation.validate_all import load_dataset, resolve_material

    datasets = Path(__file__).resolve().parents[2] / 'validation' / 'datasets'

    def stiffness(material, angles, Vp, span, rule, shape):
        """Apparent bending stiffness of a beam ``span`` thicknesses long."""
        C = _degraded_composite_stiffness(Vp, shape, material, porosity_degradation=rule)
        layers = np.array([rotate_stiffness_3d(C, math.radians(a)) for a in angles])
        h = len(angles) * material.t_ply
        Ks = transverse_shear_stiffness(layers, np.linspace(0.0, h, len(angles) + 1))
        Ef = compute_degraded_clt_flexural_modulus(
            material, angles, Vp, porosity_degradation=rule, void_shape=shape)['Ef_x']
        L = span * h
        return 1.0 / (L ** 3 / (4.0 * Ef * h ** 3) + L / (4.0 * Ks))

    for name, span, label in (
            ('stamopoulos_2016', 16, 'Stamopoulos 2016, UD, 3.4 %'),
            ('tang_1987', 32, 'Tang 1987, UD, 5.0 %'),
            ('olivier_1995_t2h', 16, 'Olivier 1995, first prepreg, UD, 6.8 %'),
            ('olivier_1995_r922', 16, 'Olivier 1995, second prepreg, UD, 8.4 %'),
            ('liu_2006', 16, 'Liu 2006, 0/90, 3.1 %'),
            ('liu_2004', 16, 'Liu 2004, 0/90, 8.0 %'),
            ('ghiorse_1993', 32, 'Ghiorse 1993, 0/90, 5.0 %')):
        data = load_dataset(str(datasets / f'{name}.json'))
        material, angles = resolve_material(data), data['material']['ply_angles']
        flexure = data['properties']['flexural_modulus']
        voids = [v / 100.0 for v in flexure['void_content_pct']]
        low, high = voids[0], max(voids)
        softer, flat = (stiffness(material, angles, high, span, rule, shape)
                        / stiffness(material, angles, low, span, rule, shape)
                        for rule, shape in (('isotropic', (1, 1, 1)), ('directional', (1, 1, 0.17))))
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} | {{}} | {{}} |',
                    (flexure['normalized_values'][voids.index(high)], softer, flat,
                     (1 - high) / (1 - low), (1 + 2.5 * low) / (1 + 2.5 * high)))
    fabric = [compute_degraded_clt_flexural_modulus(MATERIALS['T700_epoxy'], [0, 90, 90, 0],
                                                    Vp)['Ef_x'] for Vp in (0.0085, 0.028)]
    yield Quote(PAGE, 'differ by up to 23 %, where this model gives {} %',
                (100 * (1 - fabric[1] / fabric[0]),))


@case(slow=True)
def directional_knockdowns():
    """FE stiffness knockdowns with penny voids, with and without their direction."""
    material = MATERIALS['T800_epoxy']
    voids = PorosityField(material, 0.03, void_shape='penny')
    out = {}
    for rule in ('isotropic', 'directional'):
        for loading, mesh in (('ilss', CompositeMesh.for_ilss(voids, material)),
                              ('compression', CompositeMesh(voids, material, nx=30, ny=10,
                                                            nz=material.n_plies))):
            out[loading, rule] = FESolver(mesh, material, voids, porosity_degradation=rule
                                          ).solve(loading).knockdown
    yield Quote(PAGE, "knockdown drops from the {} of `'isotropic'` to {} and the compression "
                      'knockdown rises from {} to {}',
                (out['ilss', 'isotropic'], out['ilss', 'directional'],
                 out['compression', 'isotropic'], out['compression', 'directional']))
