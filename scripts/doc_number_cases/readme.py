"""Numbers of README.md."""

import math

from _front import T800, coupon, kept
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    EmpiricalSolver,
    FESolver,
    PlyDiscount,
    PorosityField,
    VoidGeometry,
    build_empirical_pipeline,
    degraded_ply,
    ply_porosities,
)
from porosity_fe.empirical import Calibration
from porosity_fe.fe.failure import degraded_strengths
from porosity_fe.fe.larc import kinking_strength, larc04_constants

PAGE = 'README.md'
UNIFORM, MIDPLANE = {}, {'distribution': 'clustered'}
SURFACE = {'distribution': 'clustered', 'cluster_location': 'surface'}
PENNY = {'distribution': 'interface', 'void_shape': 'penny'}
_ROWS = 'uniform {} clustered (midplane) {} clustered (surface) {} interface {} '


def _empirical(ply_angles, **kwargs):
    field = PorosityField(T800, 0.03)
    mesh = CompositeMesh(field, T800, nx=2, ny=2, nz=8, ply_angles=ply_angles)
    return EmpiricalSolver(mesh, T800, ply_angles=ply_angles, **kwargs)


@case
def coefficients():
    """The coefficient tables, the strength rule's list and the empirical knockdown."""
    alpha, n, beta = (Calibration.JUDD_WRIGHT_ALPHA_QI, Calibration.POWER_LAW_N_QI,
                      Calibration.LINEAR_BETA_QI)
    for title, mode in (('Compression', 'compression'), ('Tension', 'tension'),
                        ('Shear (in-plane)', 'shear'), ('ILSS', 'ilss'),
                        ('Transverse tension', 'transverse_tension')):
        yield Quote(PAGE, f"| {title} | {{}} | {{}} | {{}} |", (alpha[mode], n[mode], beta[mode]))
    yield Quote(PAGE, "with the empirical solver's coefficients: tension {}, compression {}, "
                      "in-plane shear {}, transverse tension {}, interlaminar shear {}; the "
                      "strength through the thickness takes {} too",
                (*(alpha[m] for m in ('tension', 'compression', 'shear', 'transverse_tension',
                                      'ilss')), Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION))
    yield Quote(PAGE, "The tension `alpha` ({}) lies above its range, and the compression `n` ({})",
                (alpha['tension'], n['compression']))
    scatter = Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV.values()
    yield Quote(PAGE, "as it does between the published studies ({} to {} by mode)",
                (min(scatter), max(scatter)))
    kd = _empirical('QI').get_failure_load('compression').knockdown
    yield Quote(PAGE, "mode = compression, model = judd_wright, Vp_mean = 3 % " + _ROWS + "``` The FE",
                (kd,) * 4)


@case
def layup_scales():
    """The layup scales and the example of an override."""
    for label, angles in ((r'`[±30]_2s`', [30.0, -30.0, 30.0, -30.0] * 2),
                          (r'`[±45]_2s`', [45.0, -45.0, 45.0, -45.0] * 2),
                          (r'`[90]_8`', [90.0] * 8)):
        s = _empirical(angles)
        t, c = s.layup_scale['tension'], s.layup_scale['compression']
        alpha = Calibration.JUDD_WRIGHT_ALPHA_QI
        yield Quote(PAGE, f"| {label} | {{}} | {{}} | {{}} / {{}} |",
                    (t, c, t * alpha['tension'], c * alpha['compression']))
    yield Quote(PAGE, "{} / {} = {} for tension",
                (alpha['transverse_tension'], alpha['tension'], t))
    yield Quote(PAGE, "becomes an effective `5.0 × {} = {}`", (t, 5.0 * t))


@case
def allowable():
    """The allowable void content of the example."""
    _, _, solver = build_empirical_pipeline(MATERIALS['T700_epoxy'], 0.02)
    Vp = solver.allowable_porosity(0.9, 'ilss').Vp
    yield Quote(PAGE, "# {}: {} % voids keep 90 % of the ILSS", (Vp, 100 * Vp))


@case
def card_constants():
    """What the material card keeps of the ply, and the plies of a cluster."""
    ply, whole = degraded_ply(MATERIALS['T800_epoxy'], 0.03), MATERIALS['T800_epoxy']
    yield Quote(PAGE, "ply keeps {} % of `E11`, {} % of `E22`, {} % of `G12` and {} % of `E33`",
                tuple(100 * getattr(ply, k) / getattr(whole, k)
                      for k in ('E11', 'E22', 'G12', 'E33')))
    plies = 100 * ply_porosities(PorosityField(T800, 0.03, distribution='clustered'))
    yield Quote(PAGE, "puts {} % in the outer plies and {} % in the two middle ones",
                (plies[0], plies[3]))


@case
def void_stress_concentration():
    """The void of screenshots/void_scf.png."""
    void = VoidGeometry(center=(0.0, 0.0, 0.0), radii=(2.0, 0.5, 0.5))
    scf = void.stress_concentration_factor()
    yield Quote(PAGE, "up to {} times the applied one. Loaded across its length, the same void "
                      "gives {}.", (scf['compression'], scf['transverse_tension']))


@case(slow=True)
def distributions():
    """The FE table of the four distributions on 12 x 4 x 24 elements."""
    material = MATERIALS['T800_epoxy']

    def knockdown(loading, config):
        field = PorosityField(material, 0.03, **config)
        if loading == 'ilss':
            mesh = CompositeMesh.for_ilss(field, material)
        else:
            mesh = CompositeMesh(field, material, nx=12, ny=4, nz=24)
        solver = FESolver(mesh, material, field)
        return solver.solve(loading).knockdown, mesh.porosity_renormalization

    for loading in ('compression', 'ilss'):
        values, scales = zip(*(knockdown(loading, config)
                               for config in (UNIFORM, MIDPLANE, SURFACE, PENNY)), strict=True)
        yield Quote(PAGE, f"mode = {loading}, FE (stiffness), Vp_mean = 3 % {_ROWS}(penny voids)",
                    values)
    scale = scales[-1]
    yield Quote(PAGE, "the average would be {} for 0.03 (the scale is {} there)",
                (0.03 / scale, scale))
    yield Quote(PAGE, "uniform penny voids at 3 % give {} on the same specimen",
                (knockdown('ilss', {'void_shape': 'penny'})[0],))


@case(slow=True)
def first_ply_loads():
    """First-ply-failure loads kept by the 8-ply coupon at 3 % voids."""
    compression = kept('compression')[1]
    yield Quote(PAGE, "at 3 % voids keeps {} of it, the empirical solver gives {})",
                (compression, _empirical('QI').get_failure_load('compression').knockdown))
    clustered = kept('compression', **MIDPLANE)[1]
    yield Quote(PAGE, "({} with the voids clustered at the midplane", (clustered,))
    for config, text in (
            (UNIFORM, "first-ply failure at {} of the pristine laminate's load in tension and "
                      "{} in compression"),
            (MIDPLANE, "the same average leaves {} in tension along `x` and {} in compression")):
        axes = coupon(0.03, **config).failure_envelope(('Nx', 'Ny'), 8).axes
        yield Quote(PAGE, text, (axes['+Nx']['retention'], axes['-Nx']['retention']))


@case(slow=True)
def progressive_failure():
    """The load paths of the 8-ply coupon, gripped and with free edges."""
    path = coupon(0.03).progressive_failure(resultants=(1, 0, 0))
    yield Quote(PAGE, "path.first_ply_stress, path.ultimate_stress # {}, {} MPa",
                (path.first_ply_stress, path.ultimate_stress))
    yield Quote(PAGE, "path.retention # {} of the pristine laminate's", (path.retention,))
    yield Quote(PAGE, "its 90° plies crack at {} MPa, the ±45° plies follow, and the fibres "
                      "carry it to {} MPa", (path.first_ply_stress, path.ultimate_stress))

    free = coupon(0.03, nx=8, ny=4)

    def ultimate(**options):
        return free.progressive_failure('tension', reference=False, **options).ultimate_stress

    yield Quote(PAGE, "it moves the answer from {} to {} MPa",
                (ultimate(), ultimate(discount=PlyDiscount(matrix=0.2))))
    yield Quote(PAGE, "the strain grows ({} MPa for that coupon",
                (ultimate(matrix_cracking='density'),))


@case
def kinking_slope():
    """The compression slope LaRC04 gives from the shear law, over the presets."""
    slopes = []
    for material in MATERIALS.values():
        constants = larc04_constants(material)
        shear = math.exp(-Calibration.JUDD_WRIGHT_ALPHA_QI['shear'] * 0.03)
        porous = kinking_strength(constants, material.tau_12 * shear,
                                  degraded_ply(material, 0.03).G12)
        slopes.append(-math.log(porous / material.sigma_1c) / 0.03)
    yield Quote(PAGE, "a compression slope of {} to {} across the presets (the compression "
                      "coefficient in use is {}",
                (min(slopes), max(slopes), Calibration.JUDD_WRIGHT_ALPHA_QI['compression']))


@case
def stiffness_heuristic():
    """The tensile strength the rule before 1.3.0 leaves at 10 % voids."""
    material = MATERIALS['T700_epoxy']
    fibre = degraded_strengths(material, (1.0, 1.0, 1.0), 0.10,
                               strength_degradation='stiffness')[0]
    yield Quote(PAGE, "at 10 % voids leaves a unidirectional laminate {} % of its tensile strength",
                (100 * fibre / material.sigma_1t,))
