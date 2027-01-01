"""Numbers of docs/whatsnew.md that today's code gives (those of 1.2 are words here)."""

from _front import T800, kept
from doc_numbers import Quote, case

from porosity_fe import (
    VOID_SHAPES,
    CompositeMesh,
    EmpiricalSolver,
    PorosityField,
    VoidGeometry,
    compute_degraded_clt_flexural_modulus,
)
from porosity_fe.empirical import Calibration

PAGE = 'docs/whatsnew.md'
STIFFNESS = {'strength_degradation': 'stiffness'}
ISOTROPIC = {'porosity_degradation': 'isotropic'}


@case
def empirical_laws():
    """The lowered coefficients and the unidirectional laminate."""
    alpha, beta = Calibration.JUDD_WRIGHT_ALPHA_QI, Calibration.LINEAR_BETA_QI
    modes = ('shear', 'transverse_tension')

    def knockdowns(Vp, *names):
        field = PorosityField(T800, Vp)
        mesh = CompositeMesh(field, T800, nx=2, ny=2, nz=8, ply_angles='UD')
        solver = EmpiricalSolver(mesh, T800, ply_angles='UD')
        return tuple(solver.get_failure_load(name).knockdown for name in names)

    yield Quote(PAGE, "coefficients are {} and {} (were 8.0 and 10.0)",
                tuple(alpha[m] for m in modes))
    yield Quote(PAGE, "The linear ones are {} and {} (were 7.0 and 9.0)",
                tuple(beta[m] for m in modes))
    yield Quote(PAGE, "at 3 % voids {} and {} of the strength are left", knockdowns(0.03, *modes))
    yield Quote(PAGE, "at 5 % voids it keeps {} of its strength in tension and {} in compression",
                knockdowns(0.05, 'tension', 'compression'))


@case
def lamination_theory_and_voids():
    """The flexural modulus of an unsymmetric laminate and the penny void."""
    modulus = compute_degraded_clt_flexural_modulus(T800, [0.0] * 4 + [90.0] * 4, 0.0)['Ef_x']
    yield Quote(PAGE, "A void-free T800/epoxy `[0_4/90_4]` has {} GPa", (modulus / 1000,))
    scf = VoidGeometry(center=(0.0, 0.0, 0.0),
                       radii=VOID_SHAPES['penny']).stress_concentration_factor()
    yield Quote(PAGE, "shape has {} in tension and {} in interlaminar shear",
                (scf['tension'], scf['ilss']))


@case(slow=True)
def coupon_with_new_and_old_rules():
    """What the 8-ply coupon keeps by default and with the options that go back."""
    def loads(solver):
        return tuple(kept(loading, solver=solver)[1] for loading in ('compression', 'tension'))

    yield Quote(PAGE, "The coupon keeps {} of its stiffness", (kept('compression')[0],))
    yield Quote(PAGE, "it now keeps {} and {}", loads({}))
    yield Quote(PAGE, "keeps {} of its load in compression and {} in tension", loads(STIFFNESS))
    yield Quote(PAGE, "With both it keeps {} and {}", loads({**STIFFNESS, **ISOTROPIC}))
    flat = kept('compression', solver=ISOTROPIC, void_shape='flat')[0]
    yield Quote(PAGE, "the coupon then keeps {} of its stiffness, with spherical voids {}",
                (flat, kept('compression', solver=ISOTROPIC, void_shape='spherical')[0]))
