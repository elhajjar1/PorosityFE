"""Numbers of docs/theory/delamination.md that depend on the porous model."""

import dataclasses

from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    Delamination,
    FESolver,
    PorosityField,
    PorosityMap,
    delamination_growth,
    knockdown_decomposition,
)

PAGE = 'docs/theory/delamination.md'
#: The IM7/8552 toughness of the page's table (NASA/CR-2012-217562).
IM7_TOUGHNESS = {'G_Ic': 0.212, 'G_IIc': 0.774, 'bk_eta': 2.1}


@case
def short_beam_decomposition():
    """Knockdown by defect of the short beam with 3 % voids and a mid-plane strip."""
    material = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=8)
    voids = PorosityField(material, 0.03)
    mesh = CompositeMesh.for_ilss(voids, material, ny=2,
                                  delaminations=[Delamination.strip(3, 1.0, 3.0)])
    parts = knockdown_decomposition(mesh, material, voids, 'ilss')
    yield Quote(PAGE, r'$KD_\text{total} = {}$ against $', (parts.total,))
    yield Quote(PAGE, r'$ against ${} \times {} = {}$',
                (parts.porosity_only, parts.delamination_only,
                 parts.porosity_only * parts.delamination_only))


@case(slow=True)
def toughness_at_the_front():
    """The end-notched beam of the porosity-toughness table."""
    material = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=16, **IM7_TOUGHNESS)

    def front(distribution, **options):
        voids = PorosityField(material, 0.02, distribution=distribution)
        mesh = CompositeMesh.for_flexure(
            voids, material, span=50.0, width=4.0, overhang=5.0, load_width=0.0, nz=16, ny=2,
            element_length=1.0, ply_angles='UD', delaminations=[Delamination.strip(7, -1.0, 15.0)])
        result = FESolver(mesh, material, voids, ply_angles='UD').solve(
            'flexure_3pt', applied_load=-100.0, **options)
        row = list(result.crack_front.node).index(result.fracture_governing_node)
        return (result.crack_front.Vp[row], result.crack_front.G_c[row],
                result.fracture_load_factor)

    for label, distribution, options in (
            ("`'uniform'`, no knockdown (`None`)", 'uniform', {'toughness_knockdown': None}),
            ("`'uniform'`", 'uniform', {}),
            ("`'interface'` (Gaussians at every ply interface)", 'interface', {}),
            ("`'clustered'` at the mid-plane", 'clustered', {})):
        yield Quote(PAGE, f'| {label} | {{}} | {{}} | {{}} |', front(distribution, **options))


@case
def porous_band_ahead_of_a_crack():
    """Critical load of a DCB crack that grows into a band of 4 % voids."""
    # T300/1076 with the toughness of T300/914C, NASA/TM-2008-215123.
    material = dataclasses.replace(
        MATERIALS['T800_epoxy'], n_plies=8, t_ply=3.0 / 8, E11=139400.0, E22=10160.0, E33=10160.0,
        nu12=0.30, nu13=0.30, nu23=0.436, G12=4600.0, G13=4600.0, G23=3540.0,
        G_Ic=0.1703, G_IIc=0.4936, bk_eta=1.62)
    band = PorosityField.from_map(material, PorosityMap(
        [0.0, 33.4, 33.6, 60.0], [0.0, 25.0], [[0.0, 0.0], [0.0, 0.0], [0.04, 0.04], [0.04, 0.04]]))

    def critical_loads(voids, **options):
        mesh = CompositeMesh.for_dcb(voids, material, crack_length=30.0, length=60.0, width=25.0,
                                     ny=1, nx=60, plane_strain=True)
        return delamination_growth(FESolver(mesh, material, voids, ply_angles='UD'), 'dcb',
                                   max_steps=4, applied_load=10.0, **options).critical_load

    pristine = critical_loads(PorosityField(material, 0.0))
    # Row 4: the front has grown from 30 to 34 mm, the first node line in the band.
    porous = critical_loads(band)[4] / pristine[4]
    stiffness = critical_loads(band, toughness_knockdown=None)[4] / pristine[4]
    yield Quote(PAGE, 'lowers the critical load by {} % once the front enters it (by {} % with',
                (100 * (1 - porous), 100 * (1 - stiffness)))
