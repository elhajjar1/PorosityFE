"""Numbers of docs/theory/porosity.md."""

import dataclasses

import numpy as np
from _strength import T800, beam_kept, load_kept, solver
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    VOID_SHAPES,
    CompositeMesh,
    FESolver,
    PorosityField,
    PorosityMap,
    PorosityPatch,
    VoidGeometry,
    ply_porosities,
)

PAGE = 'docs/theory/porosity.md'
PLACES = ('uniform', 'interface', 'clustered')


@case
def interface_profile():
    """Average and peak of the interface profile as the mesh samples it."""
    field = PorosityField(T800, 0.03, distribution='interface')
    mesh = CompositeMesh(field, T800, nx=1, ny=1, nz=24)
    scale = mesh.porosity_renormalization
    yield Quote(PAGE, 'would come out {} % above the requested mean ({} for',
                (100 * (1 / scale - 1), 0.03 / scale))
    yield Quote(PAGE, '{} on one layer per ply and within', (scale,))
    peak = float(np.max(field._distributed(0.0, 0.0, np.linspace(0.0, 24 * T800.t_ply, 24_001))))
    yield Quote(PAGE, r'${}\,\bar V_p$ on those presets, so they do not depend on the mesh', (peak / 0.03,))


@case
def measured_profile():
    """Void content of the plies of the profile example."""
    ply = dataclasses.replace(T800, n_plies=4)
    field = PorosityField.from_profile(ply, [0.01, 0.05, 0.01, 0.01])
    content = [100 * v for v in ply_porosities(field)]
    yield Quote(PAGE, 'by_ply.Vp, ply.n_plies # ({}, 4)', (field.Vp,))
    yield Quote(PAGE, 'the ply at 5 % above averages {} %, and the plies beside it {} %',
                (content[1], content[0]))
    assert abs(content[2] - content[0]) < 0.01


@case
def void_shapes():
    """The named void shapes and their width over height."""
    for name, radii in VOID_SHAPES.items():
        yield Quote(PAGE, f'| `{name}` | $({{}}, {{}}, {{}})$ | {{}} |',
                    (*radii, radii[1] / radii[2]))


@case(slow=True)
def where_the_voids_sit():
    """Share of the load kept at 3 % voids by element layers per ply and place of the voids."""
    for layers in (1, 2):
        yield Quote(PAGE, f"| {layers} | {' | '.join(['{}'] * 6)} |",
                    [load_kept('compression', place, layers) for place in PLACES]
                    + [beam_kept(place, layers) for place in PLACES])


@case(slow=True)
def where_the_voids_sit_on_four_layers():
    """The same on four element layers per ply, for the coupon only, and on eight."""
    kept = [load_kept('compression', place, 4) for place in PLACES]
    yield Quote(PAGE, '| 4 | {} | {} | {} |', kept)
    yield Quote(PAGE, 'in the plane four layers give {} and eight {}',
                [load_kept('compression', 'interface', layers, plane=(12, 6))
                 for layers in (4, 8)])
    yield Quote('docs/theory/failure.md', 'evens them out, and {} with four layers per ply',
                (kept[1],))


@case(slow=True)
def short_beam_with_flat_voids():
    """Stiffness of the 24-ply short beam at 3 % voids by void shape and place."""
    def knockdown(loading, **config):
        field = PorosityField(T800, 0.03, **config)
        if loading == 'ilss':
            mesh = CompositeMesh.for_ilss(field, T800)
        else:
            mesh = CompositeMesh(field, T800, nx=30, ny=10, nz=24)
        return FESolver(mesh, T800, field).solve(loading).knockdown
    cases = ({}, {'distribution': 'interface'}, {'void_shape': 'penny'},
             {'distribution': 'interface', 'void_shape': 'penny'})
    yield Quote(PAGE, 'knockdowns are {} for uniform voids of the default shape, {} for the same '
                'voids at the interfaces, {} for uniform penny voids and {} for interface penny '
                'voids', [knockdown('ilss', **config) for config in cases])
    axial = [knockdown('compression', **config) for config in cases]
    yield Quote(PAGE, 'In compression all four are between {} and {}', (min(axial), max(axial)))


@case(slow=True)
def a_zone_of_voids():
    """First-ply-failure load and stiffness of a coupon with a zone of 6 % voids."""
    material = MATERIALS['T700_epoxy']
    zone = PorosityMap.from_patches(50.0, 20.0, 0.01,
                                    [PorosityPatch((25.0, 10.0), (8.0, 5.0), 0.06)])
    loads, knockdowns = [], []
    for field in (PorosityField.from_map(material, zone), PorosityField(material, zone.mean)):
        mesh = CompositeMesh(field, material, nx=30, ny=10, nz=24, ply_angles='QI')
        fe = FESolver(mesh, material, field, ply_angles='QI')
        results = [fe.solve('compression', strength_degradation=rule)
                   for rule in ('empirical', 'stiffness')]
        loads.append([r.interior_first_ply_failure_load_factor * r.knockdown for r in results])
        knockdowns.append(results[0].knockdown)
    calibrated, heuristic = (100 * (1 - a / b) for a, b in zip(*loads, strict=True))
    yield Quote(PAGE, 'compression (mean {} %), the FE first-ply-failure load of the interior is '
                '{} % below that of a uniform {} %',
                (100 * zone.mean, calibrated, 100 * zone.mean))
    yield Quote(PAGE, 'hardly moves ({} against {})', knockdowns)
    yield Quote(PAGE, 'the zone costs {} %', (heuristic,))


@case(slow=True)
def a_large_discrete_void():
    """Stiffness and first-ply-failure load beside a resolved void, on the two coarser meshes."""
    ply = dataclasses.replace(MATERIALS['T700_epoxy'], n_plies=8)
    void = VoidGeometry(center=(25.0, 10.0, 0.5), radii=(9.0, 6.0, 0.4))
    for res in ((30, 10, 8), (30, 10, 16)):
        holed, plain = (solver(ply, 0.0, 'QI', res, discrete_voids=voids).solve('compression')
                        for voids in ([void], []))
        kept = (holed.knockdown * holed.interior_first_ply_failure_load_factor
                / plain.interior_first_ply_failure_load_factor)
        yield Quote(PAGE, f"| {' x '.join(map(str, res))} | {{}} | {{}} |",
                    (holed.knockdown, kept))
