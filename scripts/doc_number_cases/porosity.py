"""Numbers of docs/theory/porosity.md."""

import dataclasses

from doc_numbers import Quote, case

from porosity_fe import MATERIALS, CompositeMesh, FESolver, PorosityField

PAGE = 'docs/theory/porosity.md'


@case(slow=True)
def where_the_voids_sit():
    """Share kept at 3 % voids by element layers per ply and place of the voids."""
    material = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=8)
    places = ({}, {'distribution': 'interface'}, {'distribution': 'clustered'})

    def solve(loading, layers, Vp, config):
        field = PorosityField(material, Vp, **config)
        if loading == 'ilss':
            mesh = CompositeMesh.for_ilss(field, material, nz=8 * layers, ply_angles='UD')
            angles = 'UD'
        else:
            mesh = CompositeMesh(field, material, nx=30, ny=10, nz=8 * layers, ply_angles='QI')
            angles = 'QI'
        result = FESolver(mesh, material, field, ply_angles=angles).solve(loading)
        return result.interior_first_ply_failure_load_factor

    for layers in (1, 2):
        kept = [solve(loading, layers, 0.03, config) / solve(loading, layers, 0.0, {})
                for loading in ('compression', 'ilss') for config in places]
        yield Quote(PAGE, f"| {layers} | " + " | ".join(['{}'] * 6) + " |", tuple(kept))
