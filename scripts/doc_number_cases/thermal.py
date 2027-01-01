"""Numbers of docs/theory/thermal.md that depend on the porous model."""

import dataclasses
import math

import numpy as np
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PorosityField,
    rotate_stiffness_3d,
)
from porosity_fe.homogenization import _degraded_composite_stiffness

PAGE = 'docs/theory/thermal.md'
#: T800/epoxy stiffness with the page's representative CTEs, 8 plies.
MATERIAL = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=8, t_ply=0.125,
                               alpha_1=-0.1e-6, alpha_2=31e-6, alpha_3=31e-6)
CROSS_PLY = [0, 90, 0, 90, 90, 0, 90, 0]
DELTA_T = -150.0


def _lamination_theory(Vp):
    """Residual stresses of the 0 degree plies of the cross-ply, along and across the fibres."""
    C = _degraded_composite_stiffness(Vp, None, MATERIAL)
    in_plane = [0, 1, 5]
    plies = []
    for angle in CROSS_PLY[:2]:
        R = rotate_stiffness_3d(C, math.radians(angle))
        Q = R[np.ix_(in_plane, in_plane)] - np.outer(R[in_plane, 2], R[in_plane, 2]) / R[2, 2]
        free = DELTA_T * np.array([MATERIAL.alpha_1, MATERIAL.alpha_2, 0.0])
        plies.append((Q, free if angle == 0 else free[[1, 0, 2]]))
    strain = np.linalg.solve(sum(Q for Q, _ in plies), sum(Q @ free for Q, free in plies))
    Q, free = plies[0]
    return Q @ (strain - free)


@case
def residual_stress_falls_with_voids():
    """Lamination theory's residual stress of the cross-ply, without and with 5 % voids."""
    sound, porous = (_lamination_theory(Vp)[1] for Vp in (0.0, 0.05))
    yield Quote(PAGE, r'below, ${} \to {}$ MPa from $V_p = 0$ to $0.05$', (sound, porous))


@case(slow=True)
def cross_ply_residual_state():
    """The cross-ply on the 40 x 16 x 8 mesh: error against theory and failure index."""
    index = {}
    for Vp, label in ((0.0, ''), (0.02, ', $V_p = 0.02$'), (0.05, ', $V_p = 0.05$')):
        voids = PorosityField(MATERIAL, Vp)
        mesh = CompositeMesh(voids, MATERIAL, nx=40, ny=16, nz=8, ply_angles=CROSS_PLY)
        theory = _lamination_theory(Vp)
        x, y, z = mesh.nodes[mesh.elements].mean(axis=1).T
        inside = (abs(x / 50.0 - 0.5) < 0.2) & (abs(y / 20.0 - 0.5) < 0.2)
        errors = []
        for formulation in ('hex8', 'hex8i'):
            result = FESolver(mesh, MATERIAL, voids, ply_angles=CROSS_PLY,
                              formulation=formulation).solve('thermal', delta_T=DELTA_T)
            index[formulation, Vp] = result.interior_max_failure_index
            stress = result.stress_local.mean(axis=1)[:, [0, 1, 5]]
            errors.append(100 * max(
                np.abs(stress[inside & (z // 0.125 == ply)].mean(axis=0) - theory).max()
                for ply in range(8)) / np.abs(theory).max())
        yield Quote(PAGE, f'| $[0/90]_{{2s}}${label} | ${{}} / {{}}$ | '
                    r'$40\times16\times8$ | {} % | {} % |',
                    (theory[0], theory[1], *errors))
    yield Quote(PAGE, 'from {} to {} between $V_p = 0$ and 0.05', (index['hex8', 0.0],
                                                                  index['hex8', 0.05]))
    yield Quote(PAGE, "({} to {} with the default `'hex8i'`)", (index['hex8i', 0.0],
                                                               index['hex8i', 0.05]))
