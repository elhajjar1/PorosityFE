"""Numbers of docs/worked_example.md."""

import numpy as np
from doc_numbers import Quote, case

from porosity_fe import MATERIALS, EmpiricalSolver, PorosityField, fit_knockdown
from porosity_fe.mesh import CompositeMesh
from porosity_fe.reporting import recommend_disposition

PAGE = 'docs/worked_example.md'
#: Void content (percent) and measured short-beam strength (MPa) of each row, as
#: in examples/process_route.py.
ROUTES = {'Autoclave, thick plies': (0.87, None),
          'Vacuum bag, 3 thin : 1 thick': (1.53, 75.26),
          'Vacuum bag, 4 thin : 1 thick': (3.36, 71.48),
          'Vacuum bag, thin plies': (4.23, 70.95),
          'Vacuum bag, 2 thin : 1 thick': (5.02, 66.20),
          'Vacuum bag, thick plies': (5.47, 66.36),
          'Vacuum bag, thick plies not rolled': (14.69, None)}


@case
def routes():
    """The table with its suggested paths, the loss over the five laminates and the fit."""
    ply = MATERIALS['T300_934_epoxy']

    def law(vp_pct):
        field = PorosityField(ply, vp_pct / 100)
        mesh = CompositeMesh(field, ply, 2, 2, 2, ply_angles='UD')
        solver = EmpiricalSolver(mesh, ply, ply_angles='UD')
        return solver.get_failure_load('ilss').knockdown

    vp0, strength0 = ROUTES['Vacuum bag, 3 thin : 1 thick']
    for name, (vp, strength) in ROUTES.items():
        path = recommend_disposition(vp, law(vp))['path']
        row = f"| {name} | {{}} % | {{}} | {path} | "
        if strength is None:
            yield Quote(PAGE, row + "not measured | |", (vp, law(vp)))
        else:
            yield Quote(PAGE, row + "{} | {} |",
                        (vp, law(vp), strength / strength0, law(vp) / law(vp0)))
    vp, strength = np.array([r for r in ROUTES.values() if r[1] is not None]).T
    yield Quote(PAGE, "from {} to {} % voids the laminates lost {} % where the law takes {} %",
                (vp[0], vp[-1], 100 * (1 - strength[-1] / strength0),
                 100 * (1 - law(vp[-1]) / law(vp0))))
    fit = fit_knockdown(vp / 100, strength)
    yield Quote(PAGE, "the coefficient is {} (95 % interval {} to {})",
                (fit.coefficient, *fit.interval))
