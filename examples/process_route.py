"""From a process route to a strength: the vacuum-bag laminates of Zhu et al.

Zhu et al. (2026), Mater. Res. Express 13, 215312, doi:10.1088/2053-1591/aec4a7,
cured unidirectional T300/epoxy laminates of a thick prepreg (600 g/m2), a thin
one (135 g/m2) and mixtures of both, in an autoclave and in a vacuum bag, and
measured their void contents and, for five of them, the short-beam strength.
This script takes the void contents through the package as a user would: the
knockdown of the empirical law, the path the illustrative disposition bands
suggest, and the measured strength beside the predicted one. The law is too
severe for these laminates; the documentation page "Worked example" says why
that is worth knowing. Saves the comparison as a PNG.

Run from the repo root::

    python examples/process_route.py
"""

import dataclasses
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from porosity_fe import MATERIALS, EmpiricalSolver, PorosityField, fit_knockdown  # noqa: E402
from porosity_fe.mesh import CompositeMesh  # noqa: E402
from porosity_fe.reporting import recommend_disposition  # noqa: E402

# POROSITY_FE_EXAMPLES_OUTPUT redirects the output (tests/test_examples.py).
OUT_DIR = os.environ.get("POROSITY_FE_EXAMPLES_OUTPUT") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)

#: Route: (void content in percent, mean of the seven places of Tables 3 to 5;
#: short-beam strength in MPa, Fig. 14, or None where the paper gives none).
ROUTES = {
    "Autoclave, thick plies": (0.87, None),
    "Vacuum bag, 3 thin : 1 thick": (1.53, 75.26),
    "Vacuum bag, 4 thin : 1 thick": (3.36, 71.48),
    "Vacuum bag, thin plies": (4.23, 70.95),
    "Vacuum bag, 2 thin : 1 thick": (5.02, 66.20),
    "Vacuum bag, thick plies": (5.47, 66.36),
    "Vacuum bag, thick, not rolled": (14.69, None),
}


def retention(vp_percent: float) -> float:
    """Share of the short-beam strength kept, by the Judd-Wright law."""
    # The fibre is the paper's; the resin is the nearest preset. The knockdown
    # depends on neither.
    ply = dataclasses.replace(MATERIALS["T300_934_epoxy"], n_plies=8)
    field = PorosityField(ply, vp_percent / 100.0)
    mesh = CompositeMesh(field, ply, 4, 3, 3, ply_angles="UD")
    return EmpiricalSolver(mesh, ply, ply_angles="UD").get_failure_load("ilss").knockdown


def main() -> None:
    print(f"{'Route':31s} {'Vp %':>5s} {'law':>6s}  {'suggested path':42s} measured / law, "
          f"over the 3:1 laminate")
    reference_vp, reference = ROUTES["Vacuum bag, 3 thin : 1 thick"]
    rows = []
    for name, (vp, strength) in ROUTES.items():
        kept = retention(vp)
        path = recommend_disposition(vp, kept)["path"]
        text = "not measured"
        if strength is not None:
            rows.append((vp, strength / reference, kept / retention(reference_vp)))
            text = f"{rows[-1][1]:.3f} / {rows[-1][2]:.3f}"
        print(f"{name:31s} {vp:5.2f} {kept:6.3f}  {path:42s} {text}")
    vp, measured, law = np.array(rows).T
    fit = fit_knockdown(vp / 100.0, measured)
    print(f"\nCoefficient these five laminates support: {fit.coefficient:.1f} "
          f"(95 % interval {fit.interval[0]:.1f} to {fit.interval[1]:.1f}); the law uses 10.")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.linspace(vp.min(), vp.max(), 50)
    ax.plot(x, [retention(v) / retention(reference_vp) for v in x], color="0.3",
            label="Judd-Wright law")
    ax.plot(vp, measured, "o", label="Measured (Zhu et al. 2026)")
    ax.set_xlabel("Void content (%)")
    ax.set_ylabel("Short-beam strength (3:1 laminate = 1)")
    ax.set_title("Vacuum-bag laminates: measured against the law")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "process_route.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
