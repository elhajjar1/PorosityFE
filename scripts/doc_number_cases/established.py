"""Numbers of docs/established.md and porosity_fe/methods/established.py."""

import dataclasses
import math

import numpy as np
from _evidence import ANGLES, T800, dataset, solver
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    Calibration,
    CompositeMesh,
    EmpiricalSolver,
    FESolver,
    PorosityField,
    compute_degraded_clt_moduli,
    degraded_ply,
    fit_knockdown,
    open_hole_analysis,
)
from porosity_fe.homogenization import _degraded_composite_stiffness

PAGE = 'docs/established.md'
LIST = 'porosity_fe/methods/established.py'


@case
def empirical_laws():
    """Knockdowns and allowable void contents of the T800 laminate."""
    field = PorosityField(T800, 0.03)
    mesh = CompositeMesh(field, T800, nx=2, ny=2, nz=8, ply_angles=ANGLES)
    empirical = EmpiricalSolver(mesh, T800)
    for mode in ('compression', 'ilss'):
        yield Quote(PAGE, f"get_failure_load('{mode}').knockdown # {{}}",
                    (empirical.get_failure_load(mode).knockdown,))
    vp = {law: empirical.allowable_porosity(0.9, 'ilss', model=law).Vp
          for law in ('judd_wright', 'linear', 'power_law')}
    yield Quote(PAGE, "allowable_porosity(0.9, 'ilss').Vp # {}: {} % voids",
                (vp['judd_wright'], 100 * vp['judd_wright']))
    yield Quote(PAGE, "For the same 90 % the linear law gives {} % voids and the power law {} %",
                (100 * vp['linear'], 100 * vp['power_law']))
    alpha = Calibration.JUDD_WRIGHT_ALPHA_QI
    worth = 0.05 / alpha['ilss']
    yield Quote(PAGE, "An error of 5 % in the interlaminar shear strength is worth {} % voids, "
                      "half of the {} % above", (100 * worth, 100 * vp['judd_wright']))
    yield Quote(LIST, "shear strength is worth {} % voids, half of the {} % that leave 90 % of it",
                (100 * worth, 100 * vp['judd_wright']))
    law = [math.exp(-alpha['compression'] * v / 100)
           for v in dataset('cinquin_2007_qi')['properties']['compression_strength'][
               'void_content_pct'] if v > 5]
    yield Quote(PAGE, "where the law gives {} to {} %", (100 * min(law), 100 * max(law)))


@case
def fitted_coefficients():
    """The fit of the snippet and those of the coupons of Elhajjar (2025)."""
    fit = fit_knockdown([0.004, 0.011, 0.019, 0.032, 0.047], [78.1, 72.4, 67.9, 59.6, 51.2],
                        mode='ilss')
    yield Quote(PAGE, "fit.coefficient, fit.interval # {}, ({}, {})",
                (fit.coefficient, *fit.interval))
    blocks = dataset('elhajjar_2025')['properties']
    found = []
    for prop in ('compression_strength', 'tensile_strength'):
        coupons = fit_knockdown(np.array(blocks[prop]['void_content_pct']) / 100,
                                blocks[prop]['normalized_values'])
        found += [coupons.coefficient, *coupons.interval, coupons.n_points]
    used = [Calibration.JUDD_WRIGHT_ALPHA_QI[m] for m in ('compression', 'tension')]
    yield Quote(PAGE, "it gives {} ({} to {}) in compression ({} coupons) and {} ({} to {}) in "
                      "tension ({}). The built-in coefficients, {} and {}, are", (*found, *used))
    numbers = [found[i] for i in (0, 1, 2, 4, 5, 6)]
    yield Quote(LIST, "it gives {} ({} to {}) and {} ({} to {}); the built-in values, {} and {}, "
                      "are", (*numbers, *used))


@case
def ply_stiffness():
    """Losses of the ply constants with the default rule."""
    yield Quote(PAGE, "degraded_ply(material, 0.03).retention['E22'] # {}",
                (degraded_ply(T800, 0.03).retention['E22'],))

    def loss(vp, shape=None, base=0.0):
        """Of the through-thickness stiffness that ultrasound measures."""
        ply = MATERIALS['T700_epoxy']
        c33, reference = (_degraded_composite_stiffness(v, shape, ply)[2, 2] for v in (vp, base))
        return 100 * (1 - c33 / reference)

    yield Quote(PAGE, "3 % voids take {} % when they are round and {} % with the default shape",
                (loss(0.03, (1, 1, 1)), loss(0.03)))
    yield Quote(PAGE, "35 % at 7.1 % voids, where the default gives {} % and the shape in the CT "
                      "scans, 1.9 to 1, gives {} %; another 37 to 44 % at 6.5 %, where the "
                      "default gives {} %",
                (loss(0.071), loss(0.071, (10, 1.9, 1)), loss(0.065, base=0.002)))

    def shear(preset, fibres, vp, base):
        ply = dataclasses.replace(MATERIALS[preset], fiber_volume_fraction=fibres)
        g, reference = (compute_degraded_clt_moduli(ply, [0] * 8, v)['Gxy'] for v in (vp, base))
        return 100 * (1 - g / reference)

    first = shear('HTA_EHkF420_epoxy', 0.56, 0.0343, 0.0082)
    yield Quote(PAGE, "lost 21 % at 3.4 % voids where the model loses {} %, another (Cinquin et "
                      "al. 2007) 7 % at 5.9 % voids where it loses {} %, and a third "
                      "(Saenz-Castillo et al. 2019) nothing at 2.7 %, where it loses {} %",
                (first, shear('IM7_8552_epoxy', 0.58, 0.0587, 0.0),
                 shear('CF_PEEK', dataset('saenz_castillo_2019')['material'][
                     'fiber_volume_fraction'], 0.027, 0.006)))
    yield Quote(LIST, "lost 21 % at 3.4 % voids, against {} % here", (first,))


@case(slow=True)
def finite_element_snippets():
    """The coupon in compression and the plate with a hole."""
    yield Quote(PAGE, "result.knockdown # stiffness kept, {}",
                (solver(T800).solve('compression').knockdown,))
    factors = {}
    for vp in (0.03, 0.0):
        field = PorosityField(T800, vp)
        plate = CompositeMesh.for_open_hole(field, T800, hole_diameter=6.0, ply_angles=ANGLES)
        hole = open_hole_analysis(FESolver(plate, T800, field).solve('tension'), plate)
        factors[vp] = hole.stress_concentration, hole.reference_stress_concentration
    yield Quote(PAGE, "hole.reference_stress_concentration # {}, {}", factors[0.03])
    found, reference = factors[0.0]
    yield Quote(PAGE, "| Quasi-isotropic, 8 plies | {} | {} ({} %) | |",
                (reference, found, 100 * (found / reference - 1)))
