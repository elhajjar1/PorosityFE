"""Numbers of docs/theory/empirical.md. Its two tables of the coefficients by
dataset are checked by tests/test_study_coefficients.py."""

import dataclasses
import math

import numpy as np
from _evidence import T800, dataset, fitted
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    Calibration,
    CompositeMesh,
    EmpiricalSolver,
    PorosityField,
    build_empirical_pipeline,
    fit_knockdown,
)

PAGE = 'docs/theory/empirical.md'
ALPHA = Calibration.JUDD_WRIGHT_ALPHA_QI


@case
def coefficients_in_use():
    """The table of the calibrated coefficients, and what they keep."""
    for mode, alpha in ALPHA.items():
        yield Quote(PAGE, f"| `{mode}` | {{}} | {{}} | {{}} |",
                    (alpha, Calibration.POWER_LAW_N_QI[mode], Calibration.LINEAR_BETA_QI[mode]))
    yield Quote(PAGE, "at 10 % voids they keep {} and {} where the curves",
                (math.exp(-0.1 * ALPHA['compression']), math.exp(-0.1 * ALPHA['tension'])))
    block = dataset('cinquin_2007_qi')['properties']['compression_strength']
    beyond = [math.exp(-ALPHA['compression'] * v / 100)
              for v in block['void_content_pct'] if v > 5]
    yield Quote(PAGE, "$e^{-6.9 V_p}$ gives {} to {}", (min(beyond), max(beyond)))
    yield Quote(PAGE, "coefficient of its own, {} (`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR",
                (Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION,))
    _, _, solver = build_empirical_pipeline(MATERIALS['T700_epoxy'], 0.02)
    vp = solver.allowable_porosity(0.9, 'ilss').Vp
    yield Quote(PAGE, "allowable.Vp # {}: {} % voids", (vp, 100 * vp))


@case
def fits_to_the_datasets():
    """The coupons of Elhajjar (2025), one value per paper, and the UD datasets."""
    blocks = dataset('elhajjar_2025')['properties']
    for mode, prop in (('compression', 'compression_strength'), ('tension', 'tensile_strength')):
        numbers = [ALPHA[mode]]
        for up_to in (100.0, 5.0):
            vp = np.array(blocks[prop]['void_content_pct'])
            fit = fit_knockdown(vp[vp <= up_to] / 100,
                                np.array(blocks[prop]['normalized_values'])[vp <= up_to])
            numbers += [fit.coefficient, fit.standard_error]
        yield Quote(PAGE, f"| `{mode}` | {{}} | {{}} ± {{}} | {{}} ± {{}} |", tuple(numbers))

    def ratios(mode, prop, *papers):
        return [np.mean([fitted(name, prop) for name in names]) / ALPHA[mode]
                for names in papers]

    by_paper = (
        ratios('ilss', 'ilss', ['bender_2020'], ['bowles_1992'],
               ['costa_2001_fabric', 'costa_2001_tape'], ['ghiorse_1993'],
               ['goodwin_1997_5h', 'goodwin_1997_plain'],
               ['jeong_1997_fabric', 'jeong_1997_pmr15', 'jeong_1997_tape'],
               ['koushyar_2011_hw', 'koushyar_2011_rtd'], ['liu_2006_ilss'],
               ['olivier_1995_r922', 'olivier_1995_t2h'], ['stamopoulos_2016'], ['tang_1987']),
        ratios('tension', 'tensile_strength', ['elhajjar_2025'], ['liu_2018', 'liu_2018_md'],
               ['olivier_1995_r922', 'olivier_1995_t2h'], ['rojek_2019'], ['tang_1987']),
        ratios('transverse_tension', 'transverse_tensile_strength', ['aratama_2019'],
               ['liu_2018'], ['olivier_1995_r922', 'olivier_1995_t2h'], ['stamopoulos_2016']))
    yield Quote(PAGE, "come from {} papers, the 7 of tension from {} and the 5 of transverse "
                      "tension from {}. With one mean value per paper the last column would read "
                      "{}, {} and {} for these three",
                (*(len(r) for r in by_paper),
                 *(math.sqrt(np.mean((np.array(r) - 1) ** 2)) for r in by_paper)))
    tension = ratios('tension', 'tensile_strength', ['liu_2018'], ['olivier_1995_r922'],
                     ['olivier_1995_t2h'], ['tang_1987'])
    shear = ratios('shear', 'shear_strength', ['cinquin_2007_shear'], ['olivier_2007_shear'],
                   ['saenz_castillo_2019'], ['stamopoulos_2016'])
    yield Quote(PAGE, "support on average {} of the coefficient in use in tension and {} of it in "
                      "in-plane shear", (np.mean(tension), np.mean(shear)))


@case
def layup_scales():
    """The scale of off-axis layups."""
    def scales(angles):
        ply = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=len(angles))
        field = PorosityField(ply, 0.02)
        mesh = CompositeMesh(field, ply, nx=2, ny=2, nz=len(angles), ply_angles=angles)
        found = EmpiricalSolver(mesh, ply, ply_angles=angles).layup_scale
        return found['tension'], found['compression']

    for name, angles in ((r"$[\pm30]_{2s}$", [30, -30] * 2), (r"$[\pm45]_{2s}$", [45, -45] * 2),
                         (r"$[90]_8$", [90] * 4)):
        yield Quote(PAGE, f"| {name} | {{}} | {{}} |", scales(angles + angles[::-1]))
    yield Quote(PAGE, "${}/{} = {}$ for tension",
                (ALPHA['transverse_tension'], ALPHA['tension'],
                 ALPHA['transverse_tension'] / ALPHA['tension']))


@case
def toughness_modes():
    """The snippet of the toughness modes."""
    material = dataclasses.replace(T800, G_Ic=0.212, G_IIc=0.774)
    _, _, solver = build_empirical_pipeline(material, 0.02)
    found = solver.get_failure_load('mode_II_toughness')
    yield Quote(PAGE, "exp(-14 * 0.02) = {}", (found.knockdown,))
    yield Quote(PAGE, "G_c = 0.774 * {} = {} N/mm", (found.knockdown, found.failure_stress))
