"""Numbers that docstrings and comments of ``porosity_fe`` quote.

The examples in them run in ``tests/test_docstrings.py``.
"""

import dataclasses

import numpy as np
from doc_numbers import Quote, case

from porosity_fe import (
    MATERIALS,
    Calibration,
    CompositeMesh,
    EmpiricalSolver,
    FESolver,
    FlexureGeometry,
    PlyDiscount,
    PorosityField,
    degraded_ply,
)

T800 = MATERIALS['T800_epoxy']


@case
def directional_ply():
    """The ply constants and strengths penny voids leave, by the two older rules."""
    # Both interlaminar strengths set, so that the ply reports them.
    ply = dataclasses.replace(T800, sigma_3t=T800.sigma_2t, tau_13=T800.tau_ilss)

    def kept(rule):
        porous = degraded_ply(ply, 0.03, void_shape='penny', porosity_degradation=rule,
                              strength_degradation='stiffness')
        return porous.retention, porous.Zt / ply.sigma_3t, porous.S13 / ply.tau_13

    (iso, Zt_iso, _), (flat, Zt, S13) = kept('isotropic'), kept('directional')
    page = 'porosity_fe/fe/solver.py'
    yield Quote(page, "takes ``E33`` to {} of pristine instead of {}, ``G13`` and "
                "``G23`` to {} instead of {}, while ``E22`` and ``G12`` recover to {};",
                (flat['E33'], iso['E33'], flat['G13'], iso['G13'], flat['E22']))
    yield Quote(page, "(above, ``Z_t`` to {} instead of {} and ``S_13 = S_23`` to {};",
                (Zt, Zt_iso, S13))


@case
def layup_scale_bound():
    """The largest layup scale of the tension coefficient."""
    ply = dataclasses.replace(T800, n_plies=8)
    mesh = CompositeMesh(PorosityField(ply, 0.02), ply, nx=2, ny=2, nz=8, ply_angles=[90.0])
    scale = EmpiricalSolver(mesh, ply, ply_angles=[90.0]).layup_scale['tension']
    alpha = Calibration.JUDD_WRIGHT_ALPHA_QI
    page = 'porosity_fe/empirical.py'
    yield Quote(page, "(the convex-combination bound: {} for tension, {} for compression)",
                (max(1.0, alpha['transverse_tension'] / alpha['tension']),
                 max(1.0, alpha['shear'] / alpha['compression'])))
    yield Quote(page, "({}) for ``[90]_n`` in tension", (scale,))


@case
def study_scatter():
    """The scatter between studies that ``coef_cov='studies'`` takes."""
    cov = Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV
    yield Quote('porosity_fe/uq.py', "{} for ``'ilss'`` to {} for ``'tension'``",
                (cov['ilss'], cov['tension']))
    yield Quote('porosity_fe/cli.py', "validation database ({} to {} by mode)",
                (min(cov.values()), max(cov.values())))


@case
def interface_profile():
    """What one element layer per ply does to an interface profile."""
    field = PorosityField(T800, 0.03, distribution='interface')
    mesh = CompositeMesh(field, T800, nx=2, ny=2, nz=24)
    page = 'porosity_fe/mesh.py'
    scale = mesh.porosity_renormalization
    yield Quote(page, "that average is {} % above the requested ``Vp``", (100 * (1 / scale - 1),))
    yield Quote(page, "and the factor is about {}", (scale,))
    yield Quote(page, "sit on the profile's peaks, {} ``Vp`` for 24 plies",
                (mesh.field_porosity(np.arange(mesh.n_nodes)).max() / field.Vp,))


@case(slow=True)
def directional_knockdowns():
    """Knockdowns with penny voids by the two older rules, production meshes."""
    field = PorosityField(T800, 0.03, void_shape='penny')
    beam = CompositeMesh.for_ilss(field, T800)
    coupon = CompositeMesh(field, T800, nx=30, ny=10, nz=24)

    def knockdown(mesh, loading, rule):
        return FESolver(mesh, T800, field, porosity_degradation=rule).solve(loading).knockdown

    yield Quote('porosity_fe/fe/solver.py',
                "the ILSS knockdown drops from {} to {} and the compression knockdown "
                "rises from {} to {}",
                tuple(knockdown(mesh, loading, rule)
                      for mesh, loading in ((beam, 'ilss'), (coupon, 'compression'))
                      for rule in ('isotropic', 'directional')))


@case(slow=True)
def ply_discount():
    """Ultimate load by the stiffness a cracked ply keeps."""
    ply = dataclasses.replace(T800, n_plies=8)
    layup = [0, 45, -45, 90, 90, -45, 45, 0]
    field = PorosityField(ply, 0.03)
    mesh = CompositeMesh(field, ply, nx=8, ny=4, nz=8, ply_angles=layup)
    solver = FESolver(mesh, ply, field, ply_angles=layup)

    def ultimate(**load):
        return tuple(solver.progressive_failure(
            **load, discount=PlyDiscount(matrix=kept), reference=False).ultimate_stress
            for kept in (0.001, 0.05, 0.2))

    page = 'porosity_fe/fe/progressive.py'
    yield Quote(page, "hardly depends on it: {}, {} and {} MPa",
                ultimate(resultants=(1, 0, 0)))
    yield Quote(page, "depends on it more, {}, {} and {} MPa", ultimate(loading='tension'))


@case(slow=True)
def flexure_interior():
    """Interior over domain maximum failure index of the flexure specimen."""
    page = 'porosity_fe/fe/flexure.py'
    ratios = []
    for Vp in (0.0, 0.03):
        field = PorosityField(T800, Vp)
        mesh = CompositeMesh.for_flexure(field, T800)
        result = FESolver(mesh, T800, field).solve('flexure_3pt')
        index = np.asarray(result.per_element_failure_index)
        x, y, _ = mesh.nodes[mesh.elements].mean(axis=1).T
        geometry, d = mesh.flexure_geometry, 0.5 * mesh.L_z
        whole = ((x >= geometry.support_x[0] + d) & (x <= geometry.support_x[1] - d)
                 & (np.abs(x - geometry.midspan) >= d) & (y >= d) & (y <= mesh.L_y - d))
        ratios.append((result.interior_max_failure_index / index.max(),
                       index[whole].max() / index.max()))
    (clean, clean_whole), (porous, porous_whole) = ratios
    assert round(porous_whole, 2) == round(clean_whole, 2)
    yield Quote(page, "failure index is {} of the domain maximum without voids and {} of it "
                "at 3 % voids; with whole sections dropped it would be {} of it in both",
                (clean, porous, clean_whole))


@case(slow=True)
def short_beam_on_the_plate():
    """The short-beam test on node lines of the production plate instead of its specimen."""
    field = PorosityField(T800, 0.06)
    specimen = CompositeMesh.for_ilss(field, T800)
    load_width = specimen.ilss_geometry.load_width

    def knockdown(mesh):
        return FESolver(mesh, T800, field).solve('ilss').knockdown

    standard = knockdown(specimen)
    plate = CompositeMesh(field, T800, nx=30, ny=10, nz=24)
    dx = plate.L_x / plate.nx
    spans, off = [], []
    for first, last in ((10, 20), (9, 20)):
        plate.ilss_geometry = FlexureGeometry(
            support_x=(first * dx, last * dx), load_span=0.5 * (last - first) * dx,
            load_width=load_width)
        spans.append((last - first) * dx / plate.L_z)
        off.append(100 * abs(knockdown(plate) - standard) / (1 - standard))
    yield Quote('porosity_fe/fe/short_beam.py',
                "a span of {} or {} thicknesses, whose knockdown is {} or {} % of the "
                "stiffness loss off", (*spans, *off))
