#!/usr/bin/env python3
"""The two-solver porosity-distribution contract.

PorosityFE ships two solver paths over the same
``PorosityField`` + ``CompositeMesh`` + ``MaterialProperties`` triple, and they
are *designed to disagree* on the effect of the porosity distribution shape
(see the "Two solver paths, one mesh" section of CLAUDE.md):

* :class:`EmpiricalSolver` applies a closed-form knockdown once at the laminate
  level using the specimen-average ``Vp``. The distribution shape
  (``uniform`` vs ``clustered`` vs ``interface``) has **no effect**, because
  ``get_failure_load`` evaluates the knockdown at ``porosity_field.Vp`` (the
  mean), which is identical across shapes at fixed mean porosity.
* :class:`FESolver` applies stiffness/strength degradation **per element** from
  the local ``Vp(x, y, z)`` field, so a clustered or interface distribution
  concentrates porosity into hot-spots and **does** change the result.

These tests pin that contract so a future refactor can't quietly make the
empirical path shape-sensitive or the FE path shape-blind. They are the
behavioural guard for an architectural claim, not a coverage filler.
"""

import warnings

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    EmpiricalSolver,
    FESolver,
    PorosityField,
)

MATERIAL = MATERIALS['T800_epoxy']
VP = 0.03  # within the empirical calibration bound (Vp <= 0.05); no extrapolation
DISTRIBUTIONS = ('uniform', 'clustered', 'interface')
EMPIRICAL_MODES = ('compression', 'tension', 'shear', 'ilss', 'transverse_tension')


def _empirical_failure(distribution, mode):
    pf = PorosityField(MATERIAL, VP, distribution=distribution)
    mesh = CompositeMesh(pf, MATERIAL, nx=4, ny=2, nz=4)
    solver = EmpiricalSolver(mesh, MATERIAL)
    return solver.get_failure_load(mode, 'judd_wright')


def _per_node_porosity(distribution):
    pf = PorosityField(MATERIAL, VP, distribution=distribution)
    mesh = CompositeMesh(pf, MATERIAL, nx=8, ny=4, nz=8)
    return np.asarray(mesh.porosity)


def _fe_max_failure_index(distribution, nz=24, **rule):
    pf = PorosityField(MATERIAL, VP, distribution=distribution)
    # nz=24 gives each of the 24 plies its own element layer (an nz that merges
    # plies analyzes a different laminate) and resolves the through-thickness
    # clustering; the thin elements raise a benign mesh-distortion heads-up
    # that is irrelevant to this contract.
    mesh = CompositeMesh(pf, MATERIAL, nx=3, ny=2, nz=nz)
    solver = FESolver(mesh, MATERIAL, pf, **rule)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        results = solver.solve(loading='compression', applied_strain=-0.001)
    return results.max_failure_index


# --- Empirical path: distribution-invariant ----------------------------

@pytest.mark.parametrize('mode', EMPIRICAL_MODES)
def test_empirical_failure_is_identical_across_distributions(mode):
    """The empirical headline knockdown/strength must not depend on shape."""
    baseline = _empirical_failure('uniform', mode)
    for distribution in ('clustered', 'interface'):
        result = _empirical_failure(distribution, mode)
        # Same scalar mean Vp -> same code path -> bitwise-identical result.
        assert result.knockdown == baseline.knockdown
        assert result.failure_stress == baseline.failure_stress


# --- The inputs genuinely differ (keeps the invariance non-vacuous) -----

def test_distribution_shapes_produce_distinct_porosity_fields():
    fields = {d: _per_node_porosity(d) for d in DISTRIBUTIONS}

    # Uniform is constant at the mean; the others are graded with peaks that
    # exceed the mean (that is exactly the signal the empirical path ignores).
    assert np.std(fields['uniform']) == pytest.approx(0.0, abs=1e-12)
    for distribution in ('clustered', 'interface'):
        assert np.std(fields[distribution]) > 0.0
        assert np.max(fields[distribution]) > VP
        assert not np.allclose(fields["uniform"], fields[distribution], rtol=0, atol=1e-6)


# --- FE path: distribution-sensitive -----------------------------------

def test_fe_failure_index_depends_on_distribution():
    fi = {d: _fe_max_failure_index(d) for d in DISTRIBUTIONS}

    mean_fi = np.mean(list(fi.values()))
    spread = (max(fi.values()) - min(fi.values())) / mean_fi
    # The three shapes must produce a materially different worst-case failure
    # index (observed ~0.3%); fp noise on this deterministic solve is ~1e-10.
    assert spread > 1e-3

    # Concentrating porosity creates a worse local hot-spot than a uniform
    # field of the same mean Vp.
    assert fi['clustered'] > fi['uniform']


def test_fe_sees_interface_clustering_once_the_mesh_resolves_it():
    """The ``interface`` Gaussians (sigma = 0.35 t_ply) are narrower than a
    ply. With one element layer per ply the FE field, scaled to its
    requested mean (plan item 0.4), is constant inside every interior ply,
    so the hot spot is gone; its earlier lead over uniform came from the
    18 % of excess porosity the nodes sampled on the peaks. Four layers per
    ply resolve the peaks, and the hot spot comes back: small in the
    stresses while the voids replace resin, because the thin layers barely
    move them (the stiffness heuristic sees 0.2 % at most), and a few percent
    in the index of the calibrated rule, which reads the strength at the local
    porosity. Where the voids thicken the plies (the default) the fibres are
    diluted with them, so at one strain the clean layers carry the pristine
    stress and the average layer 1 - Vp of it."""
    ratio = {}
    for mapping in ('isotropic', 'diluted'):
        for rule in ('stiffness', 'empirical'):
            index = {d: _fe_max_failure_index(d, nz=96, strength_degradation=rule,
                                              porosity_degradation=mapping)
                     for d in ('uniform', 'interface')}
            ratio[mapping, rule] = index['interface'] / index['uniform']
    assert 1.0 < ratio['isotropic', 'stiffness'] < 1.002
    assert ratio['diluted', 'stiffness'] == pytest.approx(1.0 / (1.0 - VP), abs=5e-3)
    assert 1.02 < ratio['isotropic', 'empirical'] < 1.07
    assert 1.02 < ratio['diluted', 'empirical'] < 1.07


def test_empirical_blind_but_fe_sensitive_on_the_same_contrast():
    """Capstone: the same uniform->clustered change moves FE but not empirical."""
    emp_uniform = _empirical_failure('uniform', 'compression').knockdown
    emp_clustered = _empirical_failure('clustered', 'compression').knockdown
    assert emp_clustered == emp_uniform  # empirical: no change

    fe_uniform = _fe_max_failure_index('uniform')
    fe_clustered = _fe_max_failure_index('clustered')
    assert fe_clustered != pytest.approx(fe_uniform, rel=1e-3)  # FE: changes
