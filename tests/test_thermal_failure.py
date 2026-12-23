"""Thermal residual stress in the in-plane response, its failure envelopes and
progressive failure (``delta_T=``).

Where porosity does not vary in the plane the gripped laminate is lamination
theory, with the residual stress of a laminate held flat and free of
resultants. The references here are written apart from the package: the
residual state, the first failure on top of it, and every step of the
ply-discount load path.
"""

import dataclasses
import json
import logging
import math
import warnings
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PlyDiscount,
    PlyStack,
    PorosityField,
    PorosityMap,
    save_failure_envelope_to_json,
    save_progressive_failure_to_json,
)
from porosity_fe.fe import failure, ply_cracking
from porosity_fe.homogenization import _degraded_composite_stiffness

QI = [0, 45, -45, 90, 90, -45, 45, 0]
CROSS = [0, 90, 90, 0]
ANGLE = [30, -30, -30, 30]
A1, A2 = -0.5e-6, 26e-6
SCHEMA = Path(__file__).resolve().parent.parent / 'validation' / 'schemas' \
    / 'porosity_results_schema.json'


def _ply(angles, name='T800_epoxy', **changes):
    return dataclasses.replace(MATERIALS[name], n_plies=len(angles),
                               **{'alpha_1': A1, 'alpha_2': A2, **changes})


def _solver(angles, Vp=0.03, nx=1, ny=1, mat=None, **field):
    mat = _ply(angles) if mat is None else mat
    pf = PorosityField(mat, Vp, **field)
    mesh = CompositeMesh(pf, mat, nx=nx, ny=ny, nz=len(angles), ply_angles=angles)
    return FESolver(mesh, mat, pf, ply_angles=angles)


# ----------------------------------------------------------------------
# Lamination theory, written apart from the package
# ----------------------------------------------------------------------

def _turn(angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c * c, s * s, s * c], [s * s, c * c, -s * c],
                     [-2 * s * c, 2 * s * c, c * c - s * s]])


def _compliance(mat, Vp):
    keep = np.ix_([0, 1, 5], [0, 1, 5])
    return np.linalg.inv(_degraded_composite_stiffness(Vp, (1.0, 1.0, 1.0), mat))[keep]


def _laminate(plies):
    """``A``, the thermal resultant per kelvin, and each ply's ``(Q, T, alpha)``,
    of ``(compliance, angle, thickness, (alpha_1, alpha_2))`` plies."""
    A, thermal, out = np.zeros((3, 3)), np.zeros(3), []
    for S, angle, t, cte in plies:
        Q, T = np.linalg.inv(S), _turn(angle)
        alpha = np.array([cte[0], cte[1], 0.0])
        A += t * T.T @ Q @ T
        thermal += t * T.T @ Q @ alpha
        out.append((Q, T, alpha))
    return A, thermal, out


def _residual(plies):
    """Laminate strain and ply stresses per kelvin, free of resultants."""
    A, thermal, parts = _laminate(plies)
    strain = np.linalg.solve(A, thermal)
    return strain, np.array([Q @ (T @ strain - alpha) for Q, T, alpha in parts])


def _path(mat, angles, Vp, direction, dT, discount, tol=1e-7, collapse=0.5):
    """``(strain, stress)`` at each failure of a proportional in-plane load on
    top of the residual stress of ``dT``: maximum stress, ply discount. The
    strain is from the cooled, undamaged laminate, so it includes what failed
    plies release."""
    S0, t = _compliance(mat, Vp), mat.t_ply
    Xt, Xc, Yt, Yc, S12, _ = failure.degraded_strengths(
        mat, (1.0, 1.0, 1.0), Vp, strength_degradation='empirical')
    fibre, matrix = np.zeros(len(angles), bool), np.zeros(len(angles), bool)
    n = np.asarray(direction, float) / np.linalg.norm(direction)
    held = peak = 0.0
    start = None
    path = []
    for _ in range(6 * len(angles)):
        plies = []
        for k, angle in enumerate(angles):
            S = S0.copy()
            S[0, 0] /= discount.fiber if fibre[k] else 1.0
            S[1, 1] /= discount.matrix if matrix[k] else 1.0
            S[2, 2] /= min(discount.fiber if fibre[k] else 1.0,
                           discount.matrix if matrix[k] else 1.0)
            plies.append((S, angle, t, (mat.alpha_1, mat.alpha_2)))
        A, _, parts = _laminate(plies)
        strain = np.linalg.solve(A, n)
        modulus = 1.0 / (n @ strain * t * len(angles))
        cold, residual = (dT * part for part in _residual(plies))
        start = n @ cold if start is None else start
        released = n @ cold - start
        if peak > 0.0 and (held - released) * modulus < collapse * peak:
            return np.array(path)
        unit = np.array([Q @ T @ strain for Q, T, _ in parts]) / (n @ strain)
        alive = np.column_stack((~fibre, ~matrix, ~(fibre | matrix)))
        if np.abs(unit * alive).max() < 1e-9 * np.abs(unit).max():
            return np.array(path)                 # nothing left that can fail

        def index(level, unit=unit, residual=residual, fibre=fibre, matrix=matrix):
            s1, s2, s12 = (residual + level * unit).T
            s1 = np.where(fibre, 0.0, s1)
            s2 = np.where(matrix, 0.0, s2)
            s12 = np.where(fibre | matrix, 0.0, s12)
            return (np.where(s1 >= 0.0, s1 / Xt, -s1 / Xc),
                    np.maximum(np.where(s2 >= 0.0, s2 / Yt, -s2 / Yc), np.abs(s12) / S12))

        def reached(level):
            f, m = index(level)
            return max(f.max(), m.max()) >= 1.0

        lo, hi = 0.0, 0.0
        if not reached(0.0):
            hi = 1e-4
            while not reached(hi):
                hi *= 2.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if reached(mid) else (mid, hi)
        path.append((hi + released, hi * modulus))
        peak = max(peak, hi * modulus)
        f, m = index(max(held - released, hi) * (1.0 + tol))
        hit = np.maximum(f, m) >= 1.0
        if not hit.any():                         # at no load: the one at its limit
            hit[np.argmax(np.maximum(f, m))] = True
        fibre = fibre | (hit & (f >= m))
        matrix = matrix | (hit & (f < m))
        held = max(held, hi + released)
    raise AssertionError("no collapse")


# ----------------------------------------------------------------------
# The residual state of the in-plane response
# ----------------------------------------------------------------------

class TestResidualState:
    @pytest.mark.parametrize('angles', [CROSS, QI, ANGLE, [0, 45, 90]])
    @pytest.mark.parametrize('Vp', [0.0, 0.03])
    def test_lamination_theory(self, angles, Vp):
        fe = _solver(angles, Vp, nx=3, ny=2)
        response = fe.in_plane(delta_T=-150.0)
        strain, stress = _residual([(_compliance(fe.material, Vp), a, fe.material.t_ply,
                                     (A1, A2)) for a in angles])
        assert response.delta_T == -150.0
        # The shear term is zero by symmetry: round-off of the other two.
        np.testing.assert_allclose(response.thermal_expansion(), strain, rtol=1e-9,
                                   atol=1e-9 * np.abs(strain).max())
        thermal = response._model.units.thermal
        layers = thermal.stress_local.reshape(len(angles), -1, 6)
        scale = np.abs(stress).max()
        for k in range(len(angles)):
            np.testing.assert_allclose(layers[k][:, [0, 1, 5]],
                                       np.broadcast_to(stress[k], (layers.shape[1], 3)),
                                       atol=1e-9 * scale)
        assert np.abs(layers[..., [2, 3, 4]]).max() < 1e-9 * scale

    def test_unidirectional_has_none(self):
        response = _solver([0, 0, 0], 0.02).in_plane(delta_T=-100.0)
        np.testing.assert_allclose(response.thermal_expansion(), [A1, A2, 0.0], atol=1e-15)
        assert np.abs(response._model.units.thermal.stress_local).max() < 1e-12

    def test_hybrid_stack(self):
        carbon = dataclasses.replace(MATERIALS['T700_epoxy'], alpha_1=-0.4e-6, alpha_2=30e-6)
        glass = dataclasses.replace(MATERIALS['glass_epoxy'], alpha_1=7e-6, alpha_2=21e-6)
        stack = PlyStack([glass, carbon, carbon, glass], thicknesses=[0.2, 0.15, 0.15, 0.2])
        pf = PorosityField(stack, 0.0)
        angles = [0, 90, 90, 0]
        mesh = CompositeMesh(pf, stack, nx=2, ny=2, nz=4, ply_angles=angles)
        response = FESolver(mesh, stack, pf, ply_angles=angles).in_plane(delta_T=-120.0)
        plies = [(_compliance(m, 0.0), a, t, (m.alpha_1, m.alpha_2))
                 for m, a, t in zip([glass, carbon, carbon, glass], angles,
                                    [0.2, 0.15, 0.15, 0.2], strict=True)]
        strain, stress = _residual(plies)
        np.testing.assert_allclose(response.thermal_expansion(), strain, rtol=1e-9,
                                   atol=1e-15)
        layers = response._model.units.thermal.stress_local.reshape(4, -1, 6)
        np.testing.assert_allclose(layers[:, 0][:, [0, 1, 5]], stress,
                                   atol=1e-9 * np.abs(stress).max())

    def test_free_of_resultants_with_a_porosity_map(self):
        """The volume average of the in-plane stress is the resultant over
        the thickness: zero, whatever the porosity does in the plane."""
        mat = _ply(CROSS)
        field = PorosityField.from_map(
            mat, PorosityMap.random(50.0, 20.0, 0.03, cov=0.6, correlation_length=8.0,
                                    seed=3))
        mesh = CompositeMesh(field, mat, nx=8, ny=4, nz=4, ply_angles=CROSS)
        fe = FESolver(mesh, mat, field, ply_angles=CROSS)
        response = fe.in_plane(delta_T=-150.0)
        thermal = response._model.units.thermal
        weights = fe.assembler.element_batch().detJ_w
        average = np.einsum('egi,eg->i', thermal.stress_global, weights) / weights.sum()
        assert np.abs(average[[0, 1, 5]]).max() < 1e-9 * np.abs(thermal.stress_global).max()
        # It varies in the plane now, and so does the expansion from the pristine one.
        assert np.ptp(thermal.stress_local.reshape(4, -1, 6)[1, :, 1]) > 0
        assert not np.allclose(response.thermal_expansion(),
                               response.thermal_expansion(pristine=True), rtol=1e-4)

    def test_results_carry_the_residual_stress(self):
        fe = _solver(CROSS, 0.03, nx=3, ny=2)
        plain = fe.in_plane().results(resultants=(100.0, 0.0, 0.0))
        response = fe.in_plane(delta_T=-150.0)
        total = response.results(resultants=(100.0, 0.0, 0.0))
        thermal = response._model.units.thermal
        np.testing.assert_allclose(total.stress_local,
                                   plain.stress_local - 150.0 * thermal.stress_local,
                                   atol=1e-9)
        np.testing.assert_allclose(total.residual_stress_local,
                                   -150.0 * thermal.stress_local)
        assert total.delta_T == -150.0 and total.cte_local[:2] == (A1, A2)
        assert total.load_factor_basis == 'mechanical_with_residual'
        assert plain.load_factor_basis == 'mechanical' and plain.delta_T is None
        assert total.max_failure_index > plain.max_failure_index
        assert 0.0 < total.residual_max_failure_index < 1.0
        # At the load factor the criterion is just met, on top of the residual.
        at_failure = total.residual_stress_local \
            + total.first_ply_failure_load_factor * plain.stress_local
        index = failure.evaluate_failure(
            at_failure, fe.mesh.porosity, fe.mesh.elements, fe.material, (1.0, 1.0, 1.0),
            total.failure_criterion)[0]
        assert index == pytest.approx(1.0, rel=1e-9)
        assert total.first_ply_failure_load_factor < plain.first_ply_failure_load_factor
        # A strain is measured from the cooled laminate.
        strained = response.results(strain=response.strain((100.0, 0.0, 0.0)))
        np.testing.assert_allclose(strained.stress_local, total.stress_local, atol=1e-9)

    def test_summary(self):
        response = _solver(CROSS).in_plane(delta_T=-150.0)
        summary = response.summary()
        assert summary['delta_T_K'] == -150.0
        assert summary['thermal_expansion'] == response.thermal_expansion().tolist()
        assert _solver(CROSS).in_plane().summary()['thermal_expansion'] is None

    @pytest.mark.parametrize('build, kwargs, message', [
        (lambda: _solver(CROSS, mat=dataclasses.replace(
            MATERIALS['T800_epoxy'], n_plies=4)), {'delta_T': -100.0},
         'needs the lamina thermal expansion'),
        (lambda: _solver(CROSS), {'delta_T': True}, 'must be a finite number'),
        (lambda: _solver(CROSS), {'delta_T': float('nan')}, 'must be a finite number')])
    def test_refusals(self, build, kwargs, message):
        with pytest.raises(ValueError, match=message):
            build().in_plane(**kwargs)
        with pytest.raises(ValueError, match=message):
            build().progressive_failure(resultants=(1, 0, 0), **kwargs)

    def test_merged_plies_are_refused(self):
        mat = _ply(QI)
        pf = PorosityField(mat, 0.0)
        mesh = CompositeMesh(pf, mat, nx=2, ny=2, nz=4, ply_angles=QI)
        fe = FESolver(mesh, mat, pf, ply_angles=QI)
        for run in (lambda: fe.in_plane(delta_T=-100.0),
                    lambda: fe.progressive_failure(resultants=(1, 0, 0), delta_T=-100.0)):
            with pytest.raises(ValueError, match='does not resolve the requested'):
                run()

    def test_without_a_delta_T(self):
        response = _solver(CROSS).in_plane()
        assert response.delta_T is None and response._model.units.thermal is None
        with pytest.raises(ValueError, match='needs the thermal solve'):
            response.thermal_expansion()


# ----------------------------------------------------------------------
# First-ply-failure envelope
# ----------------------------------------------------------------------

class TestEnvelope:
    @pytest.mark.parametrize('angles', [CROSS, QI])
    def test_axis_points(self, angles):
        """Each uniaxial point is the first failure of the lamination-theory
        path on top of the residual stress."""
        fe = _solver(angles, 0.03, nx=3, ny=2)
        envelope = fe.failure_envelope(('Nx', 'Ny'), 8, delta_T=-150.0,
                                       failure_criterion='max_stress', region='all')
        thickness = fe.material.t_ply * len(angles)
        for name, direction in (('+Nx', (1, 0, 0)), ('-Nx', (-1, 0, 0)),
                                ('+Ny', (0, 1, 0)), ('-Ny', (0, -1, 0))):
            first = _path(fe.material, angles, 0.03, direction, -150.0, PlyDiscount())[0, 1]
            assert envelope.axes[name]['load'] == pytest.approx(first * thickness, rel=1e-6)
        assert envelope.delta_T == -150.0
        assert 0.0 < envelope.pristine_residual_failure_index \
            < envelope.residual_failure_index < 1.0

    def test_tension_side_shrinks(self):
        fe = _solver(CROSS, 0.03, nx=3, ny=2)
        plain = fe.failure_envelope(('Nx', 'Ny'), 12)
        cooled = fe.failure_envelope(('Nx', 'Ny'), 12, delta_T=-150.0)
        assert plain.delta_T is None and plain.residual_failure_index is None
        assert cooled.axes['+Nx']['load'] < 0.5 * plain.axes['+Nx']['load']
        # The fibres that compression breaks are hardly prestressed, but the
        # criterion that adds the tension across them sees it.
        assert 0.4 < cooled.axes['-Nx']['load'] / plain.axes['-Nx']['load'] < 0.6
        plain, cooled = (fe.failure_envelope(('Nx', 'Ny'), 12, delta_T=dT,
                                             failure_criterion='max_stress')
                         for dT in (None, -150.0))
        assert 0.95 < cooled.axes['-Nx']['load'] / plain.axes['-Nx']['load'] < 1.0
        # Voids cost more of what the residual stress leaves.
        assert cooled.axes['+Nx']['retention'] < plain.axes['+Nx']['retention']

    def test_a_single_ply_has_no_residual_stress(self):
        fe = _solver([0, 0], 0.03, nx=2, ny=2)
        plain = fe.failure_envelope(('Nx', 'Ny'), 8)
        cooled = fe.failure_envelope(('Nx', 'Ny'), 8, delta_T=-200.0)
        np.testing.assert_allclose(cooled.load_factors, plain.load_factors, rtol=1e-9)
        assert cooled.residual_failure_index < 1e-12

    def test_residual_stress_alone_fails_it(self, caplog):
        fe = _solver(CROSS, 0.03, nx=3, ny=2)
        with caplog.at_level(logging.WARNING, logger='porosity_fe_analysis'):
            envelope = fe.failure_envelope(('Nx', 'Ny'), 8, delta_T=-300.0)
        assert 'alone meets the tsai_wu criterion' in caplog.text
        assert envelope.residual_failure_index >= 1.0
        assert np.all(envelope.load_factors == 0.0)

    def test_export(self, tmp_path):
        envelope = _solver(CROSS).failure_envelope(('Nx', 'Nxy'), 8, delta_T=-150.0)
        save_failure_envelope_to_json(envelope, tmp_path / 'envelope.json')
        doc = json.loads((tmp_path / 'envelope.json').read_text())
        jsonschema.validate(doc, json.loads(SCHEMA.read_text()))
        block = doc['failure_envelope']
        assert block['delta_T_K'] == -150.0
        assert block['residual_failure_index'] == envelope.residual_failure_index


# ----------------------------------------------------------------------
# Progressive failure
# ----------------------------------------------------------------------

class TestProgressive:
    @pytest.mark.parametrize('angles', [QI, CROSS, ANGLE, [0, 30, -30, 60]])
    @pytest.mark.parametrize('dT', [-80.0, -150.0, -300.0, 60.0])
    def test_every_step_against_lamination_theory(self, angles, dT):
        for Vp in (0.0, 0.03):
            fe = _solver(angles, Vp)
            for n in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (1, 0.5, 0.2)):
                for discount in (PlyDiscount(), PlyDiscount(0.05, 0.2)):
                    r = fe.progressive_failure(
                        resultants=n, discount=discount, delta_T=dT, reference=False,
                        load_tolerance=1e-7)
                    ref = _path(fe.material, angles, Vp, n, dT, discount)
                    assert r.stop in ('collapsed', 'no_more_failures')
                    assert r.n_steps == len(ref)
                    scale = np.abs(ref).max(axis=0)
                    np.testing.assert_allclose(r.strain, ref[:, 0], rtol=1e-8,
                                               atol=1e-9 * scale[0])
                    np.testing.assert_allclose(r.stress, ref[:, 1], rtol=1e-8,
                                               atol=1e-9 * scale[1])
                    assert r.delta_T == dT

    def test_cracks_earlier_and_breaks_where_it_did(self):
        fe = _solver(QI)
        plain = fe.progressive_failure(resultants=(1, 0, 0))
        cooled = fe.progressive_failure(resultants=(1, 0, 0), delta_T=-150.0)
        assert plain.delta_T is None and cooled.pristine.delta_T == -150.0
        assert cooled.first_ply_stress < 0.5 * plain.first_ply_stress
        # The fibres decide the end, and the residual stress in them is small.
        assert cooled.ultimate_stress == pytest.approx(plain.ultimate_stress, rel=0.02)
        assert cooled.ultimate_mode == 'fiber_t'
        assert cooled.retention == pytest.approx(plain.retention, abs=0.01)

    def test_residual_stress_cracks_it_before_any_load(self, tmp_path):
        r = _solver(CROSS).progressive_failure(resultants=(1, 0, 0), delta_T=-300.0)
        assert r.first_ply_stress == 0.0 and r.strain[0] == 0.0
        assert r.mode[0] == 'matrix_t' and r.reserve == math.inf
        assert r.ultimate_stress > 1000.0
        save_progressive_failure_to_json(r, tmp_path / 'path.json')
        doc = json.loads((tmp_path / 'path.json').read_text())
        jsonschema.validate(doc, json.loads(SCHEMA.read_text()))
        block = doc['progressive_failure']
        assert block['reserve'] is None and block['delta_T_K'] == -300.0
        assert block['pristine']['delta_T_K'] == -300.0

    def test_what_cracked_plies_release(self):
        """Cooling holds the 0 degree plies of a cross ply in compression; once
        the 90 degree ones crack the unloaded laminate is longer by the
        difference of the two thermal strains."""
        fe = _solver(CROSS, 0.0)
        r = fe.progressive_failure(resultants=(1, 0, 0), delta_T=-150.0, reference=False)
        S = _compliance(fe.material, 0.0)
        cracked = S.copy()
        cracked[1, 1] *= 1e3
        cracked[2, 2] *= 1e3
        t, cte = fe.material.t_ply, (A1, A2)
        whole = _residual([(S, a, t, cte) for a in CROSS])[0]
        broken = _residual([(cracked if a == 90 else S, a, t, cte) for a in CROSS])[0]
        assert r.released_strain[0] == 0.0
        assert r.released_strain[1] == pytest.approx(-150.0 * (broken - whole)[0], rel=1e-9)
        assert 2e-4 < r.released_strain[1] < 1e-3
        np.testing.assert_allclose(r.stress, r.modulus * (r.strain - r.released_strain[:-1]))
        x, y = r.curve()
        assert np.all(np.diff(x) >= 0) and y[-1] < 0.5 * y.max()
        plain = fe.progressive_failure(resultants=(1, 0, 0), reference=False)
        assert not plain.released_strain.any()

    def test_nothing_left_after_cooling(self):
        """A cross ply that cooling has cracked all through has no fibres to
        carry a shear."""
        r = _solver(CROSS).progressive_failure(resultants=(0, 0, 1), delta_T=-300.0)
        assert r.stop == 'no_more_failures' and r.ultimate_stress == 0.0
        assert r.reserve == 1.0 and math.isnan(r.retention)
        assert r.summary()['retention'] is None
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            envelope = _solver(CROSS).ultimate_envelope(('Nx', 'Nxy'), 8, delta_T=-300.0)
        json.dumps(envelope.summary(), allow_nan=False)
        # The lowest of the others: fibre compression, exp(-6.9 Vp).
        assert envelope.min_retention()[0] == pytest.approx(math.exp(-6.9 * 0.03), rel=1e-3)

    def test_crack_density(self):
        """Cooling adds to the strain across the fibres, so to the cracks."""
        fe = _solver(CROSS, 0.0)
        plain, cooled = (fe.progressive_failure(
            resultants=(1, 0, 0), matrix_cracking='density', delta_T=dT, reference=False)
            for dT in (None, -150.0))
        assert cooled.first_ply_stress < plain.first_ply_stress
        assert cooled.crack_density.max() > plain.crack_density.max()
        assert cooled.ultimate_stress == pytest.approx(plain.ultimate_stress, rel=0.03)

    def test_the_cracks_of_a_cross_ply_see_the_residual_stress(self):
        """Each time the 90 degree plies crack further, the stress midway
        between their cracks, residual and load together, is their strength."""
        fe = _solver(CROSS, 0.03)
        r = fe.progressive_failure(resultants=(1, 0, 0), matrix_cracking='density',
                                   delta_T=-120.0, reference=False, load_tolerance=1e-9)
        S, t = _compliance(fe.material, 0.03), fe.material.t_ply
        strength = failure.degraded_strengths(
            fe.material, (1.0, 1.0, 1.0), 0.03, strength_degradation='empirical')[2]
        opening, shear = ply_cracking.transfer_rates(fe.material)
        # Up to the first failure of a 0 degree ply.
        steps = int(np.argmax(r.ply_angle != 90))
        assert steps >= 8
        for k in range(steps):
            cracked, midway = S.copy(), 1.0
            if k:
                X = ply_cracking.spacing_at(ply_cracking.LEVEL_RATIO ** k)
                cracked[1, 1] /= ply_cracking.fraction_kept(X)
                cracked[2, 2] /= ply_cracking.fraction_kept(X * shear / opening)
                midway = ply_cracking.midway_over_average(X)
            plies = [(cracked if a == 90 else S, a, t, (A1, A2)) for a in CROSS]
            A, _, parts = _laminate(plies)
            Q, T, _ = parts[1]
            per_stress = (Q @ T @ np.linalg.solve(A, [1.0, 0.0, 0.0]))[1] * 4 * t
            residual = -120.0 * _residual(plies)[1][1, 1]
            assert r.stress[k] == pytest.approx(
                (strength / midway - residual) / per_stress, rel=1e-6)

    def test_coupon_starts_at_first_ply_failure(self):
        """The first step is the first-ply-failure load of ``solve`` with the
        same ``delta_T``: the residual stress of the coupon standing free."""
        fe = _solver(CROSS, 0.03, nx=6, ny=3)
        r = fe.progressive_failure('tension', delta_T=-120.0, load_tolerance=0.05,
                                   reference=False)
        s = fe.solve('tension', failure_criterion='max_stress', applied_strain=0.01,
                     delta_T=-120.0)
        assert r.first_ply_stress == pytest.approx(
            s.first_ply_failure_load_factor * s.effective_modulus * 0.01, rel=1e-9)
        plain = fe.progressive_failure('tension', load_tolerance=0.05, reference=False)
        assert r.first_ply_stress < plain.first_ply_stress
        assert r.stop == 'collapsed' and r.ultimate_stress > r.first_ply_stress

    def test_open_hole_with_a_fracture_energy(self):
        mat = _ply([0, 45, -45, 0], name='IM7_8552_epoxy')
        pf = PorosityField(mat, 0.0)
        angles = [0, 45, -45, 0]
        mesh = CompositeMesh.for_open_hole(pf, mat, ply_angles=angles, n_circumferential=4,
                                           n_radial=4, length=54.0, band_width=1.0)
        fe = FESolver(mesh, mat, pf, ply_angles=angles)
        plain, cooled = (fe.progressive_failure(
            'tension', fiber_fracture_energy=81.5, load_tolerance=0.05, reference=False,
            delta_T=dT) for dT in (None, -150.0))
        assert cooled.first_ply_stress < plain.first_ply_stress
        assert cooled.stop == 'collapsed' and cooled.damage[:, 0].any()
        assert cooled.ultimate_stress == pytest.approx(plain.ultimate_stress, rel=0.1)

    def test_ultimate_envelope(self):
        fe = _solver(CROSS)
        envelope = fe.ultimate_envelope(('Nx', 'Ny'), 8, delta_T=-150.0)
        path = fe.progressive_failure(resultants=(1, 0, 0), delta_T=-150.0)
        assert envelope.delta_T == -150.0 and envelope.summary()['delta_T_K'] == -150.0
        assert envelope.axes['+Nx']['load'] == pytest.approx(
            path.ultimate_stress * path.thickness)
        assert envelope.axes['+Nx']['first_ply_load'] == pytest.approx(
            path.first_ply_stress * path.thickness)
        assert fe.ultimate_envelope(('Nx', 'Ny'), 8).delta_T is None

    def test_reserve_of_an_envelope_cracked_by_cooling(self):
        envelope = _solver(CROSS).ultimate_envelope(('Nx', 'Ny'), 8, delta_T=-300.0)
        assert np.all(envelope.first_ply_load_factors == 0.0)
        assert np.all(np.isinf(envelope.reserve))
        assert envelope.summary()['reserve'] == [None] * 8


class TestApp:
    """The app's panels carry the residual stress of the analysis they study."""

    def _result(self, **overrides):
        pytest.importorskip('streamlit')
        from porosity_app import runners
        return runners, runners.run_analysis({
            'material_name': 'AS4_3501_6_epoxy', 'angles': [0.0, 90.0, 90.0, 0.0],
            'n_plies': 4, 't_ply': 0.2, 'Vp': 2.0, 'distribution': 'uniform',
            'cluster_location': 'midplane', 'void_shape': 'spherical',
            'loading_mode': 'tension', 'nx': 6, 'ny': 3, 'nz': 4, **overrides})

    def test_both_panels(self):
        runners, result = self._result(thermal_mode='combined', delta_T=-100.0)
        from porosity_app import summaries
        envelope = runners.run_envelope(result, 'Nx-Ny')
        path = runners.run_progressive(result, 'tension')
        assert envelope['envelope'].delta_T == path.delta_T == -100.0
        assert 'residual stress of the -100 K' in summaries.envelope_summary(envelope)[2]
        assert 'let go of their share' in summaries.progressive_summary(path)[2]

    def test_off_by_default(self):
        runners, result = self._result(delta_T=-100.0)
        from porosity_app import summaries
        out = runners.run_envelope(result, 'Nx-Ny')
        assert out['envelope'].delta_T is None
        assert 'residual stress' not in summaries.envelope_summary(out)[2]
        assert runners.run_progressive(result, 'tension').delta_T is None


def test_figures_name_the_temperature_change():
    import matplotlib.pyplot as plt

    from porosity_fe import FEVisualizer
    fe = _solver(CROSS)
    for figure in (
            FEVisualizer.plot_failure_envelope(
                fe.failure_envelope(('Nx', 'Ny'), 8, delta_T=-150.0)),
            FEVisualizer.plot_progressive_failure(
                fe.progressive_failure(resultants=(1, 0, 0), delta_T=-150.0)),
            FEVisualizer.plot_ultimate_envelope(
                fe.ultimate_envelope(('Nx', 'Ny'), 8, delta_T=-150.0))):
        texts = [x.get_text() for x in [*figure.texts, *figure.axes[0].texts]]
        assert any('residual stress of -150 K' in x for x in texts)
        plt.close(figure)
