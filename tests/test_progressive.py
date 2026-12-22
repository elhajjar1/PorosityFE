"""Progressive failure (``FESolver.progressive_failure``,
``FESolver.ultimate_envelope``, ``porosity_fe.fe.progressive``).

Checked against an independent lamination-theory ply-discount calculation,
which the model reduces to when porosity does not vary in the plane.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from porosity_fe import (
    FORMAT_PROGRESSIVE_FAILURE,
    MATERIALS,
    CompositeMesh,
    Delamination,
    FESolver,
    FEVisualizer,
    PlyDiscount,
    PlyStack,
    PorosityField,
    PorosityMap,
    load_results_from_json,
    progressive_failure,
    save_progressive_failure_to_json,
    ultimate_envelope,
)
from porosity_fe.fe import batch, failure, progressive
from porosity_fe.homogenization import _degraded_composite_stiffness

QI = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
CROSS = [0.0, 90.0, 90.0, 0.0]
_SCHEMA = json.loads((Path(__file__).resolve().parent.parent / 'validation' / 'schemas'
                      / 'porosity_results_schema.json').read_text(encoding='utf-8'))


def _ply(angles, name='T800_epoxy', **changes):
    return dataclasses.replace(MATERIALS[name], n_plies=len(angles), **changes)


def _solver(angles, Vp=0.03, nx=1, ny=1, mat=None, rule='empirical', **field):
    mat = _ply(angles) if mat is None else mat
    pf = PorosityField(mat, Vp, **field)
    mesh = CompositeMesh(pf, mat, nx=nx, ny=ny, nz=len(angles), ply_angles=angles)
    return FESolver(mesh, mat, pf, ply_angles=angles, strength_degradation=rule)


# ----------------------------------------------------------------------
# Lamination theory with ply discount, written apart from the package
# ----------------------------------------------------------------------

def _clt_path(mat, angles, Vp, direction, discount, criterion, tol=1e-7, collapse=0.5):
    """``(strain, stress)`` of each failure of a proportional in-plane load."""
    t, plane = mat.t_ply, np.ix_([0, 1, 5], [0, 1, 5])
    S0 = np.linalg.inv(_degraded_composite_stiffness(Vp, (1.0, 1.0, 1.0), mat))[plane]
    Xt, Xc, Yt, Yc, S12, S23 = failure.degraded_strengths(
        mat, (1.0, 1.0, 1.0), Vp, strength_degradation='empirical')
    fibre, matrix = np.zeros(len(angles), bool), np.zeros(len(angles), bool)
    n = np.asarray(direction, float) / np.linalg.norm(direction)
    held = peak = 0.0
    path = []
    for _ in range(4 * len(angles)):
        A, plies = np.zeros((3, 3)), []
        for k, angle in enumerate(angles):
            S = S0.copy()
            S[0, 0] /= discount.fiber if fibre[k] else 1.0
            S[1, 1] /= discount.matrix if matrix[k] else 1.0
            S[2, 2] /= min(discount.fiber if fibre[k] else 1.0,
                           discount.matrix if matrix[k] else 1.0)
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            T = np.array([[c * c, s * s, s * c], [s * s, c * c, -s * c],
                          [-2 * s * c, 2 * s * c, c * c - s * s]])
            Q = np.linalg.inv(S)
            A += t * T.T @ Q @ T
            plies.append(Q @ T)
        strain = np.linalg.solve(A, n)
        modulus = 1.0 / (n @ strain * t * len(angles))
        if path and held * modulus < collapse * peak:
            return np.array(path)
        unit = np.array([q @ strain for q in plies]) / (n @ strain)

        def index(level, unit=unit, fibre=fibre, matrix=matrix):
            s1, s2, s12 = (level * unit).T
            s1 = np.where(fibre, 0.0, s1)
            s2 = np.where(matrix, 0.0, s2)
            s12 = np.where(fibre | matrix, 0.0, s12)
            ratio = np.where(s1 >= 0.0, s1 / Xt, -s1 / Xc)
            if criterion == 'max_stress':
                return ratio, np.maximum(np.where(s2 >= 0.0, s2 / Yt, -s2 / Yc),
                                         np.abs(s12) / S12), ratio
            shear = (s12 / S12) ** 2
            return (np.where(s1 >= 0.0, ratio ** 2 + shear, ratio ** 2),
                    np.where(s2 >= 0.0, (s2 / Yt) ** 2 + shear,
                             ((Yc / (2 * S23)) ** 2 - 1.0) * s2 / Yc
                             + (s2 / (2 * S23)) ** 2 + shear), ratio)

        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if max(index(mid)[0].max(), index(mid)[1].max()) >= 1.0:
                hi = mid
            else:
                lo = mid
        path.append((hi, hi * modulus))
        peak = max(peak, hi * modulus)
        f, m, ratio = index(max(held, hi) * (1.0 + tol))
        hit = np.maximum(f, m) >= 1.0
        breaks = hit & (f >= m)
        if criterion == 'hashin':
            breaks &= ratio ** 2 >= 0.5 * np.maximum(f, m)
        fibre = fibre | breaks
        matrix = matrix | (hit & ~breaks)
        held = max(held, hi)
    raise AssertionError("no collapse")


class TestLaminationTheory:
    @pytest.mark.parametrize('criterion', ['max_stress', 'hashin'])
    @pytest.mark.parametrize('angles', [QI, CROSS, [45.0, -45.0, -45.0, 45.0],
                                        [0.0, 30.0, -30.0, 60.0], [0.0, 0.0, 90.0, 45.0]])
    def test_every_step_of_the_load_path(self, criterion, angles):
        """The same failures at the same loads, step for step."""
        for Vp in (0.0, 0.03):
            fe = _solver(angles, Vp)
            for n in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (1, 0.5, 0.2), (-1, 0.6, -0.4)):
                for discount in (PlyDiscount(), PlyDiscount(0.05, 0.2)):
                    r = fe.progressive_failure(
                        resultants=n, discount=discount, failure_criterion=criterion,
                        reference=False, load_tolerance=1e-7)
                    ref = _clt_path(fe.material, angles, Vp, n, discount, criterion)
                    assert r.stop == 'collapsed' and r.n_steps == len(ref)
                    np.testing.assert_allclose(r.strain, ref[:, 0], rtol=1e-9)
                    np.testing.assert_allclose(r.stress, ref[:, 1], rtol=1e-9)

    def test_quasi_isotropic_tension(self):
        """What the first ply leaves: the 90s crack, then the 45s, and the
        fibres carry on to their own strength."""
        r = _solver(QI).progressive_failure(resultants=(1, 0, 0))
        assert r.mode == ('matrix_t', 'matrix_t', 'fiber_t') or \
            r.mode == ('matrix_t', 'shear', 'fiber_t')
        assert r.ply_angle.tolist() == [90.0, r.ply_angle[1], 0.0]
        assert abs(r.ply_angle[1]) == 45.0
        assert r.n_failed.tolist() == [[0, 2, 0], [0, 4, 0], [2, 0, 0]]
        assert r.ultimate_step == 2 and r.ultimate_mode == 'fiber_t'
        assert round(r.first_ply_stress) == 372 and round(r.ultimate_stress) == 831
        assert r.reserve == pytest.approx(831 / 372, rel=2e-3)
        # The last fibres break near the strain of the ply's own strength.
        strength = failure.degraded_strengths(
            _ply(QI), (1, 1, 1), 0.03, strength_degradation='empirical')[0]
        assert r.ultimate_strain == pytest.approx(strength / _ply(QI).E11, rel=0.01)
        assert r.retention == pytest.approx(0.890, abs=1e-3)
        assert r.damage[:, progressive._MATRIX].sum() == 6           # before the last step
        assert not r.damage[:, progressive._FIBER].any()

    def test_a_cracked_ply_costs_what_its_modulus_carried(self):
        """[0/90/90/0] after the 90s crack: the modulus is the 0 plies'."""
        fe = _solver(CROSS, 0.0)
        r = fe.progressive_failure(resultants=(1, 0, 0))
        mat = fe.material
        assert r.modulus[1] == pytest.approx(0.5 * mat.E11, rel=0.01)
        assert r.modulus[0] - r.modulus[1] == pytest.approx(0.5 * mat.E22, rel=0.1)


# ----------------------------------------------------------------------
# The failed ply
# ----------------------------------------------------------------------

class TestDiscountedStiffness:
    def test_moduli(self):
        mat = MATERIALS['T800_epoxy']
        C = mat.get_stiffness_matrix()
        kept = np.array([1.0, 0.2, 1.0, 0.2, 1.0, 0.2])
        S, S0 = np.linalg.inv(batch.discounted_stiffness(C, kept)), np.linalg.inv(C)
        np.testing.assert_allclose(np.diag(S), np.diag(S0) / kept, rtol=1e-10)
        np.testing.assert_allclose(S - np.diag(np.diag(S)), S0 - np.diag(np.diag(S0)),
                                   atol=1e-18)
        assert batch.discounted_stiffness(C, np.ones(6)) is C
        for fractions in (np.full(6, 1e-9), kept):
            D = batch.discounted_stiffness(C, fractions)
            np.testing.assert_array_equal(D, D.T)
            assert np.linalg.eigvalsh(D).min() > 0.0

    def test_the_assembler_uses_it(self):
        """In the stiffness matrix and in the recovered stresses, and in the
        cache key; the per-element reference has no such stiffness."""
        fe = _solver(CROSS, 0.02, nx=2, ny=2)
        plain = fe.assembler.stiffness()
        kept = np.ones((fe.mesh.n_elements, 6))
        fe.assembler._ply_retention = kept
        np.testing.assert_allclose((fe.assembler.stiffness() - plain).data, 0.0, atol=1e-9)
        kept = kept.copy()
        kept[0] = 0.5
        fe.assembler._ply_retention = kept
        changed = fe.assembler.stiffness()
        assert abs(changed - plain).max() > 1.0
        # Element 0 is a 0 degree ply: E11 = 1 / S11 in both frames.
        def modulus(solver):
            return 1.0 / np.linalg.inv(solver.assembler.element_batch().C[0, 0])[0, 0]
        assert modulus(fe) == pytest.approx(
            0.5 * modulus(_solver(CROSS, 0.02, nx=2, ny=2)), rel=1e-10)
        with pytest.raises(NotImplementedError, match="no failed-ply stiffness"):
            fe.assembler.create_element(0)
        fe.assembler._ply_retention = None
        assert abs(fe.assembler.stiffness() - plain).max() == 0.0
        fe.assembler._ply_retention = np.zeros((fe.mesh.n_elements, 6))
        with pytest.raises(ValueError, match="fractions in"):
            fe.assembler.stiffness()

    @pytest.mark.parametrize('bad', [0.0, -0.1, 1.5, float('nan'), True, '0.1'])
    def test_fractions_are_checked(self, bad):
        with pytest.raises(ValueError, match="PlyDiscount.matrix"):
            PlyDiscount(matrix=bad)

    def test_which_moduli_go(self):
        """Table 3 of NASA/TP-1999-209107, with the third direction."""
        names = ('E11', 'E22', 'E33', 'G23', 'G13', 'G12')
        lost = {mode: {names[k] for k in np.flatnonzero(row)}
                for mode, row in zip(progressive.DAMAGE_MODES, progressive._LOST, strict=True)}
        assert lost == {'fiber': {'E11', 'G12', 'G13'}, 'matrix': {'E22', 'G12', 'G23'},
                        'interlaminar': {'E33', 'G13', 'G23'}}


# ----------------------------------------------------------------------
# Which failure it is
# ----------------------------------------------------------------------

class TestAttribution:
    def _kind(self, criterion, stress, damage=None):
        fe = _solver(CROSS, 0.0)
        model = progressive._DamagedModel(fe, fe.mesh, PlyDiscount(), 'direct', 1e-9)
        n = fe.mesh.n_elements
        field = np.zeros((n, 8, 6))
        field[0] = stress
        state = np.zeros((n, 3), dtype=bool)
        if damage is not None:
            state[0, damage] = True
        damage = dataclasses.replace(progressive._Damage.none(n), failed=state)
        hit, kind, _, mode = progressive._failures(model, field, damage, criterion)
        assert hit[0] and not hit[1:].any()
        return progressive.DAMAGE_MODES[kind[0]], mode[0]

    @pytest.mark.parametrize('criterion', progressive.PROGRESSIVE_CRITERIA)
    def test_each_mode(self, criterion):
        m = MATERIALS['T800_epoxy']
        axes = 1.001 * np.eye(6)
        assert self._kind(criterion, m.sigma_1t * axes[0])[0] == 'fiber'
        assert self._kind(criterion, -m.sigma_1c * axes[0])[0] == 'fiber'
        assert self._kind(criterion, m.sigma_2t * axes[1])[0] == 'matrix'
        assert self._kind(criterion, -m.sigma_2c * axes[1])[0] == 'matrix'
        # Pure shear breaks no fibres, though a fibre mode is at 1 too.
        assert self._kind(criterion, m.tau_12 * axes[5])[0] == 'matrix'

    def test_shear_with_fibre_stress(self):
        m = MATERIALS['T800_epoxy']
        mostly_shear = np.array([0.6 * m.sigma_1t, 0, 0, 0, 0, 0.85 * m.tau_12])
        mostly_fibre = np.array([0.8 * m.sigma_1t, 0, 0, 0, 0, 0.65 * m.tau_12])
        assert self._kind('hashin', mostly_shear) == ('matrix', 'fiber_t')
        assert self._kind('hashin', mostly_fibre) == ('fiber', 'fiber_t')
        kink = np.array([-0.4 * m.sigma_1c, 0, 0, 0, 0, 0.9 * m.tau_12])
        assert self._kind('larc04', kink)[0] == 'matrix'
        kink = np.array([-0.8 * m.sigma_1c, 0, 0, 0, 0, 0.7 * m.tau_12])
        assert self._kind('larc04', kink)[0] == 'fiber'

    def test_hashin_shear_slot_is_not_a_failure(self):
        """The slot is information, not a mode: transverse compression holds
        the matrix mode below 1 at a shear above S_12."""
        fe = _solver(CROSS, 0.0)
        model = progressive._DamagedModel(fe, fe.mesh, PlyDiscount(), 'direct', 1e-9)
        m = MATERIALS['T800_epoxy']
        field = np.zeros((fe.mesh.n_elements, 8, 6))
        # A little fibre compression, or fibre tension would see the shear.
        field[0] = -1.0, -0.2 * m.sigma_2c, 0.0, 0.0, 0.0, 1.01 * m.tau_12
        hit = progressive._failures(
            model, field, progressive._Damage.none(fe.mesh.n_elements), 'hashin')[0]
        assert not hit.any()

    def test_what_is_left_after_a_matrix_failure(self):
        """sigma_33 enters the matrix mode of maximum stress: in a ply whose
        matrix has failed it is an interlaminar failure."""
        m = MATERIALS['T800_epoxy']
        peel = 1.01 * m.sigma_2t * np.eye(6)[2]
        assert self._kind('max_stress', peel)[0] == 'matrix'
        assert self._kind('max_stress', peel, progressive._MATRIX)[0] == 'interlaminar'
        assert self._kind('hashin', peel)[0] == 'interlaminar'

    def test_hashin_is_low_where_shear_joins_tension(self):
        """The reason maximum stress is the default; LaRC04 agrees with it."""
        fe = _solver(QI)
        found = {c: fe.progressive_failure(resultants=(1, 0, 0.4), failure_criterion=c,
                                           reference=False).ultimate_stress
                 for c in progressive.PROGRESSIVE_CRITERIA}
        assert found['larc04'] == pytest.approx(found['max_stress'], rel=0.02)
        assert found['hashin'] < 0.8 * found['max_stress']


# ----------------------------------------------------------------------
# The path, its options and its end
# ----------------------------------------------------------------------

class TestPath:
    def test_the_column_stands_for_the_mesh(self, monkeypatch):
        """In-plane loads on a field that does not vary in the plane are
        followed on one column of elements: the same result."""
        for field in ({}, {'distribution': 'clustered'}):
            fe = _solver(QI, 0.03, nx=3, ny=2, **field)
            quick = fe.progressive_failure(resultants=(1, 0.2, 0.1))
            assert progressive._column(fe.mesh).n_elements == 8
            with monkeypatch.context() as patch:
                patch.setattr(progressive, '_column', lambda mesh: None)
                full = fe.progressive_failure(resultants=(1, 0.2, 0.1))
            np.testing.assert_allclose(quick.stress, full.stress, rtol=1e-10)
            np.testing.assert_array_equal(quick.damage, full.damage)
            np.testing.assert_array_equal(quick.n_failed, full.n_failed)
            np.testing.assert_array_equal(quick.ply_angle, full.ply_angle)
            assert quick.retention == pytest.approx(full.retention, rel=1e-10)

    def test_no_column_where_something_varies(self):
        mat = _ply(CROSS)
        pf = PorosityField.from_map(mat, PorosityMap(
            [0.0, 20.0, 30.0, 50.0], [0.0, 20.0], [[0.02] * 2] * 2 + [[0.05] * 2] * 2))
        mesh = CompositeMesh(pf, mat, nx=6, ny=3, nz=4, ply_angles=CROSS)
        assert progressive._column(mesh) is None
        fe = FESolver(mesh, mat, pf, ply_angles=CROSS, strength_degradation='empirical')
        r = fe.progressive_failure(resultants=(1, 0, 0), load_tolerance=0.05)
        uniform = _solver(CROSS, float(np.mean(mesh.porosity))).progressive_failure(
            resultants=(1, 0, 0))
        assert r.retention < uniform.retention          # the worst half governs
        assert _solver(CROSS).mesh is not None and progressive._column(
            _solver(CROSS).mesh) is None                # one column already
        assert progressive._column(CompositeMesh.for_open_hole(
            PorosityField(mat, 0.0), mat, ply_angles=CROSS, n_radial=2,
            n_circumferential=4)) is None

    @pytest.mark.parametrize('loading', ['tension', 'compression', 'shear'])
    def test_coupon_starts_at_first_ply_failure(self, loading):
        """The first step is the first-ply-failure load of ``solve``."""
        fe = _solver(CROSS, 0.03, nx=6, ny=3)
        r = fe.progressive_failure(loading, load_tolerance=0.05, reference=False)
        s = fe.solve(loading, failure_criterion='max_stress',
                     applied_strain=-0.01 if loading == 'compression' else 0.01)
        assert r.first_ply_stress == pytest.approx(
            s.first_ply_failure_load_factor * s.effective_modulus * 0.01, rel=1e-9)
        assert r.ultimate_stress >= r.first_ply_stress and r.stop == 'collapsed'
        assert r.pristine is None and r.retention is None
        assert r.loading == loading and r.direction is None
        assert r.ultimate_resultants is None

    def test_free_edges_need_the_matrix(self):
        """Fibres that end at a free edge are loaded through the matrix, so
        the ultimate load of a quasi-isotropic coupon rests on the stiffness
        a cracked ply keeps; with gripped edges it does not."""
        fe = _solver(QI, 0.03, nx=8, ny=4)

        def ultimate(keep, **kw):
            return progressive_failure(fe, discount=PlyDiscount(matrix=keep),
                                       load_tolerance=0.05, reference=False,
                                       **kw).ultimate_stress

        full, some = ultimate(1e-3, loading='tension'), ultimate(0.2, loading='tension')
        assert full == pytest.approx(632.0, rel=0.02) and some > 1.25 * full
        gripped = ultimate(1e-3, resultants=(1, 0, 0))
        assert gripped > 1.25 * full
        assert ultimate(0.2, resultants=(1, 0, 0)) == pytest.approx(gripped, rel=0.04)

    def test_open_hole(self):
        """The mesh around a hole: failure starts at its edge, and the
        ultimate load is above the first failure."""
        mat = _ply(CROSS)
        pf = PorosityField(mat, 0.02)
        mesh = CompositeMesh.for_open_hole(pf, mat, ply_angles=CROSS, n_radial=4,
                                           n_circumferential=8)
        fe = FESolver(mesh, mat, pf, ply_angles=CROSS, strength_degradation='empirical')
        r = fe.progressive_failure('tension', load_tolerance=0.1, reference=False)
        centre = mesh.nodes[mesh.elements[r.element[0]]].mean(axis=0)
        distance = np.hypot(centre[0] - 0.5 * mesh.L_x, centre[1] - 0.5 * mesh.L_y)
        assert distance < 1.6 * mesh.open_hole_geometry.radius
        assert r.reserve > 1.2 and r.stop == 'collapsed'

    def test_pristine_model_is_its_own_reference(self):
        r = _solver(QI, 0.0).progressive_failure(resultants=(1, 0, 0))
        assert r.retention == 1.0 and r.pristine.pristine is None
        json.dumps(r.summary())

    def test_the_solver_is_left_alone(self):
        fe = _solver(CROSS, 0.03, nx=4, ny=2)
        before = fe.solve('tension')
        K, nodes = fe.assembler.stiffness(), fe.mesh.nodes.copy()
        fe.progressive_failure('tension', load_tolerance=0.1)
        fe.progressive_failure(resultants=(0, 1, 0))
        assert fe.assembler._ply_retention is None and fe.assembler.stiffness() is K
        np.testing.assert_array_equal(fe.mesh.nodes, nodes)
        np.testing.assert_array_equal(fe.solve('tension').stress_local, before.stress_local)

    def test_iterative_solver(self):
        fe = _solver(CROSS, 0.03, nx=4, ny=2)
        a = fe.progressive_failure('tension', reference=False, load_tolerance=0.05)
        b = fe.progressive_failure('tension', reference=False, load_tolerance=0.05,
                                   solver='cg', rtol=1e-8)
        # The solver's tolerance on equations a thousand times softer in places.
        assert b.ultimate_stress == pytest.approx(a.ultimate_stress, rel=1e-4)

    def test_max_steps_is_a_lower_bound(self, caplog):
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            r = _solver(QI).progressive_failure(resultants=(1, 0, 0), max_steps=1,
                                                reference=False)
        assert r.stop == 'max_steps' and r.n_steps == 1
        assert "the ultimate load is a lower bound" in caplog.text
        x, y = r.curve()
        assert len(x) == 2 and y[-1] == r.first_ply_stress

    def test_no_more_failures(self):
        """A laminate squeezed in its plane under LaRC04 with fibres that
        cannot break: nothing is left to fail before it collapses."""
        strong = _ply(CROSS, sigma_1t=1e9)
        r = _solver(CROSS, 0.0, mat=strong).progressive_failure(
            resultants=(1, 1, 0), reference=False)
        assert r.stop in ('no_more_failures', 'collapsed')
        assert math.isfinite(r.ultimate_stress)

    def test_curve(self):
        r = _solver(QI).progressive_failure(resultants=(1, 0, 0))
        x, y = r.curve()
        assert x[0] == y[0] == 0.0 and np.all(np.diff(x) >= 0.0)
        assert y.max() == r.ultimate_stress
        assert y[-1] == pytest.approx(r.ultimate_strain * r.residual_modulus)
        assert y[-1] < r.collapse * r.ultimate_stress
        drop = np.flatnonzero(np.diff(x) == 0.0)
        assert drop.size == r.n_steps and np.all(np.diff(y)[drop] < 0.0)

    def test_hybrid_stack(self):
        """Each ply fails at its own material's strengths: glass carries on
        after the carbon plies have broken only if it can carry the load."""
        carbon, glass = MATERIALS['T700_epoxy'], MATERIALS['glass_epoxy']
        stack = PlyStack([glass, carbon, carbon, glass], 0.2)
        angles = [0.0] * 4
        pf = PorosityField(stack, 0.0)
        mesh = CompositeMesh(pf, stack, nx=2, ny=2, nz=4, ply_angles=angles)
        fe = FESolver(mesh, stack, pf, ply_angles=angles)
        r = fe.progressive_failure(resultants=(1, 0, 0))
        carbon_strain, glass_strain = (m.sigma_1t / m.E11 for m in (carbon, glass))
        assert r.strain[0] == pytest.approx(min(carbon_strain, glass_strain), rel=0.01)
        assert set(mesh.elem_material_ids[r.damage[:, 0]]) <= {0, 1}

    @pytest.mark.parametrize('kwargs, message', [
        ({}, "either loading="),
        ({'loading': 'tension', 'resultants': (1, 0, 0)}, "either loading="),
        ({'loading': 'ilss'}, "follows the load cases"),
        ({'resultants': (0, 0, 0)}, "not all zero"),
        ({'resultants': (1, 0)}, "three finite numbers"),
        ({'resultants': 'x'}, "three finite numbers"),
        ({'loading': 'tension', 'failure_criterion': 'tsai_wu'}, "says which mode fails"),
        ({'loading': 'tension', 'collapse': 1.0}, "collapse must be"),
        ({'loading': 'tension', 'load_tolerance': 0.5}, "load_tolerance must be"),
        ({'loading': 'tension', 'max_steps': 0}, "max_steps must be"),
        ({'loading': 'tension', 'max_steps': True}, "max_steps must be"),
        ({'loading': 'tension', 'discount': PlyDiscount(matrix=0.5)}, "below collapse"),
    ])
    def test_refusals(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            _solver(CROSS).progressive_failure(**kwargs)

    def test_leftover_stiffness_would_carry_any_load(self):
        """Why the fractions must stay below ``collapse``: an angle-ply that
        kept half its matrix would reach its fibres' strength."""
        fe = _solver([45.0, -45.0, -45.0, 45.0])
        honest = fe.progressive_failure(resultants=(1, 0, 0), reference=False)
        assert honest.reserve == 1.0
        fooled = fe.progressive_failure(resultants=(1, 0, 0), reference=False, collapse=0.6,
                                        discount=PlyDiscount(matrix=0.59))
        assert fooled.ultimate_stress < 20.0 * honest.ultimate_stress

    def test_delaminated_and_empty_models_are_refused(self):
        mat = _ply(CROSS)
        pf = PorosityField(mat, 0.0)
        mesh = CompositeMesh(pf, mat, nx=6, ny=3, nz=4, ply_angles=CROSS,
                             delaminations=Delamination(1, 'rectangle', center=(25.0, 10.0),
                                                        half_size=(10.0, 5.0)))
        fe = FESolver(mesh, mat, pf, ply_angles=CROSS)
        for run in (lambda: fe.progressive_failure('tension'),
                    lambda: fe.ultimate_envelope()):
            with pytest.raises(ValueError, match="does not follow a delamination"):
                run()
        empty = _solver(CROSS, 0.0, nx=2, ny=2)
        empty.mesh.void_elements = np.arange(empty.mesh.n_elements)
        empty.mesh.void_element_set = set(range(empty.mesh.n_elements))
        with pytest.raises(ValueError, match="Nothing in the model can fail"):
            empty.progressive_failure('tension', reference=False)


# ----------------------------------------------------------------------
# Envelope, export, figures
# ----------------------------------------------------------------------

class TestEnvelope:
    @pytest.fixture(scope='class')
    @staticmethod
    def envelope():
        return _solver(QI).ultimate_envelope('Nx-Nxy', 24)

    def test_points_are_load_paths(self, envelope):
        assert envelope.angles.size == 24 and np.all(np.diff(envelope.angles) > 0.0)
        fe = _solver(QI)
        for k in (0, 5, 13, 20):
            n = np.zeros(3)
            n[[0, 2]] = envelope.points[k]
            r = fe.progressive_failure(resultants=n)
            np.testing.assert_allclose(r.ultimate_resultants, n, rtol=1e-9, atol=1e-6)
            assert envelope.retention[k] == pytest.approx(r.retention, rel=1e-9)
            assert envelope.reserve[k] == pytest.approx(r.reserve, rel=1e-9)
            assert envelope.mode[k] == r.ultimate_mode

    def test_against_the_first_ply_envelope(self, envelope):
        """Where a path starts is where the first-ply-failure envelope is."""
        first = _solver(QI).failure_envelope('Nx-Nxy', 8, failure_criterion='max_stress',
                                             region='all')
        for name, point in envelope.axes.items():
            assert point['first_ply_load'] == pytest.approx(first.axes[name]['load'],
                                                            rel=1e-9)
            assert point['load'] >= point['first_ply_load']
        assert np.all(envelope.reserve >= 1.0) and envelope.reserve.max() > 2.0
        lowest, angle = envelope.min_retention()
        assert lowest == envelope.retention.min() and 0.0 <= angle < 360.0

    def test_symmetric_in_shear(self, envelope):
        """A quasi-isotropic laminate does not know the sign of the shear."""
        up = {round(float(np.degrees(a)), 3): v
              for a, v in zip(envelope.angles, envelope.load_factors, strict=True)}
        for angle, load in up.items():
            assert up.get(round((360.0 - angle) % 360.0, 3), load) == pytest.approx(load)

    def test_export_and_figures(self, envelope, tmp_path):
        path = _solver(QI).progressive_failure(resultants=(1, 0, 0))
        for result, key in ((path, 'progressive_failure'), (envelope, 'ultimate_envelope')):
            save_progressive_failure_to_json(result, tmp_path / f'{key}.json')
            doc = load_results_from_json(tmp_path / f'{key}.json')
            raw = json.loads((tmp_path / f'{key}.json').read_text(encoding='utf-8'))
            jsonschema.validate(raw, _SCHEMA)
            assert raw['format'] == FORMAT_PROGRESSIVE_FAILURE and key in raw and doc
        import matplotlib.pyplot as plt
        fig = FEVisualizer.plot_progressive_failure(path)
        ax = fig.axes[0]
        assert ax.get_title(loc='left') == "Progressive failure, tension along x"
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "Pristine laminate", "With porosity", "First failure", "Ultimate load"]
        plt.close(fig)
        fig = FEVisualizer.plot_ultimate_envelope(envelope, stress=True)
        assert "a failed ply keeps 0.001" in fig.axes[0].texts[0].get_text()
        plt.close(fig)

    def test_figures_of_the_other_loads(self, tmp_path):
        import matplotlib.pyplot as plt
        fe = _solver(CROSS, 0.0)
        for n, title in (((-1, 0, 0), "compression along x"), ((0, 1, 0), "tension along y"),
                         ((0, 0, 1), "in-plane shear"), ((1, 1, 0), "$N$ along (0.71, 0.71, 0)")):
            r = fe.progressive_failure(resultants=n, discount=PlyDiscount(0.01, 0.2))
            fig = FEVisualizer.plot_progressive_failure(r, tmp_path / 'p.png')
            assert (tmp_path / 'p.png').stat().st_size > 0
            if fig is not None:
                assert fig.axes[0].get_title(loc='left').endswith(title)
            plt.close('all')
        r = fe.progressive_failure('compression')
        fig = FEVisualizer.plot_progressive_failure(r)
        assert fig.axes[0].get_title(loc='left').endswith("coupon in compression")
        env = fe.ultimate_envelope('Nx-Ny', 8)
        FEVisualizer.plot_ultimate_envelope(env)
        plt.close('all')
        np.testing.assert_array_equal(env.retention, 1.0)

    @pytest.mark.parametrize('n', [4, 8.5, True])
    def test_direction_count(self, n):
        with pytest.raises(ValueError, match="n_directions must be"):
            ultimate_envelope(_solver(CROSS), 'Nx-Ny', n)
