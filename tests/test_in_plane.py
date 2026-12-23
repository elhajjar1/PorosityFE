"""Combined in-plane loading of the FE model (``FESolver.in_plane``) and
first-ply-failure envelopes (``InPlaneResponse.failure_envelope``).

With porosity that does not vary in the plane the model is lamination
theory, so the stiffness, the ply stresses and the envelopes have closed
forms to check against: the CLT ``A`` matrix, the maximum-stress rectangle
and the Tsai-Wu ellipse of a unidirectional ply.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FailureEnvelope,
    FESolver,
    InPlaneResponse,
    PlyStack,
    PorosityField,
    PorosityMap,
    in_plane_response,
)
from porosity_fe.fe import failure
from porosity_fe.fe.in_plane import ENVELOPE_PLANES, IN_PLANE_RESULTANTS
from porosity_fe.homogenization import _clt_abd_full, _degraded_composite_stiffness

T800 = MATERIALS['T800_epoxy']
SPHERE = (1.0, 1.0, 1.0)
QI = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]


def _model(layup, Vp=0.0, *, nx=6, ny=4, material=T800, **solver_kwargs):
    mat = dataclasses.replace(material, n_plies=len(layup))
    pf = PorosityField(mat, Vp)
    mesh = CompositeMesh(pf, mat, nx=nx, ny=ny, nz=len(layup), ply_angles=list(layup))
    return mat, pf, mesh, FESolver(mesh, mat, pf, ply_angles=list(layup), **solver_kwargs)


@pytest.fixture(scope='module')
def qi():
    """An 8-ply quasi-isotropic coupon at 3 % voids and its response."""
    mat, pf, mesh, fe = _model(QI, 0.03)
    return mat, pf, mesh, fe, fe.in_plane()


# ----------------------------------------------------------------------
# Supports
# ----------------------------------------------------------------------

class TestSupports:
    def test_pure_shear_is_the_shear_load_case(self):
        """``(0, 0, gamma)`` prescribes what ``shear_bcs`` does, value for
        value, and every component prescribes the same degrees of freedom."""
        _, _, mesh, fe = _model([0.0, 90.0, 90.0, 0.0])
        bc = fe.bc_handler
        shear, F_shear = bc.shear_bcs(0.01)
        in_plane, F = bc.in_plane_bcs((0.0, 0.0, 0.01))
        assert in_plane == shear
        np.testing.assert_array_equal(F, F_shear)
        for strain in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.3, -0.2, 0.1)):
            assert bc.in_plane_bcs(strain)[0].keys() == shear.keys()

    def test_the_faces_follow_the_laminate_strain(self):
        _, _, mesh, fe = _model([0.0, 90.0, 90.0, 0.0])
        ex, ey, gamma = 0.004, -0.002, 0.006
        constrained, _ = fe.bc_handler.in_plane_bcs((ex, ey, gamma))
        lateral = np.unique(np.concatenate(
            [mesh.nodes_on_face(f) for f in ('x_min', 'x_max', 'y_min', 'y_max')]))
        for nid in lateral:
            x, y, _ = mesh.nodes[nid]
            assert constrained[3 * nid] == pytest.approx(ex * x + 0.5 * gamma * y, abs=1e-15)
            assert constrained[3 * nid + 1] == pytest.approx(0.5 * gamma * x + ey * y,
                                                             abs=1e-15)
        # The through-thickness displacement is free but for one pin.
        assert sum(1 for dof in constrained if dof % 3 == 2) == 1
        assert len(constrained) == 2 * lateral.size + 1

    @pytest.mark.parametrize('strain', [(1.0, 2.0), (1.0, 2.0, float('nan')), 'xyz', 0.01])
    def test_bad_strain(self, strain):
        _, _, _, fe = _model([0.0, 90.0, 90.0, 0.0])
        with pytest.raises(ValueError, match="three finite numbers"):
            fe.bc_handler.in_plane_bcs(strain)


# ----------------------------------------------------------------------
# Stiffness
# ----------------------------------------------------------------------

class TestStiffness:
    @pytest.mark.parametrize('layup', [
        QI, [0.0] * 4, [0.0, 90.0, 90.0, 0.0], [45.0, -45.0, -45.0, 45.0],
        [0.0, 45.0, 90.0, 30.0]], ids=['qi', 'ud', 'cross', 'angle', 'unsymmetric'])
    @pytest.mark.parametrize('Vp', [0.0, 0.03])
    @pytest.mark.parametrize('formulation', ['hex8i', 'hex8'])
    def test_it_is_the_lamination_theory_A_matrix(self, layup, Vp, formulation):
        """A uniform field leaves the FE model the uniform strain: ``A`` is
        the sum of the plies' reduced stiffnesses, to round-off, also for a
        laminate that is not symmetric (the grips hold it flat)."""
        mat, _, _, fe = _model(layup, Vp, formulation=formulation)
        response = fe.in_plane()
        C = mat.get_stiffness_matrix() if Vp == 0.0 else \
            _degraded_composite_stiffness(Vp, SPHERE, mat)
        A, _, _ = _clt_abd_full(C, layup, mat.t_ply)
        np.testing.assert_allclose(response.stiffness, A, rtol=1e-10,
                                   atol=1e-10 * np.abs(A).max())
        np.testing.assert_array_equal(response.stiffness, response.stiffness.T)
        A0, _, _ = _clt_abd_full(mat.get_stiffness_matrix(), layup, mat.t_ply)
        np.testing.assert_allclose(response.pristine_stiffness, A0, rtol=1e-10,
                                   atol=1e-10 * np.abs(A0).max())

    def test_a_pristine_model_is_its_own_reference(self):
        _, _, _, fe = _model(QI, 0.0)
        response = fe.in_plane()
        assert response.pristine_stiffness is response.stiffness
        assert response.knockdown(strain=(0.01, 0.0, 0.0)) == 1.0
        assert response.knockdown(resultants=(0.0, 50.0, 10.0)) == 1.0
        assert response.summary()['retention'] == {'Ex': 1.0, 'Ey': 1.0, 'Gxy': 1.0}

    def test_engineering_constants(self, qi):
        """A quasi-isotropic laminate is isotropic in its plane, and the
        constants are those of the uniaxial solves."""
        mat, pf, mesh, fe, response = qi
        c = response.engineering_constants()
        assert c['Ex'] == pytest.approx(c['Ey'], rel=1e-10)
        assert c['Gxy'] == pytest.approx(c['Ex'] / (2.0 * (1.0 + c['nu_xy'])), rel=1e-10)
        c0 = response.engineering_constants(pristine=True)
        assert c['Ex'] < c0['Ex'] and c['Gxy'] < c0['Gxy']
        summary = response.summary()
        assert summary['engineering_constants'] == c
        assert summary['retention']['Ex'] == pytest.approx(c['Ex'] / c0['Ex'])
        assert summary['thickness_mm'] == mesh.L_z
        assert summary['plate_mm'] == [mesh.L_x, mesh.L_y]
        # The shear modulus is the shear load case's effective modulus.
        shear = fe.solve('shear')
        assert c['Gxy'] == pytest.approx(shear.effective_modulus, rel=1e-10)

    def test_strain_and_resultants_invert_each_other(self, qi):
        *_, response = qi
        n = np.array([120.0, -40.0, 15.0])
        e = response.strain(n)
        np.testing.assert_allclose(response.resultants(e), n, rtol=1e-12)
        np.testing.assert_allclose(response.stiffness @ e, n, rtol=1e-12)
        e0 = response.strain(n, pristine=True)
        np.testing.assert_allclose(response.resultants(e0, pristine=True), n, rtol=1e-12)
        assert abs(e[0]) > abs(e0[0])          # the porous laminate stretches more

    def test_knockdown(self, qi):
        """At a strain the ratio of the energies, under a load the ratio of
        the compliances; for one strain component the modulus retention."""
        *_, response = qi
        A, A0 = response.stiffness, response.pristine_stiffness
        e = np.array([0.003, -0.001, 0.002])
        assert response.knockdown(strain=e) == pytest.approx((e @ A @ e) / (e @ A0 @ e))
        assert response.knockdown(strain=(0.01, 0.0, 0.0)) == pytest.approx(A[0, 0] / A0[0, 0])
        n = np.array([100.0, 0.0, 0.0])
        assert response.knockdown(resultants=n) == pytest.approx(
            (n @ np.linalg.solve(A0, n)) / (n @ np.linalg.solve(A, n)))
        ret = response.summary()['retention']
        assert response.knockdown(resultants=(100.0, 0.0, 0.0)) == pytest.approx(ret['Ex'])
        assert response.knockdown(resultants=(0.0, 0.0, 7.0)) == pytest.approx(ret['Gxy'])
        assert math.isnan(response.knockdown(strain=(0.0, 0.0, 0.0)))
        assert math.isnan(response.knockdown(resultants=(0.0, 0.0, 0.0)))
        for kwargs in ({}, {'strain': e, 'resultants': n}):
            with pytest.raises(ValueError, match="strain= or by resultants="):
                response.knockdown(**kwargs)

    def test_in_plane_variation_is_what_the_fe_model_adds(self):
        """With a porosity map ``A`` is no longer the uniform field's of
        the same average (lamination theory), though close to it."""
        mat = dataclasses.replace(T800, n_plies=4)
        layup = [0.0, 90.0, 90.0, 0.0]
        pmap = PorosityMap([0.0, 50.0], [0.0, 20.0], [[0.0, 0.0], [0.06, 0.06]])
        pf = PorosityField.from_map(mat, pmap)
        mesh = CompositeMesh(pf, mat, nx=10, ny=4, nz=4, ply_angles=layup)
        response = FESolver(mesh, mat, pf, ply_angles=layup).in_plane()
        uniform = _model(layup, pf.Vp, nx=10, ny=4)[3].in_plane()
        assert pf.Vp == pytest.approx(0.03)
        scale = np.abs(uniform.stiffness).max()
        assert np.abs(response.stiffness - uniform.stiffness).max() > 1e-6 * scale
        np.testing.assert_allclose(response.stiffness, uniform.stiffness, rtol=0,
                                   atol=2e-3 * scale)
        np.testing.assert_array_equal(response.stiffness, response.stiffness.T)
        assert response.knockdown(strain=(0.01, 0.0, 0.0)) < 1.0
        # The cross-ply no longer has the same stiffness along x and y.
        assert abs(response.stiffness[0, 0] - response.stiffness[1, 1]) > \
            1e-7 * scale > abs(uniform.stiffness[0, 0] - uniform.stiffness[1, 1])


# ----------------------------------------------------------------------
# One combination
# ----------------------------------------------------------------------

class TestResults:
    def test_pure_shear_is_the_shear_solve(self, qi):
        """The same boundary value problem as ``solve('shear')``."""
        mat, pf, mesh, fe, response = qi
        ref = fe.solve('shear', applied_strain=0.004)
        r = response.results(strain=(0.0, 0.0, 0.004))
        scale = np.abs(ref.stress_global).max()
        np.testing.assert_allclose(r.stress_global, ref.stress_global, rtol=0,
                                   atol=1e-10 * scale)
        np.testing.assert_allclose(r.displacement, ref.displacement, rtol=0,
                                   atol=1e-10 * np.abs(ref.displacement).max())
        assert r.max_failure_index == pytest.approx(ref.max_failure_index, rel=1e-9)
        assert r.first_ply_failure_load_factor == pytest.approx(
            ref.first_ply_failure_load_factor, rel=1e-9)
        assert r.knockdown == pytest.approx(ref.knockdown, rel=1e-10)
        np.testing.assert_allclose(r.reaction_forces, ref.reaction_forces, rtol=0,
                                   atol=1e-9 * np.abs(ref.reaction_forces).max())

    def test_the_solves_share_the_shear_factorization(self):
        """One constrained set: the shear load case's cache entry serves
        the three unit strains."""
        _, _, _, fe = _model(QI, 0.03)
        fe.solve('shear')
        (key, entry), = fe._lu_cache.items()
        fe.in_plane()
        assert list(fe._lu_cache) == [key]
        assert fe._lu_cache[key][2] is entry[2]

    def test_ply_stresses_are_lamination_theory(self):
        """Every element of a ply carries the reduced stiffness times the
        laminate strain, with no through-thickness or interlaminar stress."""
        layup = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
        mat, pf, mesh, fe = _model(layup, 0.02)
        e = np.array([0.003, -0.0012, 0.0021])
        r = fe.in_plane().results(strain=e)
        C = _degraded_composite_stiffness(0.02, SPHERE, mat)
        for ply, angle in enumerate(layup):
            A_ply, _, _ = _clt_abd_full(C, [angle], mat.t_ply)
            expected = A_ply @ e / mat.t_ply                 # sigma_x, sigma_y, tau_xy
            s = r.stress_global[mesh.elem_ply_ids == ply]
            scale = np.abs(expected).max()
            np.testing.assert_allclose(s[..., [0, 1, 5]], np.broadcast_to(
                expected, s[..., [0, 1, 5]].shape), rtol=0, atol=1e-9 * scale)
            assert np.abs(s[..., [2, 3, 4]]).max() < 1e-9 * scale
        np.testing.assert_allclose(
            r.strain_global[..., [0, 1, 5]],
            np.broadcast_to(e, r.strain_global[..., [0, 1, 5]].shape), rtol=0,
            atol=1e-12)

    def test_resultants_are_the_reactions_and_the_mean_stress(self, qi):
        mat, pf, mesh, fe, response = qi
        n = np.array([150.0, -60.0, 25.0])
        r = response.results(resultants=n)
        h = mesh.L_z
        mean = r.stress_global.mean(axis=(0, 1))
        np.testing.assert_allclose(mean[[0, 1, 5]], n / h, rtol=1e-10)
        x_max = mesh.nodes_on_face('x_max')
        y_max = mesh.nodes_on_face('y_max')
        assert r.reaction_forces[x_max, 0].sum() == pytest.approx(n[0] * mesh.L_y, rel=1e-9)
        assert r.reaction_forces[x_max, 1].sum() == pytest.approx(n[2] * mesh.L_y, rel=1e-9)
        assert r.reaction_forces[y_max, 1].sum() == pytest.approx(n[1] * mesh.L_x, rel=1e-9)
        assert r.reaction_forces[y_max, 0].sum() == pytest.approx(n[2] * mesh.L_x, rel=1e-9)
        np.testing.assert_allclose(r.reaction_forces.sum(axis=0), 0.0,
                                   atol=1e-8 * abs(n[0]) * mesh.L_y)
        assert r.knockdown == response.knockdown(resultants=n)
        assert r.effective_modulus is None
        assert r.load_factor_basis == 'mechanical'

    def test_superposition(self, qi):
        *_, response = qi
        a = response.results(strain=(0.002, 0.0, 0.0))
        b = response.results(strain=(0.0, -0.001, 0.003))
        both = response.results(strain=(0.002, -0.001, 0.003))
        np.testing.assert_allclose(both.stress_local, a.stress_local + b.stress_local,
                                   rtol=0, atol=1e-10 * np.abs(both.stress_local).max())
        np.testing.assert_allclose(both.displacement, a.displacement + b.displacement,
                                   rtol=0, atol=1e-14)

    def test_failure_metrics_are_the_criterion_on_its_stresses(self, qi):
        mat, pf, mesh, fe, response = qi
        for criterion in ('tsai_wu', 'hashin', 'max_stress'):
            r = response.results(resultants=(300.0, 80.0, 40.0), failure_criterion=criterion)
            args = (r.stress_local, mesh.porosity, mesh.elements, mat, SPHERE, criterion)
            fi, per, _ = failure.evaluate_failure(*args, void_elements=mesh.void_elements)
            assert r.failure_criterion == criterion
            assert r.max_failure_index == fi
            np.testing.assert_array_equal(r.per_element_failure_index, per)
            assert r.first_ply_failure_load_factor == pytest.approx(
                failure.first_ply_failure_load_factor(
                    *args, void_elements=mesh.void_elements), rel=1e-12)
        default = response.results(resultants=(300.0, 80.0, 40.0))
        assert default.failure_criterion == fe.failure_criterion == 'tsai_wu'
        assert default.strength_degradation == 'empirical'
        rule = response.results(resultants=(300.0, 80.0, 40.0),
                                strength_degradation='stiffness')
        assert rule.strength_degradation == 'stiffness'
        assert rule.max_failure_index < default.max_failure_index
        np.testing.assert_array_equal(rule.stress_local, default.stress_local)

    def test_the_zero_state(self, qi):
        *_, response = qi
        r = response.results(strain=(0.0, 0.0, 0.0))
        assert not r.stress_global.any() and not r.displacement.any()
        assert math.isnan(r.knockdown)
        assert r.first_ply_failure_load_factor == math.inf

    def test_results_export(self, qi, tmp_path):
        """A combined state goes through the FE export like any solve."""
        import json
        from pathlib import Path

        import jsonschema
        mat, pf, mesh, fe, response = qi
        r = response.results(resultants=(200.0, 100.0, 0.0))
        path = tmp_path / 'in_plane.json'
        FESolver.export_results(r, path, mesh=mesh)
        doc = json.loads(path.read_text(encoding='utf-8'))
        schema = json.loads((Path(__file__).resolve().parent.parent / 'validation'
                             / 'schemas' / 'porosity_results_schema.json').read_text())
        jsonschema.validate(doc, schema)
        assert doc['failure']['max_failure_index'] == pytest.approx(r.max_failure_index)

    @pytest.mark.parametrize('kwargs, match', [
        ({}, "strain= or by resultants="),
        ({'strain': (1, 2, 3), 'resultants': (1, 2, 3)}, "strain= or by resultants="),
        ({'strain': (1, 2)}, "strain must be three finite numbers"),
        ({'resultants': (1.0, float('inf'), 0.0)}, "resultants must be three finite"),
        ({'strain': (0.01, 0, 0), 'failure_criterion': 'puck'}, "Unknown failure_criterion"),
        ({'strain': (0.01, 0, 0), 'strength_degradation': 'x'},
         "Unknown strength_degradation"),
    ])
    def test_bad_arguments(self, qi, kwargs, match):
        *_, response = qi
        with pytest.raises(ValueError, match=match):
            response.results(**kwargs)


# ----------------------------------------------------------------------
# Envelopes
# ----------------------------------------------------------------------

def _ud(Vp=0.0, **solver_kwargs):
    return _model([0.0] * 4, Vp, **solver_kwargs)


class TestEnvelope:
    def test_maximum_stress_of_a_ud_ply_is_the_strength_rectangle(self):
        """Along the fibres ``X_t`` and ``X_c``, across them ``Y_t`` and
        ``Y_c``: every envelope point lies on a side of that rectangle,
        and the governing mode names the side."""
        mat, _, mesh, fe = _ud()
        env = fe.failure_envelope(('Nx', 'Ny'), 72, failure_criterion='max_stress')
        h = mesh.L_z
        assert env.axes['+Nx']['load'] == pytest.approx(mat.sigma_1t * h, rel=1e-10)
        assert env.axes['-Nx']['load'] == pytest.approx(mat.sigma_1c * h, rel=1e-10)
        assert env.axes['+Ny']['load'] == pytest.approx(mat.sigma_2t * h, rel=1e-10)
        assert env.axes['-Ny']['load'] == pytest.approx(mat.sigma_2c * h, rel=1e-10)
        sx, sy = env.stresses[:, 0], env.stresses[:, 1]
        on_x = np.isclose(sx, mat.sigma_1t, rtol=1e-9) | np.isclose(sx, -mat.sigma_1c,
                                                                     rtol=1e-9)
        on_y = np.isclose(sy, mat.sigma_2t, rtol=1e-9) | np.isclose(sy, -mat.sigma_2c,
                                                                     rtol=1e-9)
        assert np.all(on_x | on_y)
        assert np.all(sx <= mat.sigma_1t * (1 + 1e-9)) and np.all(sx >= -mat.sigma_1c * (1 + 1e-9))
        assert np.all(sy <= mat.sigma_2t * (1 + 1e-9)) and np.all(sy >= -mat.sigma_2c * (1 + 1e-9))
        modes = set(env.governing_mode)
        assert modes == {'fiber_t', 'fiber_c', 'matrix_t', 'matrix_c'}
        k = int(np.argmin(np.abs(env.angles - np.pi / 2)))
        assert env.governing_mode[k] == 'matrix_t' and env.governing_mode[0] in (
            'fiber_t', 'matrix_t')

    def test_a_long_thin_envelope_is_sampled_along_its_length(self):
        """A unidirectional ply is 35 times stronger along the fibres than
        across them, and a quasi-isotropic laminate's envelope is long
        along ``Nx = Ny``. Evenly spaced angles would bunch the points at
        one end; spaced along the outline, no two neighbours are further
        apart than a few times the even share of its length."""
        ud = _ud()[3].failure_envelope(('Nx', 'Ny'), 72)
        qi = _model(QI, 0.0)[3].failure_envelope(('Nx', 'Ny'), 72)
        for env in (ud, qi):
            size = [0.5 * (env.axes[f'+{n}']['load'] + env.axes[f'-{n}']['load'])
                    for n in env.plane]
            pts = env.points / size
            closed = np.vstack([pts, pts[:1]])
            chord = np.hypot(*np.diff(closed, axis=0).T)
            assert chord.max() < 3.0 * chord.sum() / chord.size
        assert ud.angles.size == 72 and qi.angles.size == 72
        # Evenly spaced angles do much worse on the same outlines.
        raw = 2 * np.pi * np.arange(72) / 72
        assert np.abs(ud.angles - raw).max() > 0.5

    def test_tsai_wu_of_a_ud_ply_is_its_ellipse(self):
        """Every point satisfies the plane-stress Tsai-Wu polynomial."""
        mat, _, mesh, fe = _ud()
        env = fe.failure_envelope(('Nx', 'Ny'), 48, failure_criterion='tsai_wu')
        Xt, Xc, Yt, Yc = mat.sigma_1t, mat.sigma_1c, mat.sigma_2t, mat.sigma_2c
        F1, F2 = 1 / Xt - 1 / Xc, 1 / Yt - 1 / Yc
        F11, F22 = 1 / (Xt * Xc), 1 / (Yt * Yc)
        F12 = -0.5 * math.sqrt(F11 * F22)
        s1, s2 = env.stresses[:, 0], env.stresses[:, 1]
        value = F1 * s1 + F2 * s2 + F11 * s1 ** 2 + F22 * s2 ** 2 + 2 * F12 * s1 * s2
        np.testing.assert_allclose(value, 1.0, rtol=1e-9)
        assert set(env.governing_mode) == {None}
        # In shear the ply fails at S_12 either way.
        shear = fe.failure_envelope(('Nx', 'Nxy'), 16, failure_criterion='tsai_wu')
        assert shear.axes['+Nxy']['load'] == pytest.approx(mat.tau_12 * mesh.L_z, rel=1e-10)
        assert shear.axes['-Nxy']['load'] == pytest.approx(mat.tau_12 * mesh.L_z, rel=1e-10)

    def test_the_index_is_one_on_the_envelope(self, qi):
        """Re-solving an envelope point gives a failure index of 1 and a
        load factor of 1, in every plane."""
        mat, pf, mesh, fe, response = qi
        for plane in ENVELOPE_PLANES:
            for criterion in ('tsai_wu', 'hashin', 'max_stress'):
                env = response.failure_envelope(plane, 8, failure_criterion=criterion,
                                                region='all')
                for k in (1, 4, 6):
                    r = response.results(resultants=env.resultants[k],
                                         failure_criterion=criterion)
                    assert r.max_failure_index == pytest.approx(1.0, rel=1e-8)
                    assert r.first_ply_failure_load_factor == pytest.approx(1.0, rel=1e-8)
                    np.testing.assert_allclose(
                        response.resultants(env.strains[k]), env.resultants[k],
                        rtol=1e-10, atol=1e-9 * np.abs(env.resultants[k]).max())
                    assert r.per_element_failure_index[env.governing_element[k]] == \
                        pytest.approx(1.0, rel=1e-8)

    def test_shape_and_bookkeeping(self, qi):
        mat, pf, mesh, fe, response = qi
        env = response.failure_envelope('Nx-Nxy', 24, fixed=0.0)
        assert isinstance(env, FailureEnvelope)
        assert env.plane == ('Nx', 'Nxy') and env.fixed_resultant == 'Ny'
        assert env.angles.shape == (24,) and env.resultants.shape == (24, 3)
        # Ascending around the plane, the four uniaxial directions among
        # them.
        assert np.all(np.diff(env.angles) > 0.0) and env.angles[0] == 0.0
        assert np.all(env.angles < 2 * np.pi)
        for axis in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            assert np.abs(env.angles - axis).min() < 1e-11
        assert not env.resultants[:, 1].any()               # Ny stays at the fixed 0
        np.testing.assert_allclose(env.points, env.resultants[:, [0, 2]])
        np.testing.assert_allclose(env.pristine_points, env.pristine_resultants[:, [0, 2]])
        np.testing.assert_allclose(env.stresses, env.resultants / mesh.L_z)
        np.testing.assert_allclose(
            np.hypot(*env.points.T), env.load_factors, rtol=1e-12)
        np.testing.assert_allclose(
            np.arctan2(env.points[:, 1], env.points[:, 0]) % (2 * np.pi), env.angles,
            atol=1e-9)
        assert set(env.axes) == {'+Nx', '-Nx', '+Nxy', '-Nxy'}
        # The uniaxial points are on the curve.
        for name, axis in (('+Nx', 0.0), ('+Nxy', np.pi / 2), ('-Nx', np.pi),
                           ('-Nxy', 3 * np.pi / 2)):
            k = int(np.argmin(np.abs(env.angles - axis)))
            assert env.axes[name]['load'] == pytest.approx(env.load_factors[k], rel=1e-12)
        np.testing.assert_array_equal(env.governing_ply,
                                      mesh.elem_ply_ids[env.governing_element])
        np.testing.assert_array_equal(env.governing_ply_angle,
                                      mesh.ply_angles[env.governing_element])
        assert env.criterion == 'tsai_wu' and env.strength_degradation == 'empirical'
        assert env.porosity_degradation == 'diluted' and env.thickness == mesh.L_z
        assert response.failure_envelope(('Nx', 'Nxy'), 24).resultants.tolist() == \
            env.resultants.tolist()
        via_solver = fe.failure_envelope('Nx-Nxy', 24)
        np.testing.assert_allclose(via_solver.resultants, env.resultants, rtol=1e-10)

    def test_quasi_isotropic_laminate_in_its_plane(self, qi):
        """The laminate is isotropic in stiffness, and its first-ply
        failure does not tell x from y."""
        *_, response = qi
        env = response.failure_envelope(('Nx', 'Ny'), 72)
        for a, b in (('+Nx', '+Ny'), ('-Nx', '-Ny')):
            assert env.axes[a]['load'] == pytest.approx(env.axes[b]['load'], rel=1e-9)
        # Mirror symmetry about the line Nx = Ny: the mirror image of an
        # envelope point is on the envelope too.
        for k in range(0, env.angles.size, 9):
            nx, ny, _ = env.resultants[k]
            mirrored = response.results(resultants=(ny, nx, 0.0), )
            everywhere = response.failure_envelope(('Nx', 'Ny'), 8, region=env.region)
            assert everywhere.region == env.region
            lam = mirrored.first_ply_failure_load_factor if env.region == 'all' \
                else mirrored.interior_first_ply_failure_load_factor
            assert lam == pytest.approx(1.0, rel=1e-8)

    def test_retention_under_each_strength_rule(self):
        """Porosity shrinks the envelope under the calibrated rule. Under
        the stiffness heuristic the strengths hardly fall while the matrix
        softens, so under load control the first ply can even fail later:
        the retention sits near 1 and passes it in tension. The load is the
        stress on the porous laminate's own thickness."""
        layup = QI
        mat, pf, mesh, fe = _model(layup, 0.03)
        response = fe.in_plane()
        heuristic = response.failure_envelope(('Nx', 'Ny'), 36,
                                              strength_degradation='stiffness')
        rule = response.failure_envelope(('Nx', 'Ny'), 36)
        np.testing.assert_array_equal(heuristic.pristine_resultants, rule.pristine_resultants)
        assert np.all(rule.retention < 0.95) and np.all(rule.retention > 0.6)
        assert np.all(np.abs(heuristic.retention - 1.0) < 0.04)
        assert heuristic.axes['+Nx']['retention'] > 1.0
        assert rule.strength_degradation == 'empirical'
        lowest, angle = rule.min_retention()
        assert lowest == pytest.approx(np.nanmin(rule.retention))
        assert angle == pytest.approx(np.degrees(rule.angles[np.nanargmin(rule.retention)]))
        # Compression along x follows the calibrated compression law.
        assert rule.axes['-Nx']['retention'] == pytest.approx(
            math.exp(-6.9 * 0.03), abs=0.02)
        solver_rule = FESolver(mesh, mat, pf, ply_angles=layup,
                               strength_degradation='empirical').failure_envelope(
            ('Nx', 'Ny'), 36)
        np.testing.assert_allclose(solver_rule.resultants, rule.resultants, rtol=1e-10)

    def test_a_pristine_laminate_has_one_envelope(self):
        _, _, _, fe = _model(QI, 0.0)
        env = fe.failure_envelope(('Nx', 'Ny'), 16)
        np.testing.assert_array_equal(env.resultants, env.pristine_resultants)
        np.testing.assert_array_equal(env.retention, 1.0)
        assert env.min_retention()[0] == 1.0
        assert all(point['retention'] == 1.0 for point in env.axes.values())

    def test_a_fixed_third_resultant_moves_the_origin(self, qi):
        """The rays start from the fixed shear: an envelope point with it
        re-solves to an index of 1, and the shear shrinks the envelope."""
        mat, pf, mesh, fe, response = qi
        free = response.failure_envelope(('Nx', 'Ny'), 16, region='all')
        shear = 0.5 * response.failure_envelope(('Nx', 'Nxy'), 8,
                                                region='all').axes['+Nxy']['load']
        env = response.failure_envelope(('Nx', 'Ny'), 16, fixed=shear, region='all')
        assert env.fixed == shear
        np.testing.assert_allclose(env.resultants[:, 2], shear)
        for name in ('+Nx', '-Nx', '+Ny', '-Ny'):
            assert env.axes[name]['load'] < free.axes[name]['load']
        for k in (0, 5, 11):
            r = response.results(resultants=env.resultants[k])
            assert r.max_failure_index == pytest.approx(1.0, rel=1e-8)
        assert env.summary()['fixed'] == {'Nxy': shear}
        # Beyond the envelope's own shear strength no ray has any length.
        beyond = response.failure_envelope(('Nx', 'Ny'), 8, fixed=3.0 * shear, region='all')
        assert not beyond.load_factors.any()
        np.testing.assert_allclose(
            beyond.resultants, np.broadcast_to([0.0, 0.0, 3.0 * shear], (8, 3)))

    def test_region(self):
        """The interior rule of the solve; a mesh without interior
        elements uses every element and says so."""
        mat, pf, mesh, fe = _model(QI, 0.03, nx=6, ny=4)
        assert fe.failure_envelope(('Nx', 'Ny'), 8).region == 'all'
        mat, pf, mesh, fe = _model([0.0, 90.0, 90.0, 0.0], 0.03, nx=30, ny=10)
        response = fe.in_plane()
        interior = response.failure_envelope(('Nx', 'Ny'), 8)
        everything = response.failure_envelope(('Nx', 'Ny'), 8, region='all')
        assert (interior.region, everything.region) == ('interior', 'all')
        # Uniform porosity: every element of a ply fails alike.
        np.testing.assert_allclose(interior.resultants, everything.resultants, rtol=1e-9)
        from porosity_fe.fe._load_cases import _interior_element_mask
        assert _interior_element_mask(mesh)[interior.governing_element].all()
        narrow = response.failure_envelope(('Nx', 'Ny'), 8, interior_margin=8.0)
        assert narrow.region == 'interior'
        assert _interior_element_mask(mesh, 8.0)[narrow.governing_element].all()

    def test_in_plane_porosity_governs_where_it_is(self):
        """With a porosity map the first failure moves to the porous end,
        under the rule that lets porosity cost strength."""
        mat = dataclasses.replace(T800, n_plies=4)
        layup = [0.0, 90.0, 90.0, 0.0]
        pmap = PorosityMap([0.0, 50.0], [0.0, 20.0], [[0.0, 0.0], [0.06, 0.06]])
        pf = PorosityField.from_map(mat, pmap)
        mesh = CompositeMesh(pf, mat, nx=20, ny=8, nz=4, ply_angles=layup)
        fe = FESolver(mesh, mat, pf, ply_angles=layup, strength_degradation='empirical')
        env = fe.failure_envelope(('Nx', 'Ny'), 16)
        x = mesh.nodes[mesh.elements[env.governing_element]].mean(axis=1)[:, 0]
        assert np.all(x > 25.0)
        uniform = _model(layup, pf.Vp, nx=20, ny=8,
                         strength_degradation='empirical')[3].failure_envelope(
            ('Nx', 'Ny'), 16)
        assert np.all(env.load_factors < uniform.load_factors)

    def test_summary_is_json_ready(self, qi):
        import json
        *_, response = qi
        env = response.failure_envelope(('Ny', 'Nxy'), 12, failure_criterion='hashin')
        doc = env.summary()
        text = json.dumps(doc, allow_nan=False)
        assert json.loads(text) == doc
        assert doc['plane'] == ['Ny', 'Nxy'] and doc['fixed'] == {'Nx': 0.0}
        assert doc['n_directions'] == 12 and len(doc['resultants']) == 12
        assert min(abs(a - 90.0) for a in doc['angles_deg']) < 1e-9
        assert doc['criterion'] == 'hashin' and doc['region'] == env.region
        assert set(doc['axes']) == {'+Ny', '-Ny', '+Nxy', '-Nxy'}
        assert doc['min_retention']['value'] == pytest.approx(env.min_retention()[0])
        assert all(mode in failure.EMPTY_MODE_FI for mode in doc['governing_mode'])
        # A ray without length has no retention to report.
        empty = dataclasses.replace(env, pristine_load_factors=np.zeros(env.angles.size))
        assert empty.summary()['retention'] == [None] * env.angles.size
        assert empty.summary()['min_retention'] == {'value': None, 'angle_deg': None}

    @pytest.mark.parametrize('args, kwargs, match', [
        ((('Nx', 'Nz'),), {}, "Unknown envelope plane"),
        (('Ny-Nx',), {}, "Unknown envelope plane"),
        ((('Nx', 'Ny'), 7), {}, "n_directions must be an integer >= 8"),
        ((('Nx', 'Ny'), 12.0), {}, "n_directions must be an integer"),
        ((('Nx', 'Ny'), True), {}, "n_directions must be an integer"),
        ((), {'fixed': float('nan')}, "fixed must be a finite resultant"),
        ((), {'fixed': 'a'}, "fixed must be a finite resultant"),
        ((), {'region': 'edge'}, "Unknown region"),
        ((), {'failure_criterion': 'puck'}, "Unknown failure_criterion"),
        ((), {'strength_degradation': 'x'}, "Unknown strength_degradation"),
    ])
    def test_bad_arguments(self, qi, args, kwargs, match):
        *_, response = qi
        with pytest.raises(ValueError, match=match):
            response.failure_envelope(*args, **kwargs)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------

class TestModels:
    def test_function_and_method_agree(self, qi):
        mat, pf, mesh, fe, response = qi
        assert isinstance(response, InPlaneResponse)
        again = in_plane_response(fe)
        np.testing.assert_array_equal(again.stiffness, response.stiffness)
        assert (response.thickness, response.length, response.width) == (
            mesh.L_z, mesh.L_x, mesh.L_y)
        assert response.formulation == 'hex8i'
        assert IN_PLANE_RESULTANTS == ('Nx', 'Ny', 'Nxy')
        assert 'stiffness=' in repr(response) and '_model' not in repr(response)

    def test_iterative_solver(self, qi):
        mat, pf, mesh, fe, response = qi
        cg = FESolver(mesh, mat, pf, ply_angles=QI).in_plane(solver='cg', rtol=1e-11)
        scale = np.abs(response.stiffness).max()
        np.testing.assert_allclose(cg.stiffness, response.stiffness, rtol=0,
                                   atol=1e-8 * scale)
        np.testing.assert_allclose(cg.pristine_stiffness, response.pristine_stiffness,
                                   rtol=0, atol=1e-8 * scale)

    def test_a_hybrid_stack(self):
        """Each ply's own stiffness and strengths: ``A`` is lamination
        theory's for the stack, and the envelope is closed."""
        from porosity_fe.homogenization import _stack_abd
        carbon, glass = MATERIALS['T700_epoxy'], MATERIALS['glass_epoxy']
        stack = PlyStack([glass, carbon, carbon, glass], [0.2, 0.15, 0.15, 0.2])
        layup = [0.0, 90.0, 90.0, 0.0]
        pf = PorosityField(stack, 0.02)
        mesh = CompositeMesh(pf, stack, nx=6, ny=4, nz=4, ply_angles=layup)
        fe = FESolver(mesh, stack, pf, ply_angles=layup)
        response = fe.in_plane()
        A, _, _ = _stack_abd(stack, layup, 0.02)
        np.testing.assert_allclose(response.stiffness, A, rtol=0,
                                   atol=1e-10 * np.abs(A).max())
        A0, _, _ = _stack_abd(stack, layup, None)
        np.testing.assert_allclose(response.pristine_stiffness, A0, rtol=0,
                                   atol=1e-10 * np.abs(A0).max())
        env = response.failure_envelope(('Nx', 'Ny'), 16, failure_criterion='max_stress')
        assert np.all(np.isfinite(env.resultants)) and np.all(env.load_factors > 0)
        r = response.results(resultants=env.resultants[3], failure_criterion='max_stress')
        assert r.max_failure_index == pytest.approx(1.0, rel=1e-8)

    def test_a_delaminated_mesh_is_refused(self):
        from porosity_fe import Delamination
        mat = dataclasses.replace(T800, n_plies=4)
        layup = [0.0, 90.0, 90.0, 0.0]
        pf = PorosityField(mat, 0.02)
        mesh = CompositeMesh(pf, mat, nx=10, ny=4, nz=4, ply_angles=layup,
                             delaminations=[Delamination.strip(1, 20.0, 30.0)])
        with pytest.raises(ValueError, match="no delamination"):
            FESolver(mesh, mat, pf, ply_angles=layup).in_plane()

    def test_the_default_load_cases_are_untouched(self, qi):
        """Building the response leaves the solver's own solves as they
        were."""
        mat, pf, mesh, fe, _ = qi
        fresh = FESolver(mesh, mat, pf, ply_angles=QI)
        before = fresh.solve('compression')
        fresh.in_plane()
        after = fresh.solve('compression')
        np.testing.assert_array_equal(before.stress_global, after.stress_global)
        assert before.knockdown == after.knockdown


# ----------------------------------------------------------------------
# Export and plot
# ----------------------------------------------------------------------

class TestExportAndPlot:
    def test_json_export(self, qi, tmp_path):
        import json
        from pathlib import Path

        import jsonschema

        from porosity_fe import (
            FORMAT_FAILURE_ENVELOPE,
            load_results_from_json,
            save_failure_envelope_to_json,
        )
        *_, response = qi
        schema = json.loads((Path(__file__).resolve().parent.parent / 'validation'
                             / 'schemas' / 'porosity_results_schema.json').read_text())
        env = response.failure_envelope(('Nx', 'Ny'), 12, failure_criterion='hashin')
        path = tmp_path / 'envelope.json'
        save_failure_envelope_to_json(env, path, response=response)
        text = path.read_text(encoding='utf-8')
        doc = json.loads(text, parse_constant=lambda token: pytest.fail(token))
        jsonschema.validate(doc, schema)
        assert doc['format'] == FORMAT_FAILURE_ENVELOPE == 'porosity-fe.failure-envelope'
        assert doc['failure_envelope'] == env.summary()
        assert doc['in_plane'] == response.summary()
        assert 'N/mm' in doc['units']['stiffness, pristine_stiffness']
        assert load_results_from_json(path) == doc
        bare = tmp_path / 'bare.json'
        save_failure_envelope_to_json(env, bare)
        doc = json.loads(bare.read_text(encoding='utf-8'))
        jsonschema.validate(doc, schema)
        assert 'in_plane' not in doc
        doc['failure_envelope']['plane'] = ['Nx', 'Nz']
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(doc, schema)

    def test_a_ray_without_length_is_written_as_null(self, qi, tmp_path):
        import json

        from porosity_fe import save_failure_envelope_to_json
        *_, response = qi
        env = response.failure_envelope(('Nx', 'Ny'), 8)
        broken = dataclasses.replace(
            env, resultants=np.full_like(env.resultants, np.nan),
            load_factors=np.full_like(env.load_factors, np.inf))
        path = tmp_path / 'broken.json'
        save_failure_envelope_to_json(broken, path)
        doc = json.loads(path.read_text(encoding='utf-8'),
                         parse_constant=lambda token: pytest.fail(token))
        assert doc['failure_envelope']['resultants'][0] == [None, None, None]
        assert doc['failure_envelope']['retention'][0] is None

    def test_plot(self, qi, tmp_path):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        from porosity_fe import FEVisualizer
        mat, pf, mesh, fe, response = qi
        env = response.failure_envelope(('Nx', 'Nxy'), 24, strength_degradation='stiffness',
                                        fixed=50.0)
        fig = FEVisualizer.plot_failure_envelope(env)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['Pristine laminate', 'With porosity']
        outlines = [ln for ln in ax.get_lines() if ln.get_label() in labels]
        porous = next(ln for ln in outlines if ln.get_label() == 'With porosity')
        np.testing.assert_allclose(porous.get_xdata()[:-1], env.points[:, 0])
        np.testing.assert_allclose(porous.get_ydata()[:-1], env.points[:, 1])
        assert porous.get_xdata()[-1] == porous.get_xdata()[0]        # closed
        markers = [ln for ln in ax.get_lines() if ln.get_marker() == 'o']
        assert len(markers) == 4
        assert ax.get_xlabel() == '$N_{x}$ (N/mm)' and ax.get_ylabel() == '$N_{xy}$ (N/mm)'
        note = ' '.join(t.get_text() for t in ax.texts)
        assert 'Tsai-Wu' in note and 'stiffness strength rule' in note
        assert '$N_{y}$ = 50 N/mm' in note
        plt.close(fig)
        # As laminate-average stress, and written to a file.
        path = tmp_path / 'envelope.png'
        fig = FEVisualizer.plot_failure_envelope(env, path, stress=True)
        assert path.stat().st_size > 10_000
        ax = fig.axes[0]
        assert ax.get_xlabel() == '$\u03c3_{x}$ (MPa)'
        porous = next(ln for ln in ax.get_lines() if ln.get_label() == 'With porosity')
        np.testing.assert_allclose(porous.get_xdata()[:-1], env.stresses[:, 0])
        # A pristine model draws one outline.
        _, _, _, fe0 = _model(QI, 0.0)
        fig = FEVisualizer.plot_failure_envelope(fe0.failure_envelope(('Nx', 'Ny'), 12))
        assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == [
            'Pristine laminate']
        plt.close(fig)

    def test_open_hole_coupon(self):
        """The mapped mesh takes the same supports: the hole softens the
        gross section a little and brings the first failure to its edge,
        at a fraction of the plain coupon's load."""
        mat = dataclasses.replace(T800, n_plies=4)
        layup = [0.0, 90.0, 90.0, 0.0]
        pf = PorosityField(mat, 0.02)
        mesh = CompositeMesh.for_open_hole(pf, mat, hole_diameter=6.0, width=36.0,
                                           ply_angles=layup, n_radial=6,
                                           n_circumferential=4)
        response = FESolver(mesh, mat, pf, ply_angles=layup).in_plane()
        plain = _model(layup, 0.02)[3].in_plane()
        ratio = response.stiffness[0, 0] / plain.stiffness[0, 0]
        assert 0.9 < ratio < 1.0
        np.testing.assert_array_equal(response.stiffness, response.stiffness.T)
        env = response.failure_envelope(('Nx', 'Ny'), 8, failure_criterion='max_stress')
        env0 = plain.failure_envelope(('Nx', 'Ny'), 8, failure_criterion='max_stress')
        assert env.axes['+Nx']['load'] < 0.6 * env0.axes['+Nx']['load']
        centre = mesh.nodes[mesh.elements[env.governing_element]].mean(axis=1)[:, :2]
        geometry = mesh.open_hole_geometry
        distance = np.hypot(centre[:, 0] - 0.5 * mesh.L_x, centre[:, 1] - 0.5 * mesh.L_y)
        assert np.all(distance < geometry.hole_diameter)
