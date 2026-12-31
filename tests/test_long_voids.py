"""``porosity_degradation='long_voids'``, the default stiffness of a porous ply:
long voids along the fibres, wider than high, in a ply that is one material across them.

The closed form is checked against ``_medium``, a finite-element model of one void in a
homogeneous ply solved here, apart from the package, and against the measured moduli. The
cells with every fibre meshed (the theory page's table) are behind
``POROSITY_FE_CELL_BENCH=1``.
"""

import dataclasses
import os

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import test_void_dilution as cells

from porosity_fe import (
    MATERIALS,
    VOID_SHAPES,
    CompositeMesh,
    FESolver,
    PorosityField,
    compute_degraded_clt_flexural_modulus,
    compute_degraded_clt_moduli,
    degraded_ply,
    material_cards,
)
from porosity_fe.homogenization import (
    _DEFAULT_POROSITY_DEGRADATION,
    _DEFAULT_VOID_SHAPES,
    POROSITY_DEGRADATIONS,
    _degraded_composite_stiffness,
    _long_void_factors,
)
from porosity_fe.void_geometry import resolve_void_shape

T800 = MATERIALS['T800_epoxy']
T700 = MATERIALS['T700_epoxy']


def _kept(ply, Vp, shape, **kw):
    """Share of ``E11, E22, E33, G23, G13, G12`` the package keeps."""
    return 1.0 / (np.diag(np.linalg.inv(_degraded_composite_stiffness(Vp, shape, ply, **kw)))
                  * np.array([ply.E11, ply.E22, ply.E33, ply.G23, ply.G13, ply.G12]))


def _transversely_isotropic(E1, E2, nu12, G12, G23):
    S = np.diag([1 / E1, 1 / E2, 1 / E2, 1 / G23, 1 / G12, 1 / G12])
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -(E2 / (2 * G23) - 1) / E2
    return np.linalg.inv(S)


def _compliance(phase, Cs):
    """Compliance (6, 6) of a periodic cell of ``phase``, one element deep along the
    fibres, with the stiffness ``Cs[p]`` in phase ``p``."""
    ny, nz = phase.shape
    h = 1.0 / ny
    j, k = np.meshgrid(np.arange(ny), np.arange(nz), indexing='ij')
    nodes = np.stack([((j + b) % ny) * nz + (k + c) % nz
                      for c in (0, 1) for b in (0, 1) for _ in (0, 1)], axis=-1).reshape(-1, 8)
    dof = (3 * nodes[..., None] + np.arange(3)).reshape(-1, 24)
    parts, which, n = [cells._brick(C, h) for C in Cs], phase.ravel(), 3 * ny * nz
    Ke, Fe = (np.array([p[i] for p in parts])[which] for i in (0, 1))
    K = sp.coo_matrix((Ke.ravel(), (np.repeat(dof, 24, axis=1).ravel(),
                                    np.tile(dof, (1, 24)).ravel())), (n, n)).tocsc()
    F = np.zeros((n, 6))
    np.add.at(F, dof.ravel(), Fe.reshape(-1, 6))
    u = np.zeros((n, 6))
    u[3:] = -spl.splu(K[3:, 3:], permc_spec='MMD_AT_PLUS_A',
                      options={'SymmetricMode': True}).solve(F[3:])
    C = sum(Cs[p] * np.mean(which == p) for p in range(len(Cs))) \
        + F.T @ u / (which.size * h ** 3)
    return np.linalg.inv(0.5 * (C + C.T))


def _ellipse(ny, w, Vp):
    """A void of width ``w`` times its height in the middle of a square cell."""
    b = (Vp / np.pi / w) ** 0.5
    y, z = np.meshgrid((np.arange(ny) + 0.5) / ny - 0.5, (np.arange(ny) + 0.5) / ny - 0.5,
                       indexing='ij')
    return (y / (b * w)) ** 2 + (z / b) ** 2 < 1.0


class TestClosedForm:
    @pytest.mark.parametrize('w', [1.0, 3.0])
    def test_a_void_in_a_homogeneous_ply(self, w):
        ply = dataclasses.replace(
            T700, E33=T700.E22, G13=T700.G12, nu13=T700.nu12, nu23=0.45,
            G23=T700.E22 / 2.9)
        C0 = _transversely_isotropic(ply.E11, ply.E22, ply.nu12, ply.G12, ply.G23)
        void = _ellipse(90, w, 0.03)
        S = _compliance(void.astype(int), [C0, 1e-7 * C0])
        Vp = float(void.mean())
        S0 = np.linalg.inv(C0)
        mine = np.linalg.inv(_degraded_composite_stiffness(Vp, (10.0, w, 1.0), ply))
        np.testing.assert_allclose(np.diag(S0) / np.diag(mine), np.diag(S0) / np.diag(S),
                                   rtol=0.012)
        # Poisson's ratios along the fibres stay; the coupling across them grows by x.
        assert -S[0, 1] / S[0, 0] == pytest.approx(ply.nu12, rel=2e-3)
        assert mine[0, 1] / mine[0, 0] == pytest.approx(-ply.nu12, rel=1e-12)
        assert mine[1, 2] == pytest.approx(S[1, 2], rel=0.012)

    def test_factors(self):
        k = _long_void_factors(3.0, T800)
        assert k[[0, 1, 2, 4, 5]] == pytest.approx([1.0, 5 / 3, 7.0, 4.0, 4 / 3], rel=1e-14)
        assert k[3] == pytest.approx(2 * T800.G23 * (3 + 1 / 3 + 2) / T800.E22, rel=1e-14)
        # The theory page's table for T800/epoxy.
        assert round(k[3], 1) == 3.7 and round(_long_void_factors(1.0, T800)[3], 1) == 2.8
        for Vp in (1e-6, 0.03, 0.3):
            np.testing.assert_allclose(_kept(T800, Vp, (10, 3, 1)),
                                       1 / (1 + k * Vp / (1 - Vp)), rtol=1e-9)
        assert _kept(T800, 0.04, None)[0] == pytest.approx(0.96, rel=1e-12)

    def test_only_the_width_over_the_height_enters(self):
        a = _degraded_composite_stiffness(0.03, (10.0, 3.0, 1.0), T800)
        for shape in ((1.0, 0.3, 0.1), (50.0, 6.0, 2.0)):
            np.testing.assert_allclose(_degraded_composite_stiffness(0.03, shape, T800), a,
                                       rtol=1e-12)
        round_ = [_degraded_composite_stiffness(0.03, VOID_SHAPES[n], T800)
                  for n in ('spherical', 'cylindrical')]
        np.testing.assert_array_equal(*round_)

    @pytest.mark.parametrize('name', sorted(MATERIALS))
    def test_a_physical_ply_at_any_void_content(self, name):
        for w in (0.2, 1.0, 3.0, 50.0):
            for Vp in (1e-9, 0.05, 0.5, 0.98):
                C = _degraded_composite_stiffness(Vp, (10.0, w, 1.0), MATERIALS[name])
                assert np.all(np.linalg.eigvalsh(C) > 0.0)
        np.testing.assert_array_equal(
            _degraded_composite_stiffness(0.0, None, MATERIALS[name]),
            MATERIALS[name].get_stiffness_matrix())

    def test_flatter_voids_cost_less_in_the_plane_and_more_through_the_thickness(self):
        kept = np.array([_kept(T800, 0.03, (10.0, w, 1.0)) for w in (1.0, 2.0, 3.0, 6.0)])
        assert np.all(np.diff(kept[:, [1, 5]], axis=0) > 0)       # E22, G12
        assert np.all(np.diff(kept[:, [2, 4]], axis=0) < 0)       # E33, G13
        assert np.ptp(kept[:, 0]) < 1e-15                         # E11

    @pytest.mark.skipif(os.environ.get('POROSITY_FE_CELL_BENCH') != '1',
                        reason="two minutes; set POROSITY_FE_CELL_BENCH=1")
    @pytest.mark.parametrize('w', [1.0, 3.0])
    def test_against_every_fibre_meshed(self, w):
        """Random fibres that are soft across, pushed aside by one void: the theory page
        has the larger sample."""
        Vf, Vp = T700.fiber_volume_fraction, 0.06
        Cs = [cells._isotropic(T700.matrix_modulus, T700.matrix_poisson),
              _transversely_isotropic(T700.fiber_modulus, 15000.0, 0.2, 15000.0, 7000.0)]
        Cs.append(1e-6 * Cs[0])
        porous, free = (np.mean([1 / np.diag(_compliance(_random(Vf * (1 - v), v, w, k), Cs))
                                 for k in range(10)], axis=0) for v in (Vp, 0.0))
        mine = _kept(T700, Vp, (10.0, w, 1.0))
        np.testing.assert_allclose(porous[:3] / free[:3], mine[:3], rtol=0.035)
        np.testing.assert_allclose(porous[3:] / free[3:], mine[3:], rtol=0.08)


def _random(Vf, Vp, w, seed, n=40, ny=120):
    """``n`` fibres at random without overlap, clear of an elliptical void."""
    rng, r = np.random.default_rng(seed), (Vf / n / np.pi) ** 0.5
    b = (Vp / np.pi / w) ** 0.5
    x = rng.random((n, 2))
    for _ in range(60_000):
        d = x[:, None] - x[None]
        d -= np.round(d)
        q = np.sqrt((d ** 2).sum(axis=-1)) + 9.0 * np.eye(n)
        overlap = np.maximum(2.03 * r - q, 0.0)
        step, worst = 0.5 * ((overlap / q)[..., None] * d).sum(axis=1), overlap.max()
        if Vp:
            c = x - 0.5
            t = np.sqrt((c[:, 0] / (b * w + r)) ** 2 + (c[:, 1] / (b + r)) ** 2)
            step += np.where(t < 1, 0.5 * (1 / np.maximum(t, 1e-3) - 1), 0.0)[:, None] * c
            worst = max(worst, r * (1 - t.min()))
        if worst < 0.02 * r:
            break
        x = (x + step) % 1.0
    phase = cells._discs(ny, ny, x, [r] * n, [1] * n)
    if Vp:
        phase[_ellipse(ny, w, Vp)] = 2
    return phase


class TestDefaults:
    def test_it_is_the_default(self):
        assert POROSITY_DEGRADATIONS[0] == _DEFAULT_POROSITY_DEGRADATION == 'long_voids'
        assert set(_DEFAULT_VOID_SHAPES) == set(POROSITY_DEGRADATIONS)
        pf = PorosityField(T800, 0.03)
        fe = FESolver(CompositeMesh(pf, T800, nx=2, ny=2, nz=24), T800, pf)
        assert fe.porosity_degradation == 'long_voids' and pf.void_shape_radii is None
        assert 'void_shape=default' in repr(pf)

    @pytest.mark.parametrize('how', POROSITY_DEGRADATIONS)
    def test_without_a_shape_each_rule_takes_its_own(self, how):
        """One keyword gives the numbers of an older default."""
        shape = 'flat' if how == 'long_voids' else 'spherical'
        kw = dict(porosity_degradation=how)
        np.testing.assert_array_equal(
            _degraded_composite_stiffness(0.03, None, T800, **kw),
            _degraded_composite_stiffness(0.03, VOID_SHAPES[shape], T800, **kw))
        angles = [0, 45, -45, 90, 90, -45, 45, 0]
        for f in (compute_degraded_clt_moduli, compute_degraded_clt_flexural_modulus):
            assert f(T800, angles, 0.03, **kw) == f(T800, angles, 0.03, void_shape=shape, **kw)
        assert degraded_ply(T800, 0.03, **kw).retention == \
            degraded_ply(T800, 0.03, void_shape=shape, **kw).retention
        assert f'void shape {shape}; {how}' in \
            material_cards(T800, 0.03, ply_angles=[0], **kw)
        mat = dataclasses.replace(T800, n_plies=2)
        found = []
        for given in (None, shape):
            pf = PorosityField(mat, 0.03, void_shape=given)
            r = FESolver(CompositeMesh(pf, mat, nx=4, ny=2, nz=2, ply_angles=[0, 90]), mat, pf,
                         ply_angles=[0, 90], **kw).solve('tension')
            found.append((r.knockdown, r.max_failure_index))
            assert r.void_shape_radii == (None if given is None else VOID_SHAPES[shape])
        assert found[0] == found[1]

    def test_the_shape_of_the_field_reaches_the_solve(self):
        mat = dataclasses.replace(T800, n_plies=2)

        def knockdown(shape):
            pf = PorosityField(mat, 0.03, void_shape=shape)
            mesh = CompositeMesh(pf, mat, nx=4, ny=2, nz=2, ply_angles=[90, 90])
            return FESolver(mesh, mat, pf, ply_angles=[90, 90]).solve('tension').knockdown

        assert knockdown((10, 1, 1)) < knockdown((10, 2, 1)) < knockdown(None) \
            < knockdown('penny')
        assert knockdown(None) == pytest.approx(_kept(mat, 0.03, None)[1], rel=2e-3)

    def test_shapes(self):
        assert VOID_SHAPES['flat'][1] / VOID_SHAPES['flat'][2] == 3.0
        assert resolve_void_shape([10, 2, 1]) == (10.0, 2.0, 1.0)
        for bad in ('round', (1, 2), (1, 0, 1), 3.0, (1, 2, float('nan'))):
            with pytest.raises(ValueError, match='void_shape'):
                resolve_void_shape(bad)

    def test_the_export_records_a_given_shape(self, tmp_path):
        import json

        import jsonschema
        from pathlib import Path

        from porosity_fe.fe.export import export_results
        mat = dataclasses.replace(T800, n_plies=2)
        schema = json.loads((Path(__file__).parents[1] / 'validation/schemas'
                             / 'porosity_results_schema.json').read_text(encoding='utf-8'))
        for shape in (None, (10, 2, 1)):
            pf = PorosityField(mat, 0.03, void_shape=shape)
            mesh = CompositeMesh(pf, mat, nx=2, ny=2, nz=2, ply_angles=[0, 90])
            r = FESolver(mesh, mat, pf, ply_angles=[0, 90]).solve('tension')
            export_results(r, tmp_path / 'r.json', mesh=mesh)
            doc = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))
            jsonschema.validate(doc, schema)
            assert doc['solver']['porosity_degradation'] == 'long_voids'
            assert doc['solver'].get('void_shape_radii') == \
                (None if shape is None else [10.0, 2.0, 1.0])


class TestMeasured:
    def test_through_the_thickness(self):
        """Ishii et al. (2016): C33 at 7.1 % voids 0.648 of the void-free value. The
        rules with voids in the resin keep more."""
        kept = {how: _degraded_composite_stiffness(0.071, None, T700, porosity_degradation=how)[2, 2]
                / T700.get_stiffness_matrix()[2, 2] for how in POROSITY_DEGRADATIONS}
        assert kept['long_voids'] == pytest.approx(0.648, abs=0.03)
        assert min(kept[h] for h in POROSITY_DEGRADATIONS[1:]) > 0.7

    def test_across_the_fibres_study_by_study(self):
        from validation.validate_all import run_all_datasets
        errors = {name: e['transverse_tensile_modulus']['mae']
                  for name, e in run_all_datasets().items() if 'transverse_tensile_modulus' in e}
        assert {k: round(v, 1) for k, v in errors.items()} == {
            'aratama_2019': 0.7, 'liu_2018': 0.3, 'olivier_1995_t2h': 4.1,
            'stamopoulos_2016': 1.7}
