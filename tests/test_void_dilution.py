"""``porosity_degradation='diluted'``: voids that add to the volume of a ply.

The mapping is checked against ``_cell_constants``, a periodic cell with every
fibre, the resin and the voids meshed one by one and solved here, apart from the
package: it has no mixing rule and no assumption on where the void content goes.
The random cells of the theory page are behind ``POROSITY_FE_CELL_BENCH=1``.
"""

import dataclasses
import os

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PorosityField,
    compute_degraded_clt_flexural_modulus,
    compute_degraded_clt_moduli,
    degraded_ply,
    material_cards,
)
from porosity_fe.homogenization import _degraded_composite_stiffness
from porosity_fe.void_geometry import VOID_SHAPES
from validation.validate_all import run_all_datasets

PLY = MATERIALS['T700_epoxy']
#: The voids of the cells run along the fibres: the longest preset shape.
LONG = VOID_SHAPES["cylindrical"]
NAMES = ('E11', 'E22', 'G12')


def _constants(Vp, how, ply=PLY):
    """Share of ``E11``, ``E22`` and ``G12`` the package keeps."""
    found = []
    for v in (Vp, 0.0):
        S = np.linalg.inv(_degraded_composite_stiffness(v, LONG, ply, porosity_degradation=how))
        found.append(1.0 / np.array([S[0, 0], S[1, 1], S[5, 5]]))
    return found[0] / found[1]


# ----------------------------------------------------------------------
# Fibres, resin and voids meshed one by one
# ----------------------------------------------------------------------

def _isotropic(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.diag([lam + 2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam * (1 - np.eye(3))
    return C


def _brick(C, h):
    """Stiffness and unit-strain load of a cube of side ``h``, eight nodes."""
    K, F, corners = np.zeros((24, 24)), np.zeros((24, 6)), np.array(
        [[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)])
    for p in np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / 3 ** 0.5:
        shape = 1 + corners * p
        dx, dy, dz = (corners[:, i] / (4 * h) * shape[:, (i + 1) % 3] * shape[:, (i + 2) % 3]
                      for i in range(3))
        B, x = np.zeros((6, 24)), 3 * np.arange(8)
        B[0, x], B[1, x + 1], B[2, x + 2] = dx, dy, dz
        B[3, x + 1], B[3, x + 2], B[4, x], B[4, x + 2], B[5, x], B[5, x + 1] = dz, dy, dz, dx, dy, dx
        K += B.T @ C @ B * h ** 3 / 8
        F += B.T @ C * h ** 3 / 8
    return K, F


def _cell_constants(phase, ply=PLY):
    """``(E11, E22, G12)`` of a cell of ``phase`` (0 resin, 1 fibre, 2 void),
    periodic and one element deep along the fibres; the last two averaged over
    the directions 2 and 3."""
    ny, nz = phase.shape
    h = 1.0 / ny
    Cs = [_isotropic(ply.matrix_modulus, ply.matrix_poisson),
          _isotropic(ply.fiber_modulus, ply.fiber_poisson),
          _isotropic(ply.matrix_modulus * 1e-6, ply.matrix_poisson)]
    j, k = np.meshgrid(np.arange(ny), np.arange(nz), indexing='ij')
    nodes = np.stack([((j + b) % ny) * nz + (k + c) % nz
                      for c in (0, 1) for b in (0, 1) for _ in (0, 1)], axis=-1).reshape(-1, 8)
    dof = (3 * nodes[..., None] + np.arange(3)).reshape(-1, 24)
    parts, which, n = [_brick(C, h) for C in Cs], phase.ravel(), 3 * ny * nz
    Ke, Fe = (np.array([p[i] for p in parts])[which] for i in (0, 1))
    K = sp.coo_matrix((Ke.ravel(), (np.repeat(dof, 24, axis=1).ravel(),
                                    np.tile(dof, (1, 24)).ravel())), (n, n)).tocsc()
    F = np.zeros((n, 6))
    np.add.at(F, dof.ravel(), Fe.reshape(-1, 6))
    u = np.zeros((n, 6))
    u[3:] = -spl.splu(K[3:, 3:], permc_spec='MMD_AT_PLUS_A',
                      options={'SymmetricMode': True}).solve(F[3:])
    C = sum(Cs[p] * np.mean(which == p) for p in range(3)) + F.T @ u / (which.size * h ** 3)
    S = np.linalg.inv(0.5 * (C + C.T))
    return np.array([1 / S[0, 0], 0.5 * (1 / S[1, 1] + 1 / S[2, 2]),
                     0.5 * (1 / S[5, 5] + 1 / S[4, 4])])


def _discs(ny, nz, centres, radii, phases):
    phase = np.zeros((ny, nz), dtype=int)
    y, z = np.meshgrid((np.arange(ny) + 0.5) / ny, (np.arange(nz) + 0.5) / ny, indexing='ij')
    for (cy, cz), r, p in zip(centres, radii, phases, strict=True):
        dy, dz = y - cy, z - cz
        dy, dz = dy - np.round(dy), dz - np.round(dz * ny / nz) * nz / ny
        phase[dy ** 2 + dz ** 2 < r * r] = p
    return phase


def _hexagonal(Vf, Vp, ny=60):
    """Two fibres on a hexagonal lattice, a void in each of the four pockets."""
    nz, s = round(ny * 3 ** 0.5), 3 ** 0.5
    fibres = [(0, 0), (0.5, s / 2)]
    voids = [(0.5, s / 6), (0, s / 3), (0, 2 * s / 3), (0.5, 5 * s / 6)] if Vp else []
    return _discs(ny, nz, fibres + voids, [(Vf * s / 2 / np.pi) ** 0.5] * 2
                  + [(Vp * s / 4 / np.pi) ** 0.5] * len(voids), [1] * 2 + [2] * len(voids))


def _random(Vf, Vp, seed, n=40, ny=160):
    """``n`` fibres placed at random without overlap, pushed aside by one void."""
    rng, r = np.random.default_rng(seed), (Vf / n / np.pi) ** 0.5
    radii = np.array([r] * n + [(Vp / np.pi) ** 0.5] * bool(Vp))
    x = rng.random((radii.size, 2))
    for _ in range(100_000):
        d = x[:, None] - x[None]
        d -= np.round(d)
        q = np.sqrt((d ** 2).sum(axis=-1)) + 9.0 * np.eye(len(x))
        overlap = np.maximum(radii[:, None] + radii[None] + 0.03 * r - q, 0.0)
        if overlap.max() < 0.02 * r:
            break
        x = (x + 0.5 * ((overlap / q)[..., None] * d).sum(axis=1)) % 1.0
    return _discs(ny, ny, x, radii, [1] * n + [2] * bool(Vp))


class TestAgainstAMeshedCell:
    def test_the_cell_itself(self):
        """Homogeneous: the constants of the phase. Void-free: the rule of
        mixtures along the fibres."""
        E, nu = PLY.matrix_modulus, PLY.matrix_poisson
        np.testing.assert_allclose(_cell_constants(np.zeros((4, 6), dtype=int)),
                                   [E, E, E / 2 / (1 + nu)], rtol=1e-9)
        phase = _hexagonal(0.58, 0.0)
        Vf = np.mean(phase == 1)
        assert _cell_constants(phase)[0] == pytest.approx(
            Vf * PLY.fiber_modulus + (1 - Vf) * E, rel=2e-3)

    def test_voids_that_add_volume(self):
        """5 % voids in the resin pockets of a cell that holds the same fibres."""
        Vp, Vf = 0.05, PLY.fiber_volume_fraction
        kept = _cell_constants(_hexagonal(Vf * (1 - Vp), Vp)) / _cell_constants(_hexagonal(Vf, 0.0))
        diluted, isotropic = _constants(Vp, 'diluted'), _constants(Vp, 'isotropic')
        assert diluted[0] == pytest.approx(kept[0], abs=0.006)
        assert isotropic[0] > kept[0] + 0.04
        assert np.all(np.abs(diluted - kept) < 0.6 * np.abs(isotropic - kept))

    def test_voids_that_replace_resin(self):
        """With the fibres where they were ``E11`` hardly moves."""
        Vf = PLY.fiber_volume_fraction
        kept = _cell_constants(_hexagonal(Vf, 0.05)) / _cell_constants(_hexagonal(Vf, 0.0))
        assert _constants(0.05, 'isotropic')[0] == pytest.approx(kept[0], abs=0.002)

    @pytest.mark.skipif(os.environ.get('POROSITY_FE_CELL_BENCH') != '1',
                        reason="two minutes; set POROSITY_FE_CELL_BENCH=1")
    def test_voids_wider_than_the_fibres(self):
        """6 % voids that push the fibres aside, averaged over random cells.
        The shear moduli scatter too much from cell to cell to be tested here
        (the theory page has a larger sample)."""
        Vp, Vf = 0.06, PLY.fiber_volume_fraction
        porous, free = (np.array([_cell_constants(_random(Vf * (1 - v), v, 10 * k + bool(v)))
                                  for k in range(24)]) for v in (Vp, 0.0))
        kept = porous.mean(axis=0) / free.mean(axis=0)
        diluted, isotropic = _constants(Vp, 'diluted'), _constants(Vp, 'isotropic')
        assert diluted[0] == pytest.approx(kept[0], abs=0.004)
        assert diluted[1] == pytest.approx(kept[1], abs=0.05)
        assert abs(diluted[1] - kept[1]) < abs(isotropic[1] - kept[1])


class TestPly:
    def test_same_fibres_in_a_thicker_ply(self):
        """Per unit width the fibres carry what they did (the resin's small
        share grows a little: it fills what the fibres leave)."""
        for Vp in (0.01, 0.05, 0.1):
            diluted, isotropic = _constants(Vp, 'diluted'), _constants(Vp, 'isotropic')
            assert diluted[0] / (1 - Vp) == pytest.approx(isotropic[0], rel=3e-3)
            assert np.all(diluted < isotropic)

    def test_no_voids(self):
        for how in ('isotropic', 'diluted'):
            np.testing.assert_array_equal(
                _degraded_composite_stiffness(0.0, LONG, PLY, porosity_degradation=how),
                PLY.get_stiffness_matrix())

    def test_strengths_do_not_change(self):
        a, b = (degraded_ply(PLY, 0.03, porosity_degradation=h) for h in ('isotropic', 'diluted'))
        assert (a.Xt, a.Xc, a.Yt, a.Yc, a.S12, a.S23) == (b.Xt, b.Xc, b.Yt, b.Yc, b.S12, b.S23)
        assert b.retention['E11'] == pytest.approx(0.97, abs=1e-3)

    def test_card_says_which_thickness(self):
        for how in ('long_voids', 'diluted'):
            text = ' '.join(material_cards(PLY, 0.03, ply_angles=[0, 90, 90, 0],
                                           porosity_degradation=how).replace('**', '').split())
            assert "the constants go with the thickness of the porous laminate" in text
            assert ('long voids along the fibres' in text) == (how == 'long_voids')
        assert "porous laminate, not" not in material_cards(
            PLY, 0.03, ply_angles=[0, 90, 90, 0], porosity_degradation='isotropic')


class TestLaminate:
    ANGLES = [0, 45, -45, 90, 90, -45, 45, 0]

    @pytest.fixture(scope='class')
    @staticmethod
    def solver():
        ply = dataclasses.replace(PLY, n_plies=8)
        field = PorosityField(ply, 0.04)
        mesh = CompositeMesh(field, ply, nx=3, ny=2, nz=8, ply_angles=TestLaminate.ANGLES)
        return FESolver(mesh, ply, field, ply_angles=TestLaminate.ANGLES,
                        porosity_degradation='diluted')

    def test_finite_elements_are_lamination_theory(self, solver):
        ply = solver.material
        E = 1.0 / np.linalg.inv(solver.in_plane().stiffness)[0, 0] / (8 * ply.t_ply)
        clt = compute_degraded_clt_moduli(ply, self.ANGLES, 0.04, porosity_degradation='diluted')
        assert E == pytest.approx(clt['Ex'], rel=1e-9)
        assert clt['Ex'] < 0.97 * compute_degraded_clt_moduli(
            ply, self.ANGLES, 0.04, porosity_degradation='isotropic')['Ex']

    def test_flexure_specimen(self):
        ply = dataclasses.replace(PLY, n_plies=8)
        angles = [0] * 8
        kept = []
        for Vp in (0.05, 0.0):
            field = PorosityField(ply, Vp)
            mesh = CompositeMesh.for_flexure(field, ply, ply_angles=angles)
            kept.append(FESolver(mesh, ply, field, ply_angles=angles, porosity_degradation='diluted')
                        .solve('flexure_3pt').effective_modulus)
        theory = [compute_degraded_clt_flexural_modulus(
            ply, angles, v, porosity_degradation='diluted')['Ef_x'] for v in (0.05, 0.0)]
        assert kept[0] / kept[1] == pytest.approx(theory[0] / theory[1], abs=2e-3)
        assert theory[0] / theory[1] == pytest.approx(0.95, abs=2e-3)

    def test_unknown_value(self):
        with pytest.raises(ValueError, match="'diluted'"):
            compute_degraded_clt_moduli(PLY, [0], 0.02, porosity_degradation='thick')


class TestAgainstMeasuredModuli:
    @pytest.fixture(scope='class')
    @staticmethod
    def errors():
        """Mean error in percent by property: long voids, isotropic, diluted, no effect."""
        runs = [run_all_datasets(porosity_degradation=h)
                for h in ('long_voids', 'isotropic', 'diluted')]
        assert runs[0] == run_all_datasets()
        found: dict[str, list] = {}
        for name, entries in runs[0].items():
            for prop, entry in entries.items():
                if 'modulus' in prop:
                    kept = ~np.asarray(entry['baseline'], dtype=bool)
                    m = np.asarray(entry['experimental'], dtype=float)[kept]
                    found.setdefault(prop, []).append(
                        [run[name][prop]['mae'] for run in runs]
                        + [100 * np.mean(np.abs(1 - m) / m)])
        return {prop: np.mean(v, axis=0) for prop, v in found.items()}

    @pytest.mark.parametrize('prop, expected', [
        ('flexural_modulus', [11.47, 14.16, 11.35, 14.32]),
        ('tensile_modulus', [2.32, 3.06, 2.31, 3.47]),
        ('compression_modulus', [2.65, 7.65, 1.77, 9.10]),
        # Across the fibres 'diluted' is further off than assuming no effect.
        ('transverse_tensile_modulus', [1.71, 2.11, 7.31, 4.20]),
        ('shear_modulus', [9.45, 9.13, 9.69, 11.34])])
    def test_pinned(self, errors, prop, expected):
        assert errors[prop] == pytest.approx(expected, abs=0.006)

    def test_strengths_are_the_headline_ones(self):
        a, b = (run_all_datasets(porosity_degradation=h) for h in ('isotropic', 'diluted'))
        for name in a:
            for prop in a[name]:
                if 'modulus' not in prop:
                    assert a[name][prop]['predicted'] == b[name][prop]['predicted']
