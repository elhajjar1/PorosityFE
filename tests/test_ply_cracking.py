"""Matrix cracks between intact plies (:mod:`porosity_fe.fe.ply_cracking`) and
progressive failure with ``matrix_cracking='density'``.

The closed forms are checked against finite-element cells with explicit
cracks, written here apart from the package, and against the crack densities
of NASA CR-4472, Fig. 2.10. The load path is checked against a lamination
theory calculation that follows the continuous law instead of its levels.
"""

import dataclasses
import json
import math

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    FESolver,
    PlyDiscount,
    PlyStack,
    PorosityField,
    save_progressive_failure_to_json,
)
from porosity_fe.fe import failure, ply_cracking, progressive
from porosity_fe.homogenization import _degraded_composite_stiffness

QI = [0, 45, -45, 90, 90, -45, 45, 0]
CROSS = [0, 90, 90, 90, 90, 0]


def _solver(angles, Vp=0.0, nx=1, ny=1, name='T800_epoxy', **changes):
    mat = dataclasses.replace(MATERIALS[name], n_plies=len(angles), **changes)
    pf = PorosityField(mat, Vp)
    mesh = CompositeMesh(pf, mat, nx=nx, ny=ny, nz=len(angles), ply_angles=angles)
    return FESolver(mesh, mat, pf, ply_angles=angles)


# ----------------------------------------------------------------------
# A cell with explicit cracks, bilinear elements refined towards the tip
# ----------------------------------------------------------------------

def _kept_by_cell(rho, outer, D1, D2, M1, M2, components, n=20):
    """Fraction of its modulus the cracked ply (half thickness 1, neighbour
    ``outer`` thick) keeps with cracks ``2 rho`` apart, plane x-z."""
    def graded(length, count, ratio):
        return np.concatenate([[0.0], np.cumsum(ratio ** np.arange(count))]) \
            * length / np.sum(ratio ** np.arange(count))

    x = graded(rho, 2 * n, 1.12)
    z = np.concatenate([1.0 - graded(1.0, n, 1.25)[::-1], 1.0 + graded(outer, n, 1.25)[1:]])
    nx, nz, c = len(x), len(z), components
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    rows, cols, values = [], [], []
    for i in range(nx - 1):
        for j in range(nz - 1):
            hx, hz = 0.5 * (x[i + 1] - x[i]), 0.5 * (z[j + 1] - z[j])
            ke = np.zeros((4 * c, 4 * c))
            for s in (-3 ** -0.5, 3 ** -0.5):
                for t in (-3 ** -0.5, 3 ** -0.5):
                    dx = 0.25 * signs[:, 0] * (1 + signs[:, 1] * t) / hx
                    dz = 0.25 * signs[:, 1] * (1 + signs[:, 0] * s) / hz
                    if c == 1:
                        B = np.stack([dx, dz])
                    else:
                        B = np.zeros((3, 8))
                        B[0, 0::2] = B[2, 1::2] = dx
                        B[1, 1::2] = B[2, 0::2] = dz
                    ke += hx * hz * B.T @ (D1 if j < n else D2) @ B
            node = np.array([i * nz + j, (i + 1) * nz + j, (i + 1) * nz + j + 1,
                             i * nz + j + 1])
            dof = (c * node[:, None] + np.arange(c)).ravel()
            rows.append(np.repeat(dof, 4 * c))
            cols.append(np.tile(dof, 4 * c))
            values.append(ke.ravel())
    size = c * nx * nz
    K = scipy.sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (size, size))
    end = c * ((nx - 1) * nz + np.arange(nz))
    u = np.zeros(size)
    u[end] = rho                                  # a unit average strain
    fixed = [end, c * np.arange(n, nz)]           # the crack ends at the neighbour
    if c == 2:
        fixed.append(2 * nz * np.arange(nx) + 1)  # symmetric about the mid-plane
    fixed = np.unique(np.concatenate(fixed))
    free = np.setdiff1d(np.arange(size), fixed)
    u[free] = scipy.sparse.linalg.spsolve(
        K[free][:, free].tocsc(), -(K[free][:, fixed] @ u[fixed]))
    return (float((K @ u)[end].sum()) - M2 * outer) / M1


def _plane_stress(E1, E3, nu13, G13):
    return np.linalg.inv(np.array([[1 / E1, -nu13 / E1, 0], [-nu13 / E1, 1 / E3, 0],
                                   [0, 0, 1 / G13]]))


class TestCrackedCell:
    """What a cracked ply keeps, with nothing in common but the elasticity."""

    MATERIAL = MATERIALS['T800_epoxy']
    GLASS = dataclasses.replace(MATERIAL, E11=41.7e3, E22=13e3, G12=3.4e3, G13=3.4e3,
                                G23=4.58e3, nu12=0.30, nu23=0.42)

    @pytest.mark.parametrize('rho', [1.5, 3.0, 6.0])
    @pytest.mark.parametrize('outer', [0.5, 2.0])
    @pytest.mark.parametrize('mat', [MATERIAL, GLASS], ids=['carbon', 'glass'])
    def test_opening(self, mat, outer, rho):
        cell = _kept_by_cell(
            rho, outer, _plane_stress(mat.E22, mat.E22, mat.nu23, mat.G23),
            _plane_stress(mat.E11, mat.E22, mat.nu12, mat.G13), mat.E22, mat.E11, 2)
        phi = ply_cracking.transfer_rates(mat)[0]
        assert ply_cracking.fraction_kept(phi * rho) == pytest.approx(cell, abs=0.035)

    @pytest.mark.parametrize('rho', [1.5, 3.0, 6.0])
    @pytest.mark.parametrize('outer', [0.5, 2.0])
    @pytest.mark.parametrize('mat', [MATERIAL, GLASS], ids=['carbon', 'glass'])
    def test_in_plane_shear(self, mat, outer, rho):
        cell = _kept_by_cell(rho, outer, np.diag([mat.G12, mat.G13]),
                             np.diag([mat.G12, mat.G23]), mat.G12, mat.G12, 1)
        phi = ply_cracking.transfer_rates(mat)[1]
        assert ply_cracking.fraction_kept(phi * rho) == pytest.approx(cell, abs=0.045)


#: (applied stress in MPa, cracks per mm) of AS4/3501-6 [0/90n]s laminates,
#: digitized from NASA CR-4472, Fig. 2.10 (every other point).
FIG_2_10 = {
    1: [(423, 0.053), (438, 0.118), (453, 0.206), (470, 0.313), (488, 0.572), (506, 0.811),
        (531, 0.935), (569, 1.009)],
    2: [(199, 0.059), (216, 0.097), (231, 0.279), (258, 0.425), (290, 0.567), (319, 0.637),
        (365, 0.845), (409, 0.935), (470, 1.011), (521, 1.084)],
    4: [(143, 0.160), (166, 0.277), (204, 0.378), (234, 0.500), (264, 0.582), (299, 0.601),
        (341, 0.639), (374, 0.652)],
}


class TestMeasuredCrackDensity:
    @pytest.mark.parametrize('n', [1, 2, 4])
    def test_one_strength_gives_the_growth(self, n):
        """Load at each measured density, with the ply's strength in that
        laminate as the only unknown. The cure stress of the report (125 C
        below the stress-free temperature) is in the ply."""
        E1, E2, G12, G23 = 134e3, 9.7e3, 5.0e3, 3.6e3
        mat = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], E11=E1, E22=E2,
                                  G12=G12, G13=G12, G23=G23)
        t2, t1 = 0.127, 0.127 * n
        average = (t1 * E2 + t2 * E1) / (t1 + t2)
        cure = 28.9e-6 * 125.0 / (1 / E2 + t1 / (t2 * E1))
        stress, density = np.array(FIG_2_10[n]).T
        X = ply_cracking.transfer_rates(mat)[0] / (2.0 * density * t1)
        midway = (stress * E2 / average + cure) * (1.0 - 1.0 / np.cosh(X))
        strength = np.median(midway)
        load = (strength / (1.0 - 1.0 / np.cosh(X)) - cure) * average / E2
        assert np.mean(np.abs(load / stress - 1.0)) < 0.08
        # The in-situ effect: the thinner the ply, the higher.
        assert strength == pytest.approx({1: 97.0, 2: 77.0, 4: 66.0}[n], rel=0.02)


#: (cracks per mm, laminate modulus over the uncracked one) of a glass/epoxy
#: [0/90_3]s laminate (Highsmith and Reifsnider), from the report's Fig. 2.9.
FIG_2_9 = [(0.080, 0.915), (0.120, 0.875), (0.318, 0.712), (0.455, 0.661), (0.495, 0.637),
           (0.535, 0.622), (0.592, 0.591), (0.630, 0.582), (0.648, 0.572), (0.707, 0.558)]


def test_measured_modulus():
    """The laminate modulus is 8 % too high on average, and so is that of the
    cells with explicit cracks: the measured laminate is softer than one with
    perfectly bonded plies."""
    mat, ply = TestCrackedCell.GLASS, 0.203
    density, measured = np.array(FIG_2_9).T
    whole = mat.E11 + 3 * mat.E22
    X = ply_cracking.transfer_rates(mat)[0] / (2 * density * 3 * ply)
    law = (mat.E11 + 3 * mat.E22 * ply_cracking.fraction_kept(X)) / whole
    cell = np.array([_kept_by_cell(
        1 / (2 * d * 3 * ply), 1 / 3, _plane_stress(mat.E22, mat.E22, mat.nu23, mat.G23),
        _plane_stress(mat.E11, mat.E22, mat.nu12, mat.G13), mat.E22, mat.E11, 2)
        for d in density])
    cell = (mat.E11 + 3 * mat.E22 * cell) / whole
    assert law == pytest.approx(cell, abs=0.03)
    assert np.all(law > measured) and 0.03 < np.mean(law / measured - 1) < 0.10
    assert np.mean(cell / measured - 1) > 0.03


class TestLaw:
    def test_limits(self):
        X = np.array([1e-2, 50.0])
        assert ply_cracking.fraction_kept(X) == pytest.approx([X[0] ** 2 / 3, 0.98], rel=1e-3)
        assert ply_cracking.midway_over_average(X) == pytest.approx([1.5, 1 / 0.98], rel=1e-3)

    def test_the_strain_sets_the_state(self):
        """The stress midway is the strength at every strain."""
        ratio = np.array([1.01, 1.5, 3.0, 10.0])
        X = ply_cracking.spacing_at(ratio)
        midway = ratio * ply_cracking.fraction_kept(X) * ply_cracking.midway_over_average(X)
        assert midway == pytest.approx(np.ones(4), rel=1e-12)
        average = ratio * ply_cracking.fraction_kept(X)
        assert np.all(np.diff(average) < 0) and average[-1] == pytest.approx(2 / 3, abs=0.01)

    def test_shear_transfers_over_its_own_length(self):
        solver = _solver(CROSS)
        cracks = ply_cracking.PlyCracks(solver.mesh, solver.material)
        kept, factor = cracks.state(np.array([0, 4, 4, 4, 4, 0]), np.zeros(6, bool))
        opening, shear = ply_cracking.transfer_rates(solver.material)
        X = ply_cracking.spacing_at(ply_cracking.LEVEL_RATIO ** 4)
        Y = X * shear / opening
        assert Y > 1.2 * X
        expected = [1, ply_cracking.fraction_kept(X), 1, ply_cracking.fraction_kept(X), 1,
                    ply_cracking.fraction_kept(Y)]
        assert kept[1] == pytest.approx(expected)
        assert factor[1, [1, 5]] == pytest.approx(
            [ply_cracking.midway_over_average(X), ply_cracking.midway_over_average(Y)])
        assert np.all(kept[0] == 1) and np.all(factor[0] == 1)

    def test_next_level(self):
        level = np.array([0, 0, 0, 3, 3, ply_cracking.N_LEVELS - 1])
        ratio = np.array([1.0, 1.05, 1.1 ** 2, 1.0, 1.15, 50.0])
        assert ply_cracking.next_level(level, ratio).tolist() == [
            1, 1, 2, 4, 5, ply_cracking.N_LEVELS]

    def test_group_thickness(self):
        t = MATERIALS['T800_epoxy'].t_ply
        mesh = _solver([0, 90, 90, 90, -90, 45, 45], nx=2, ny=1).mesh
        half = ply_cracking.group_half_thickness(mesh).reshape(7, 2)
        assert np.ptp(half, axis=1) == pytest.approx(np.zeros(7), abs=1e-15)
        # A surface block has one neighbour to load it, an inner one two.
        assert half[:, 0] / t == pytest.approx([1, 2, 2, 2, 2, 2, 2])
        assert np.all(np.isinf(ply_cracking.group_half_thickness(_solver([90, 90]).mesh)))


# ----------------------------------------------------------------------
# The load path
# ----------------------------------------------------------------------

def _continuous_path(solver, direction, strains):
    """Average stress at ``strains`` along the load by lamination theory, each
    ply's fraction the root of the continuous law (tension across the fibres
    and in-plane shear, maximum stress), and whether a fibre fails."""
    mat, angles = solver.material, solver.ply_angles
    Vp = float(solver.mesh.porosity[0])
    keep = np.ix_([0, 1, 5], [0, 1, 5])
    S0 = np.linalg.inv(_degraded_composite_stiffness(Vp, (1.0, 1.0, 1.0), mat))[keep]
    Xt, _, Yt, _, S12, _ = failure.degraded_strengths(
        mat, (1.0, 1.0, 1.0), Vp, strength_degradation='empirical')
    opening, shear = ply_cracking.transfer_rates(mat)
    n = np.asarray(direction, float)
    X = np.full(len(angles), np.inf)
    out = []
    for level in strains:
        for _ in range(400):
            A, plies = np.zeros((3, 3)), []
            for angle, x in zip(angles, X, strict=True):
                S = S0.copy()
                if np.isfinite(x):
                    S[1, 1] /= 1 - math.tanh(x) / x
                    S[2, 2] /= 1 - math.tanh(x * shear / opening) / (x * shear / opening)
                c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                T = np.array([[c * c, s * s, s * c], [s * s, c * c, -s * c],
                              [-2 * s * c, 2 * s * c, c * c - s * s]])
                Q = np.linalg.inv(S)
                A += mat.t_ply * T.T @ Q @ T
                plies.append(Q @ T)
            strain = np.linalg.solve(A, n)
            modulus = 1.0 / (n @ strain * mat.t_ply * len(angles))
            change = 0.0
            for k, q in enumerate(plies):
                s1, s2, s12 = level * (q @ strain) / (n @ strain)
                if s1 > Xt:
                    return np.array(out)
                x = min(X[k], 40.0)
                y = x * shear / opening
                midway = max(s2 / (1 - math.tanh(x) / x) * (1 - 1 / math.cosh(x)) / Yt,
                             abs(s12) / (1 - math.tanh(y) / y) * (1 - 1 / math.cosh(y)) / S12)
                if midway > 1.0:                  # cracks never close up again
                    new = x / midway ** 0.7
                    change = max(change, x - new)
                    X[k] = new
            if change < 1e-9:
                break
        out.append(level * modulus)
    return np.array(out)


class TestLoadPath:
    @pytest.mark.parametrize('angles, direction', [
        (CROSS, (1, 0, 0)), (QI, (1, 0, 0)), (QI, (1, 0.5, 0)), ([0, 45, -45, 0], (1, 0, 0))])
    def test_against_the_continuous_law(self, angles, direction):
        """The levels keep the stiffness of their end, so the path runs just
        below the continuous one, up to the same last fibre failure."""
        solver = _solver(angles, 0.02)
        r = solver.progressive_failure(resultants=direction, matrix_cracking='density',
                                       reference=False, load_tolerance=1e-6)
        x, y = r.curve()
        strains = np.linspace(1.02 * r.strain[0], 0.985 * r.ultimate_strain, 8)
        exact = _continuous_path(solver, np.array(direction) / np.linalg.norm(direction),
                                 strains)
        assert len(exact) == len(strains)
        ratio = np.interp(strains, x, y) / exact
        assert np.all(ratio < 1.0 + 2e-3) and np.all(ratio > 0.97)

    def test_first_failure_is_unchanged(self):
        solver = _solver(QI, 0.03)
        paths = [solver.progressive_failure(resultants=(1, 0, 0), matrix_cracking=how,
                                            reference=False) for how in ('discount', 'density')]
        assert paths[1].first_ply_stress == paths[0].first_ply_stress
        # The cracked plies carry more than a thousandth of their stiffness
        # and less than all of it.
        whole = solver.progressive_failure(
            resultants=(1, 0, 0), reference=False, discount=PlyDiscount(matrix=0.95),
            collapse=0.97)
        assert paths[0].ultimate_stress < paths[1].ultimate_stress < whole.ultimate_stress

    def test_the_last_failure_is_the_fibres(self):
        """Not the ply that happens to crack further in the same step."""
        r = _solver(QI, 0.03).progressive_failure(resultants=(1, 0, 0), reference=False,
                                                  matrix_cracking='density')
        assert r.ultimate_mode == 'fiber_t' and r.ply_angle[r.ultimate_step] == 0
        assert r.n_failed[r.ultimate_step][0] > 0
        assert r.mode[0] == 'matrix_t' and r.ply_angle[0] == 90

    def test_crack_density(self):
        """At the ultimate load of a cross ply: the density of the strain the
        90 degree plies have reached, none in the 0 degree ones."""
        solver = _solver(CROSS, nx=2, ny=2)
        r = solver.progressive_failure(resultants=(1, 0, 0), matrix_cracking='density')
        across = np.asarray(solver.mesh.ply_angles) == 90
        assert r.crack_density.shape == (24,)
        assert np.all(r.crack_density[~across] == 0)
        assert np.array_equal(r.damage[:, 1], across)
        ratio = r.ultimate_strain / r.strain[0]
        phi = ply_cracking.transfer_rates(solver.material)[0]
        half = 2 * solver.material.t_ply
        lo, hi = (phi / (2 * ply_cracking.spacing_at(q) * half)
                  for q in (ratio, ratio * ply_cracking.LEVEL_RATIO))
        assert np.all((r.crack_density[across] >= 0.99 * lo)
                      & (r.crack_density[across] <= 1.01 * hi))

    def test_thickness_sets_the_density_not_the_load(self):
        thin, thick = (_solver(CROSS, t_ply=t).progressive_failure(
            resultants=(1, 0, 0), matrix_cracking='density', reference=False)
            for t in (0.1, 0.2))
        assert thin.ultimate_stress == pytest.approx(thick.ultimate_stress, rel=1e-9)
        assert thin.crack_density.max() == pytest.approx(2 * thick.crack_density.max())

    @pytest.mark.parametrize('angles, direction', [
        ([90] * 4, (1, 0, 0)),          # no neighbour to load the ply again
        ([90] * 4, (-1, 0, 0)),
        ([0] * 4, (0, 0, 1)),
        ([0, 90, 90, 0], (-1, 0, 0))])  # the fibres go first
    def test_nothing_to_gain(self, angles, direction):
        solver = _solver(angles)
        plain, cracks = (solver.progressive_failure(
            resultants=direction, matrix_cracking=how, reference=False)
            for how in ('discount', 'density'))
        assert cracks.ultimate_stress == plain.ultimate_stress
        assert cracks.n_steps == plain.n_steps
        assert not cracks.crack_density.any()

    def test_crushed_plies_do_not_crack_further(self):
        """Compression across the fibres of the 90 degree plies that breaks
        them before the 0 degree fibres is final."""
        solver = _solver(CROSS, sigma_2c=60.0)
        plain, cracks = (solver.progressive_failure(
            resultants=(-1, 0, 0), matrix_cracking=how, reference=False)
            for how in ('discount', 'density'))
        assert plain.mode[0] == 'matrix_c' and plain.n_steps > 1
        assert cracks.ultimate_stress == plain.ultimate_stress
        assert not cracks.crack_density.any()

    def test_closed_cracks_carry_compression(self):
        """Cracks that slide with the ply in compression across its fibres
        cost its shear stiffness, not its transverse one."""
        solver = _solver([45, -45, -45, 45], tau_12=20.0)
        model = progressive._DamagedModel(solver, solver.mesh, PlyDiscount(), 'direct', 1e-9,
                                          'density')
        damage = dataclasses.replace(progressive._Damage.none(4), level=np.full(4, 5))

        def state(d):
            stress, A, *_ = model.in_plane(d)
            strain = np.linalg.solve(A, [-1.0, 0.0, 0.0])
            return np.tensordot(strain, stress, axes=1), 1.0, None, 0.0

        stress, *_, found = progressive._solve_state(state, damage)
        assert np.all(stress[:, :, 1] < 0) and np.all(found.closed)
        kept, factor = model.cracks.state(found.level, found.closed)
        assert np.all(kept[:, 1] == 1) and np.all(factor[:, 1] == 1)
        assert np.all(kept[:, 5] < 1) and np.all(factor[:, 5] > 1)
        opened = progressive._solve_state(
            lambda d: (-state(d)[0], 1.0, None, 0.0), dataclasses.replace(found))[-1]
        assert not opened.closed.any()

    @pytest.mark.parametrize('criterion', ['max_stress', 'hashin', 'larc04'])
    def test_each_criterion(self, criterion):
        solver = _solver(QI, 0.02)
        r = solver.progressive_failure(resultants=(1, 0, 0), matrix_cracking='density',
                                       failure_criterion=criterion)
        assert r.stop == 'collapsed' and r.crack_density.max() > 0.5
        assert 0.8 < r.retention < 1.0

    def test_hybrid_stack(self):
        """Each ply takes the constants of its own material."""
        carbon, glass = MATERIALS['T800_epoxy'], TestCrackedCell.GLASS
        stack = PlyStack([carbon, glass, glass, carbon])
        pf = PorosityField(stack, 0.0)
        angles = [0, 90, 90, 0]
        mesh = CompositeMesh(pf, stack, nx=1, ny=1, nz=4, ply_angles=angles)
        r = FESolver(mesh, stack, pf, ply_angles=angles).progressive_failure(
            resultants=(1, 0, 0), matrix_cracking='density', reference=False)
        cracks = ply_cracking.PlyCracks(mesh, stack)
        level = np.array([0, 3, 3, 0])
        X = ply_cracking.spacing_at(ply_cracking.LEVEL_RATIO ** 3)
        assert cracks.density(level)[1] == pytest.approx(
            ply_cracking.transfer_rates(glass)[0] / (2 * X * glass.t_ply))
        assert r.crack_density[1] > 0 and r.crack_density[0] == 0


class TestFreeEdges:
    def test_no_fraction_to_choose(self):
        """A coupon with free edges depends on the fraction a cracked ply is
        assumed to keep; the crack density gives one answer, above them."""
        solver = _solver(QI, 0.03, nx=6, ny=4)
        low, high = (solver.progressive_failure(
            'tension', reference=False, discount=PlyDiscount(matrix=keep)).ultimate_stress
            for keep in (1e-3, 0.2))
        r = solver.progressive_failure('tension', reference=False, matrix_cracking='density')
        assert low < 0.85 * high
        assert high < r.ultimate_stress < 1.08 * high
        gripped = solver.progressive_failure(resultants=(1, 0, 0), reference=False,
                                             matrix_cracking='density')
        assert r.ultimate_stress < gripped.ultimate_stress

    def test_plies_that_split_are_interlaminar_failures(self):
        """A failure of the stresses between the plies is not a crack across
        them, whatever slot of the criterion reports it."""
        solver = _solver(CROSS)
        model = progressive._DamagedModel(solver, solver.mesh, PlyDiscount(), 'direct', 1e-9,
                                          'density')
        stress = np.zeros((6, 8, 6))
        stress[0, :, 2] = 500.0         # peel
        stress[1, :, 4] = 500.0         # t13
        stress[2, :, 5] = 500.0         # t12
        stress[3, :, 1] = -500.0        # crushed
        hit = np.array([True] * 4 + [False] * 2)
        damage, kind = progressive._advance(
            model, progressive._Damage.none(6), stress, hit, np.full(6, 1))
        assert kind[:4].tolist() == [2, 2, 1, 1]
        # Straight to the level of the strain it is at.
        level = damage.level[2]
        assert np.flatnonzero(damage.level).tolist() == [2]
        assert ply_cracking.LEVEL_RATIO ** (level - 1) < 500.0 / solver.material.tau_12 \
            <= ply_cracking.LEVEL_RATIO ** level
        assert damage.failed.tolist() == [[False, False, True]] * 2 + [[False] * 3] \
            + [[False, True, False]] + [[False] * 3] * 2


class TestInterface:
    def test_default_is_ply_discount(self):
        r = _solver(QI).progressive_failure(resultants=(1, 0, 0))
        assert r.matrix_cracking == 'discount' and r.crack_density is None
        assert r.summary()['max_crack_density'] is None

    def test_unknown_option(self):
        with pytest.raises(ValueError, match="matrix_cracking must be one of"):
            _solver(QI).progressive_failure(resultants=(1, 0, 0), matrix_cracking='cracks')

    def test_envelope_and_export(self, tmp_path):
        solver = _solver(CROSS, 0.02)
        envelope = solver.ultimate_envelope(('Nx', 'Ny'), 8, matrix_cracking='density')
        path = solver.progressive_failure(resultants=(1, 0, 0), matrix_cracking='density')
        assert envelope.matrix_cracking == 'density'
        assert envelope.axes['+Nx']['load'] == pytest.approx(
            path.ultimate_stress * path.thickness)
        for result, key in ((path, 'progressive_failure'), (envelope, 'ultimate_envelope')):
            save_progressive_failure_to_json(result, tmp_path / 'out.json')
            record = json.loads((tmp_path / 'out.json').read_text())[key]
            assert record['matrix_cracking'] == 'density'
        assert path.summary()['max_crack_density'] == path.crack_density.max()
