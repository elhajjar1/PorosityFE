"""The LaRC04 failure criterion (``failure_criterion='larc04'``,
``porosity_fe.fe.larc``): fibre compression as kinking, matrix compression
on a fracture plane.

Checked against the numbers the NASA reports publish (NASA/TM-2003-212663
and NASA/TM-2005-213530), the uniaxial strengths, and brute-force searches
of the load factor.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    Calibration,
    CompositeMesh,
    FESolver,
    PlyStack,
    PorosityField,
)
from porosity_fe.fe import failure, larc

T800 = MATERIALS['T800_epoxy']
#: No shape given: the stiffness rule's own.
SHAPE = None
_SCHEMA = Path(__file__).resolve().parent.parent / 'validation' / 'schemas' / \
    'porosity_results_schema.json'


def _ply(mat=T800, Vp=0.0, rule='stiffness', n=None, mapping='long_voids'):
    """The criterion's properties of ``mat`` at ``Vp``, for ``n`` points."""
    from porosity_fe.homogenization import _degraded_composite_stiffness
    ply = larc.larc04_ply(
        larc.larc04_constants(mat),
        failure.degraded_strengths(mat, SHAPE, Vp, strength_degradation=rule),
        _degraded_composite_stiffness(Vp, SHAPE, mat, porosity_degradation=mapping)[5, 5],
        failure.degraded_interlaminar_strengths(mat, SHAPE, Vp, criterion='larc04',
                                                strength_degradation=rule))
    return ply if n is None else larc.Larc04Ply(*(np.full(n, v) for v in ply))


def _load_factor(stress, ply=None, prestress=None, **kwargs):
    s = np.atleast_2d(np.asarray(stress, dtype=float))
    pre = np.zeros_like(s) if prestress is None else np.atleast_2d(prestress)
    ply = _ply() if ply is None else ply
    return failure._larc04_point_load_factors(
        pre, s, larc.Larc04Ply(*(np.broadcast_to(v, len(s)) for v in ply)), **kwargs)


def _random_states(n, seed=0):
    """Ply stresses with every component large enough to govern somewhere:
    a quarter in plane stress, a quarter in biaxial compression."""
    s = np.random.default_rng(seed).normal(size=(n, 6)) * np.array(
        [900.0, 60.0, 40.0, 40.0, 40.0, 50.0])
    s[::4, 2:5] = 0.0
    s[1::4, :2] = -np.abs(s[1::4, :2])
    return s


# ----------------------------------------------------------------------
# Published numbers
# ----------------------------------------------------------------------

class TestPublished:
    def test_wwfe_ply_of_the_larc03_report(self):
        """NASA/TM-2003-212663, p. 16: with X_C = 900, S_L = 80 and Y_C =
        200 MPa and a 53 degree fracture angle, eta_L = 0.304 and phi_C =
        5.3 degrees, and its Eq. 37 gives k = 1.07."""
        c = larc.larc04_constants(dataclasses.replace(
            T800, sigma_1c=900.0, tau_12=80.0, sigma_2c=200.0))
        assert round(c.eta_L, 3) == 0.304
        assert round(math.degrees(c.phi_c), 1) == 5.3
        assert round(1.0 / (1.0 - c.phi_c ** 2 - 2.0 * c.eta_L * c.phi_c), 2) == 1.07

    def test_constants(self):
        """The friction coefficient and transverse strength of the 53
        degree plane (Eqs. 136 and 137), the toughness ratio (Eq. 45) and
        the misalignment left after the rotation under load (Eq. 144)."""
        c = larc.larc04_constants(T800)
        a = math.radians(53.0)
        assert c.eta_T == pytest.approx(-1.0 / math.tan(2 * a))
        assert c.ST_over_Yc == pytest.approx(
            math.cos(a) * (math.sin(a) + math.cos(a) / math.tan(2 * a)))
        assert c.eta_L / T800.tau_12 == pytest.approx(
            c.eta_T / (c.ST_over_Yc * T800.sigma_2c))
        assert c.phi_0 == pytest.approx(c.phi_c * (1.0 - T800.sigma_1c / T800.G12))
        nu21 = T800.nu12 * T800.E22 / T800.E11
        crack = 2.0 * (1.0 / T800.E22 - nu21 ** 2 / T800.E11)
        assert c.k23 == pytest.approx(crack * T800.G12)
        assert c.g == pytest.approx(
            1.12 ** 2 * crack * T800.G12 * (T800.sigma_2t / T800.tau_12) ** 2)

    def test_biaxial_compression_envelope_of_the_larc04_report(self):
        """NASA/TM-2005-213530, Fig. 12(a): biaxial compression of the
        E-glass/DY063 ply of its Table 2 with linear shear, kinking in the
        plane of the ply. The points were read off the figure at 400 dpi;
        the curve is reproduced to 1.5 %."""
        mat = dataclasses.replace(MATERIALS['glass_epoxy'], G12=5830.0, tau_12=73.0,
                                  sigma_1c=800.0, sigma_2c=145.0)
        ply = larc.larc04_ply(larc.larc04_constants(mat),
                              (1280.0, 800.0, 40.0, 145.0, 73.0, 73.0), 5830.0)
        figure = {0: -800, -10: -848, -30: -940, -40: -985, -50: -1025, -60: -1046,
                  -75: -1061, -90: -1021, -100: -978, -110: -921, -120: -832}
        s1 = -np.arange(1.0, 1500.0, 1.0)
        zero = np.zeros_like(s1)
        for s22, s11 in figure.items():
            s2 = np.full_like(s1, float(s22))
            s2m, s3p, t12m, t23m, t31m = larc._misaligned(
                0.0, s1, s2, zero, zero, zero, zero, ply)
            index = np.maximum.reduce([
                (t12m / (ply.SL - ply.eta_L * np.minimum(s2m, 0.0))) ** 2,
                larc._fracture_plane_index(s2, zero, zero, zero, zero, ply),
                np.where(s1 < -ply.Yc, larc._fracture_plane_index(
                    s2m, s3p, t23m, t12m, t31m, ply), 0.0)])
            assert s1[int(np.argmax(index >= 1.0))] == pytest.approx(s11, rel=0.015), s22

    def test_transverse_compression_breaks_on_the_53_degree_plane(self):
        ply = _ply()
        s2 = np.array([-T800.sigma_2c])
        zero = np.zeros(1)
        assert larc._fracture_plane_index(s2, zero, zero, zero, zero, ply)[0] == \
            pytest.approx(1.0, abs=1e-8)
        a = math.radians(53.0)
        normal = s2[0] * math.cos(a) ** 2
        shear = -s2[0] * math.sin(a) * math.cos(a)
        assert shear / (ply.ST - ply.eta_T * normal) == pytest.approx(1.0, abs=1e-12)


# ----------------------------------------------------------------------
# The criterion at a point
# ----------------------------------------------------------------------

class TestCriterion:
    @pytest.mark.parametrize('name', sorted(MATERIALS))
    def test_uniaxial_strengths(self, name):
        """Every preset fails at its own strengths."""
        mat = MATERIALS[name]
        axes = np.eye(6)
        states = np.array([axes[0], -axes[0], axes[1], -axes[1], axes[2], axes[5],
                           -axes[5], axes[4]])
        want = [mat.sigma_1t, mat.sigma_1c, mat.sigma_2t, mat.sigma_2c, mat.sigma_2t,
                mat.tau_12, mat.tau_12, mat.tau_ilss]
        np.testing.assert_allclose(_load_factor(states, _ply(mat)), want, rtol=1e-8)

    def test_modes(self):
        ply = _ply(n=6)
        s = np.array([[1400.0, 0, 0, 0, 0, 0], [-1500.0, 0, 0, 0, 0, 0],
                      [0, 40.0, 0, 0, 0, 0], [0, -250.0, 0, 0, 0, 0],
                      [0, 0, 40.0, 0, 45.0, 0], [0, 0, 0, 0, 0, 50.0]])
        modes = larc.larc04_modes(s, ply)
        assert set(modes) == {'max_fi', *failure.MODE_KEYS}
        assert modes['fiber_t'][0] == pytest.approx(0.5)              # linear in stress
        assert modes['fiber_c'][1] == pytest.approx(1.0, rel=1e-9)
        g = float(ply.g[0])
        assert modes['matrix_t'][2] == pytest.approx((1 - g) * 0.5 + g * 0.25)
        assert modes['matrix_c'][3] == pytest.approx(1.0, abs=1e-8)
        assert modes['delamination'][4] == pytest.approx(0.25 + 0.25)
        assert modes['matrix_t'][5] == pytest.approx(0.25)
        assert not modes['shear'].any()
        np.testing.assert_array_equal(
            modes['max_fi'], np.maximum.reduce([modes[k] for k in failure.MODE_KEYS]))

    def test_shear_lowers_the_kinking_load(self):
        """Shear rotates the misaligned fibres further, whichever its sign;
        transverse compression in the kink plane holds them back, but the
        ply then kinks out of its plane, at its uniaxial strength."""
        states = np.zeros((4, 6))
        states[:, 0] = -1.0
        states[1, 5], states[2, 5] = 0.03, -0.03
        states[3, 1] = -0.03
        plain, plus, minus, squeezed = _load_factor(states)
        assert plus == pytest.approx(minus, rel=1e-10)
        assert plus < 0.85 * plain
        assert squeezed == pytest.approx(plain, rel=1e-6)

    def test_the_kinking_index_does_not_know_the_ply_plane(self):
        """Without a preferred plane the index of a state is that of the
        state turned about the fibres."""
        ply = _ply(n=1)
        s1, s2, s3, t23, t13, t12 = -900.0, -40.0, 15.0, 12.0, 20.0, 35.0
        base = larc.larc04_modes(np.array([[s1, s2, s3, t23, t13, t12]]), ply)['fiber_c'][0]
        for angle in (0.3, 1.1, 2.5):
            c, s = math.cos(angle), math.sin(angle)
            turned = [s1, s2 * c * c + s3 * s * s + 2 * t23 * s * c,
                      s2 * s * s + s3 * c * c - 2 * t23 * s * c,
                      (s3 - s2) * s * c + t23 * (c * c - s * s),
                      -t12 * s + t13 * c, t12 * c + t13 * s]
            again = larc.larc04_modes(np.array([turned]), ply)['fiber_c'][0]
            assert again == pytest.approx(base, rel=5e-5)

    def test_round_off_in_the_transverse_stresses_changes_nothing(self):
        """Uniaxial compression with shear leaves the kink plane undefined
        in the report; noise in the zero stresses must not pick one."""
        s = np.tile([-900.0, 0.0, 0.0, 0.0, 0.0, 30.0], (200, 1))
        noisy = s.copy()
        noisy[:, 1:5] = np.random.default_rng(0).normal(size=(200, 4)) * 1e-9
        ply = _ply(n=200)
        a = larc.larc04_modes(s, ply)['max_fi']
        np.testing.assert_allclose(larc.larc04_modes(noisy, ply)['max_fi'], a, rtol=1e-8)
        np.testing.assert_allclose(_load_factor(noisy), _load_factor(s), rtol=1e-8)

    def test_an_unstable_rotation_is_failure(self):
        """Beyond the shear modulus the fibres have no equilibrium: failure
        with a finite index (friction bounds it), not a division by zero,
        and never an index that falls back below 1 on the way."""
        load = np.linspace(1.01, 5.0 * T800.G12 / T800.sigma_1c, 200)
        s = np.zeros((200, 6))
        s[:, 0] = -load * T800.sigma_1c
        fi = larc.larc04_modes(s, _ply(n=200))['fiber_c']
        assert np.all(np.isfinite(fi)) and np.all(fi > 1.0)

    @pytest.mark.parametrize('changes', [
        {'sigma_1c': 6000.0}, {'tau_12': 700.0, 'sigma_1c': 1000.0}])
    def test_a_ply_that_cannot_kink_is_refused(self, changes):
        mat = dataclasses.replace(T800, n_plies=4, **changes)
        with pytest.raises(ValueError, match="cannot take this ply's fibre compression"):
            larc.larc04_constants(mat)
        pf = PorosityField(mat, 0.02)
        mesh = CompositeMesh(pf, mat, nx=4, ny=2, nz=4, ply_angles='UD')
        fe = FESolver(mesh, mat, pf, ply_angles='UD')
        with pytest.raises(ValueError, match="failure_criterion='larc04'"):
            fe.solve('compression', failure_criterion='larc04')
        assert fe.solve('compression', failure_criterion='hashin').max_failure_index > 0.0


# ----------------------------------------------------------------------
# Load factors
# ----------------------------------------------------------------------

class TestLoadFactors:
    @pytest.mark.parametrize('with_prestress', [False, True])
    def test_against_brute_force(self, with_prestress):
        """The first crossing: the index stays below 1 along the ray until
        the load factor and is 1 there, or jumps past it where the report
        switches criteria (``sigma_11 = -Y_c``, or ``sigma_22`` changing
        sign under a pre-stress)."""
        s = _random_states(160)
        ply = _ply(n=len(s))
        pre = np.zeros_like(s)
        if with_prestress:
            pre = np.random.default_rng(1).normal(size=s.shape) * np.array(
                [200.0, 20.0, 15.0, 10.0, 10.0, 15.0])
        lam = _load_factor(s, prestress=pre)
        assert np.all(np.isfinite(lam)) and np.all(lam > 0.0)
        for f in np.linspace(0.0, 1.0 - 1e-6, 300):
            state = pre + (f * lam)[:, None] * s
            assert larc.larc04_modes(state, ply)['max_fi'].max() < 1.0
        at = larc.larc04_modes(pre + (lam * (1.0 + 1e-9))[:, None] * s, ply)['max_fi']
        assert np.all(at > 1.0 - 1e-7)
        jumps = np.flatnonzero(at > 1.0 + 1e-7)
        assert jumps.size < 0.05 * len(s)
        for k in jumps:
            state = pre[k] + lam[k] * s[k]
            assert min(abs(state[0] + float(ply.Yc[k])), abs(state[1])) < 1e-5 * abs(s[k]).max()

    def test_the_index_only_grows_along_a_ray_from_the_origin(self):
        """What the search and ``minimum_only`` rest on. The report's own
        index would fall where the rotation turns the transverse stress
        compressive and its ``tau_23`` term goes."""
        s = _random_states(200, seed=11)
        s[::2, 0] = -np.abs(s[::2, 0])
        s[::3, 1] = np.abs(s[::3, 1])
        lam = _load_factor(s)
        f = np.linspace(0.0, 1.0, 121)[:, None, None]
        states = (f * lam[:, None] * s).reshape(-1, 6)
        index = larc.larc04_modes(states, _ply(n=len(states)))['max_fi'].reshape(121, -1)
        assert np.diff(index, axis=0).min() > -1e-9
        assert index[:-1].max() < 1.0

    def test_no_drop_where_the_rotated_stress_turns_compressive(self):
        """A state in which the report's index falls from 1.005 to 0.88 at
        that switch: the search used to step over the failure before it. The
        state was found with the shear modulus of the isotropic mapping."""
        pre = np.array([[-2.993, 8.86, -8.564, 1.036, 4.325, -7.127]])
        s = np.array([[-943.368, 0.0, -17.027, -61.014, 0.0, -52.35]])
        ply = _ply(Vp=0.02, mapping='isotropic')
        lam = _load_factor(s, ply, prestress=pre)[0]
        assert lam == pytest.approx(0.70747, abs=1e-5)
        path = pre + np.linspace(0.6, 0.76, 400)[:, None] * s
        index = larc.larc04_modes(path, _ply(Vp=0.02, n=400, mapping='isotropic'))['max_fi']
        assert np.diff(index).min() > 0.0 and np.abs(np.diff(index)).max() < 0.01

    def test_a_mode_the_smallest_load_switches_on(self):
        """No ``sigma_22`` in the pre-stress and a load that compresses it:
        the fracture-plane mode comes on above 1 at once, although it is
        below 1 again further along."""
        pre = np.array([[122.308, 0.0, -188.89, 0.0, 21.491, -82.228]])
        s = np.array([[-269.74, -834.508, 0.0, -568.262, -194.802, -150.083]])
        ply = _ply(Vp=0.02, n=1)
        assert larc.larc04_modes(pre, ply)['max_fi'][0] < 1.0
        assert larc.larc04_modes(pre + 1e-9 * s, ply)['max_fi'][0] > 1.1
        assert larc.larc04_modes(pre + 0.05 * s, ply)['max_fi'][0] < 1.0
        assert _load_factor(s, ply, prestress=pre)[0] == 0.0

    def test_prestress_beyond_failure_leaves_no_margin(self):
        assert _load_factor([[10.0, 0, 0, 0, 0, 0]],
                            prestress=[[-1600.0, 0, 0, 0, 0, 0]])[0] == 0.0

    def test_unloaded_and_unreachable(self):
        lam = _load_factor([[0.0] * 6, [0.0, 0.0, -10.0, 0.0, 0.0, 0.0]])
        assert np.all(np.isinf(lam))

    def test_equal_states_share_one_search(self):
        """Repeated states (a uniform field) give the answer of one."""
        s = _random_states(12, seed=3)
        lam = _load_factor(np.repeat(s, 5, axis=0))
        np.testing.assert_allclose(lam.reshape(12, 5), _load_factor(s)[:, None]
                                   * np.ones(5), rtol=1e-9)

    @pytest.mark.parametrize('seed', range(6))
    def test_minimum_only(self, seed):
        """The shortcut an envelope takes gives the same smallest load
        factor at the same point; every other entry is an upper bound."""
        rng = np.random.default_rng(seed)
        s = _random_states(150, seed)
        if seed % 2:
            s = -np.abs(s) * np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        plies = [_ply(Vp=v, rule='empirical') for v in rng.uniform(0.0, 0.08, 150)]
        ply = larc.Larc04Ply(*np.array(plies, dtype=float).T)
        full = _load_factor(s, ply)
        quick = _load_factor(s, ply, minimum_only=True)
        assert quick.min() == full.min() and quick.argmin() == full.argmin()
        assert np.all(quick >= full * (1.0 - 1e-9))

    def test_minimum_only_with_nothing_to_find(self):
        s = np.array([[0.0, -1.0, -1.0, 0.0, 0.0, 0.0]])       # equal squeeze: no shear
        assert np.isinf(_load_factor(s, minimum_only=True)).all()


# ----------------------------------------------------------------------
# Porosity
# ----------------------------------------------------------------------

class TestPorosity:
    def test_kinking_strength(self):
        """The closed model of pure compression: the pristine strength from
        the pristine shear, less with a weaker or a softer matrix."""
        c = larc.larc04_constants(T800)
        S, G, X = T800.tau_12, T800.G12, T800.sigma_1c
        assert larc.kinking_strength(c, S, G) == pytest.approx(X, rel=1e-10)
        assert larc.kinking_strength(c, 0.8 * S, G) < X
        assert larc.kinking_strength(c, S, 0.8 * G) < X
        # Without the rotation under load a strength proportional to S_L
        # would lose what S_L loses; part of the rotation is already there.
        assert 0.8 * X < larc.kinking_strength(c, 0.8 * S, G) < 0.9 * X

    @pytest.mark.parametrize('rule', ['stiffness', 'empirical'])
    def test_the_porous_ply_kinks_at_the_kinking_strength(self, rule):
        for Vp in (0.01, 0.03, 0.05):
            ply = _ply(Vp=Vp, rule=rule)
            lam = _load_factor([[-1.0, 0, 0, 0, 0, 0]], ply)[0]
            assert lam == pytest.approx(larc.kinking_strength(
                larc.larc04_constants(T800), ply.SL, ply.G12), rel=1e-8)
            assert lam < T800.sigma_1c

    @pytest.mark.parametrize('name', sorted(MATERIALS))
    def test_the_compression_slope_from_the_shear_law_alone(self, name):
        """The porous compressive strength uses the calibrated *shear*
        coefficient (6.0) and the porous shear modulus only. The slope it
        gives, 4.5 to 5.6 across the presets, is below the compression
        coefficient in use (6.9) and within one standard deviation of the mean
        of the compression studies (5.9 ± 3.6)."""
        mat = MATERIALS[name]
        ply = _ply(mat, 0.03, 'empirical')
        alpha = -math.log(_load_factor([[-1.0, 0, 0, 0, 0, 0]], ply)[0]
                          / mat.sigma_1c) / 0.03
        assert 4.5 < alpha < 5.6
        assert Calibration.JUDD_WRIGHT_ALPHA_QI['compression'] == 6.9

    def test_what_a_curved_shear_law_would_change(self):
        """The theory page's table: with ``gamma = tau / G + beta tau^3`` the predicted
        loss of IM7/8552 depends on what voids do to the curved part. If it shrinks
        with the shear strength the result is the linear law's, whatever ``beta``."""
        mat, beta, Vp = MATERIALS['IM7_8552_epoxy'], 2.98e-8, 0.03
        c = larc.larc04_constants(mat)
        ply = _ply(mat, Vp, 'empirical')
        rs, rg = ply.SL / mat.tau_12, ply.G12 / mat.G12
        tau = np.linspace(1e-3, 300.0, 60_001)

        def strength(phi_0, G, b, SL):
            """The load at the matrix's failure (eq. 88) or the highest one with an
            equilibrium (eq. 97), whichever comes first, and whether it is the first."""
            phi = phi_0 + tau / G + b * tau ** 3
            t, phi = tau[phi < 0.7], phi[phi < 0.7]
            load = 2.0 * t / np.sin(2.0 * phi)
            failed = load * (np.sin(phi) * np.cos(phi) - c.eta_L * np.sin(phi) ** 2) >= SL
            first = int(np.argmax(failed)) if failed.any() else t.size
            last = int(np.argmax(load))
            return (load[first], True) if first <= last else (load[last], False)

        def kept(b, porous_b):
            lo, hi = 1e-6, 0.2            # phi_0 from the pristine strength
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if strength(mid, mat.G12, b, mat.tau_12)[0] > mat.sigma_1c \
                    else (lo, mid)
            return strength(lo, ply.G12, porous_b, ply.SL)[0] / mat.sigma_1c

        linear = larc.kinking_strength(c, ply.SL, ply.G12) / mat.sigma_1c
        assert kept(0.0, 0.0) == pytest.approx(linear, abs=1e-3)
        for b in (3e-9, 1e-8, beta):
            assert kept(b, b / rs ** 3) == pytest.approx(linear, abs=2e-3)
        assert [round(kept(beta, b), 2) for b in (beta / rs ** 3, beta / rg ** 3, beta)] == \
            [0.87, 0.96, 0.99]

    def test_no_compression_coefficient_enters(self, monkeypatch):
        """Changing the coefficient fitted to compression data changes no
        load factor (it does change the Hashin one)."""
        s = _random_states(60, seed=5)

        def both():
            strengths = failure.degraded_strengths(T800, SHAPE, 0.04,
                                                   strength_degradation='empirical')
            hashin = failure._point_load_factors(
                np.array([[-1.0, 0, 0, 0, 0, 0]]), strengths, 'hashin', None, None)
            return _load_factor(s, _ply(Vp=0.04, rule='empirical')), hashin

        before, hashin = both()
        monkeypatch.setitem(Calibration.JUDD_WRIGHT_ALPHA_QI, 'compression', 1.0)
        after, hashin_after = both()
        np.testing.assert_allclose(after, before, rtol=1e-9)
        assert hashin_after[0] > 1.1 * hashin[0]


# ----------------------------------------------------------------------
# Through the FE path
# ----------------------------------------------------------------------

MAT4 = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=4)
LAYUP = [0.0, 90.0, 90.0, 0.0]


@pytest.fixture(scope='module')
def coupon():
    pf = PorosityField(MAT4, 0.03, distribution='clustered')
    mesh = CompositeMesh(pf, MAT4, nx=8, ny=4, nz=4, ply_angles=LAYUP)
    return pf, mesh, FESolver(mesh, MAT4, pf, ply_angles=LAYUP)


class TestFEPath:
    @pytest.mark.parametrize('loading, kw', [
        ('compression', {}), ('tension', {}), ('shear', {}),
        ('compression', {'delta_T': -150.0}), ('thermal', {'delta_T': -150.0})])
    def test_only_the_failure_results_change(self, coupon, loading, kw):
        pf, mesh, fe = coupon
        r = fe.solve(loading, failure_criterion='larc04', **kw)
        h = fe.solve(loading, failure_criterion='hashin', **kw)
        assert r.failure_criterion == 'larc04'
        np.testing.assert_array_equal(r.stress_local, h.stress_local)
        assert r.knockdown == h.knockdown or math.isnan(r.knockdown)
        assert set(r.failure_mode_maxima) == set(h.failure_mode_maxima)
        assert r.failure_mode_maxima['delamination'] == pytest.approx(
            h.failure_mode_maxima['delamination'], rel=1e-12)
        assert r.max_failure_index == max(r.failure_mode_maxima.values())
        np.testing.assert_allclose(
            np.maximum.reduce(list(r.per_element_mode_failure_index.values())),
            r.per_element_failure_index)
        assert r.failure_mode_indices['max_fi'] == r.max_failure_index
        assert math.isfinite(r.first_ply_failure_load_factor)

    def test_the_load_factor_brings_the_index_to_one(self, coupon):
        pf, mesh, fe = coupon
        r = fe.solve('compression', failure_criterion='larc04')
        args = (mesh.porosity, mesh.elements, MAT4, SHAPE, 'larc04')
        fi, _, modes = failure.evaluate_failure(
            r.first_ply_failure_load_factor * r.stress_local, *args)
        assert fi == pytest.approx(1.0, rel=1e-8)
        assert max((k for k in modes if k != 'max_fi'), key=modes.get) == 'fiber_c'
        lam = failure._element_load_factors(r.stress_local, *args)
        assert lam.min() == r.first_ply_failure_load_factor

    def test_a_ud_coupon_loses_what_the_ply_loses(self):
        """A unidirectional coupon with a uniform field: the ratio of the
        first-ply-failure loads is the ply's kinking strength retention."""
        mat = dataclasses.replace(T800, n_plies=4)

        def load(Vp):
            pf = PorosityField(mat, Vp)
            mesh = CompositeMesh(pf, mat, nx=8, ny=4, nz=4, ply_angles='UD')
            r = FESolver(mesh, mat, pf, ply_angles='UD', failure_criterion='larc04',
                         strength_degradation='empirical').solve('compression')
            return r.first_ply_failure_load_factor * r.effective_modulus

        ply = _ply(mat, 0.04, 'empirical')
        assert load(0.04) / load(0.0) == pytest.approx(larc.kinking_strength(
            larc.larc04_constants(mat), ply.SL, ply.G12) / mat.sigma_1c, rel=1e-3)

    def test_voids_and_empty_models(self, coupon):
        """Skipped elements read 0 and have no load factor; a model of
        nothing but voids does not fail."""
        pf, mesh, fe = coupon
        r = fe.solve('compression', failure_criterion='larc04')
        args = (r.stress_local, mesh.porosity, mesh.elements, MAT4, SHAPE, 'larc04')
        _, per, _ = failure.evaluate_failure(*args, void_elements=[0, 5])
        assert per[0] == per[5] == 0.0 and per[1] > 0.0
        lam = failure._element_load_factors(*args, void_elements=[0, 5])
        assert np.isinf(lam[[0, 5]]).all()
        everything = np.arange(mesh.n_elements)
        assert failure.evaluate_failure(*args, void_elements=everything)[0] == 0.0
        assert failure.first_ply_failure_load_factor(
            *args, void_elements=everything) == math.inf
        with pytest.raises(ValueError, match="prestress_local has shape"):
            failure._element_load_factors(*args, prestress_local=np.zeros((1, 8, 6)))
        broken = r.stress_local.copy()
        broken[3, 2, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite at element 3"):
            failure.evaluate_failure(broken, *args[1:])

    def test_a_hybrid_stack(self):
        carbon, glass = MATERIALS['T700_epoxy'], MATERIALS['glass_epoxy']
        stack = PlyStack([glass, carbon, carbon, glass], 0.2)
        pf = PorosityField(stack, 0.02)
        mesh = CompositeMesh(pf, stack, nx=6, ny=4, nz=4, ply_angles=LAYUP)
        fe = FESolver(mesh, stack, pf, ply_angles=LAYUP, failure_criterion='larc04')
        r = fe.solve('compression')
        for i, mat in enumerate(stack.materials):
            sel = mesh.elem_material_ids == i
            _, per, _ = failure.evaluate_failure(
                r.stress_local[sel], mesh.porosity, mesh.elements[sel], mat, SHAPE, 'larc04')
            np.testing.assert_allclose(r.per_element_failure_index[sel], per, rtol=1e-12)
        env = fe.failure_envelope(('Nx', 'Ny'), 8)
        assert env.criterion == 'larc04' and np.all(env.load_factors > 0.0)

    def test_an_envelope(self):
        """The envelope's points sit on the criterion, with the kinking and
        matrix modes named, and the calibrated rule shrinks it."""
        mat = dataclasses.replace(T800, n_plies=4)
        pf = PorosityField(mat, 0.03)
        mesh = CompositeMesh(pf, mat, nx=6, ny=4, nz=4, ply_angles=LAYUP)
        response = FESolver(mesh, mat, pf, ply_angles=LAYUP).in_plane()
        env = response.failure_envelope(('Nx', 'Ny'), 16, failure_criterion='larc04',
                                        strength_degradation='empirical')
        for k in range(0, 16, 3):
            r = response.results(resultants=env.resultants[k], failure_criterion='larc04',
                                 strength_degradation='empirical')
            assert r.max_failure_index == pytest.approx(1.0, rel=1e-7)
        assert 'fiber_c' in env.governing_mode and 'matrix_t' in env.governing_mode
        assert np.all(env.retention < 1.0)
        assert env.summary()['criterion'] == 'larc04'
        from porosity_fe import FEVisualizer
        fig = FEVisualizer.plot_failure_envelope(env)
        assert any('LaRC04' in t.get_text() for t in fig.axes[0].texts)
        import matplotlib.pyplot as plt
        plt.close(fig)
        thick = dataclasses.replace(mat, sigma_1c=6000.0)
        bad = FESolver(CompositeMesh(PorosityField(thick, 0.0), thick, nx=6, ny=4, nz=4,
                                     ply_angles=LAYUP), thick, PorosityField(thick, 0.0),
                       ply_angles=LAYUP).in_plane()
        with pytest.raises(ValueError, match="cannot take this ply"):
            bad.failure_envelope(('Nx', 'Ny'), 8, failure_criterion='larc04')

    def test_export_and_studies_record_it(self, coupon, tmp_path):
        import jsonschema

        from porosity_fe import (
            fe_porosity_uncertainty,
            refinement_study,
            save_failure_envelope_to_json,
            save_fe_uncertainty_to_json,
        )
        schema = json.loads(_SCHEMA.read_text(encoding='utf-8'))
        pf, mesh, fe = coupon

        def validated(path):
            doc = json.loads(path.read_text(encoding='utf-8'))
            jsonschema.validate(doc, schema)
            return doc

        FESolver.export_results(fe.solve('compression', failure_criterion='larc04'),
                                tmp_path / 'fe.json')
        assert validated(tmp_path / 'fe.json')['failure']['criterion'] == 'larc04'
        save_failure_envelope_to_json(
            fe.failure_envelope(('Nx', 'Ny'), 8, failure_criterion='larc04'),
            tmp_path / 'env.json')
        assert validated(tmp_path / 'env.json')['failure_envelope']['criterion'] == 'larc04'
        kw = dict(n_samples=2, seed=1, cov=0.3, correlation_length=10.0,
                  ply_angles=LAYUP, mesh_res=(6, 3, 4))
        study = fe_porosity_uncertainty(MAT4, 0.03, 'compression',
                                        failure_criterion='larc04', **kw)
        assert study.failure_criterion == 'larc04'
        save_fe_uncertainty_to_json(study, tmp_path / 'uq.json')
        assert validated(tmp_path / 'uq.json')['fe_uq']['failure_criterion'] == 'larc04'
        assert fe_porosity_uncertainty(MAT4, 0.03, 'compression',
                                       **kw).failure_criterion == 'tsai_wu'
        refined = refinement_study(
            MAT4, 0.03, 'compression', resolutions=[(4, 2, 4), (6, 3, 4), (8, 4, 4)],
            ply_angles=LAYUP, failure_criterion='larc04')
        assert refined.levels[-1].max_failure_index > 0.0

    def test_onset_and_cards_do_not_take_it_as_theirs(self):
        """The interlaminar stand-ins of the criterion are Hashin's."""
        assert failure._S13_STAND_IN['larc04'] == failure._S13_STAND_IN['hashin']
        assert 'larc04' in failure.SUPPORTED_FAILURE_CRITERIA
        assert FESolver.SUPPORTED_FAILURE_CRITERIA == failure.SUPPORTED_FAILURE_CRITERIA
