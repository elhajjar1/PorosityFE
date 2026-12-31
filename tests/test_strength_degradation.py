"""``FESolver(..., strength_degradation='empirical')``: the opt-in rule that
puts each ply strength on the calibrated Judd-Wright law of its mode at the
element's void content, and its threading through the FE path.

The default ``'stiffness'`` (the ``sqrt(stiffness retention)`` heuristic)
must stay bit-identical, and the rule must change only strength-based
results: never the stiffness, the stresses or the knockdown.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    Calibration,
    CompositeMesh,
    FESolver,
    PlyStack,
    PorosityField,
    StrengthDegradation,
)
from porosity_fe._types import (
    _DEFAULT_STRENGTH_DEGRADATION,
    _UNRECORDED_STRENGTH_DEGRADATION,
    STRENGTH_DEGRADATIONS,
)
from porosity_fe.fe import failure

T800 = MATERIALS['T800_epoxy']
SPHERE = (1.0, 1.0, 1.0)
PENNY = (3.0, 3.0, 0.3)
ALPHA = {**Calibration.JUDD_WRIGHT_ALPHA_QI,
         'interlaminar_tension': Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION}

#: Field of each strength ``degraded_strengths`` returns, in its order.
FIELDS = ('sigma_1t', 'sigma_1c', 'sigma_2t', 'sigma_2c', 'tau_12', 'tau_ilss')

_SCHEMA = Path(__file__).resolve().parent.parent / 'validation' / 'schemas' / \
    'porosity_results_schema.json'


# ----------------------------------------------------------------------
# The rule
# ----------------------------------------------------------------------

class TestRule:
    def test_values_and_default(self):
        import porosity_fe
        assert get_args(StrengthDegradation) == STRENGTH_DEGRADATIONS == (
            'empirical', 'stiffness')
        assert _DEFAULT_STRENGTH_DEGRADATION == 'empirical'
        # What a result that does not record a rule was computed with.
        assert _UNRECORDED_STRENGTH_DEGRADATION == 'stiffness'
        assert 'StrengthDegradation' in porosity_fe.__all__
        assert failure.STRENGTH_DEGRADATIONS is STRENGTH_DEGRADATIONS

    def test_each_strength_takes_the_coefficient_of_its_mode(self):
        """The mapping is the documented one, every mode is a calibrated
        one, and the factor is ``exp(-alpha Vp)``."""
        assert failure.EMPIRICAL_STRENGTH_MODES == {
            'sigma_1t': 'tension', 'sigma_1c': 'compression',
            'sigma_2t': 'transverse_tension', 'sigma_2c': 'shear',
            'tau_12': 'shear', 'tau_ilss': 'ilss',
            'sigma_3t': 'interlaminar_tension', 'tau_13': 'ilss'}
        assert set(failure.EMPIRICAL_STRENGTH_MODES.values()) - {'interlaminar_tension'} \
            == set(Calibration.JUDD_WRIGHT_ALPHA_QI)
        for strength, mode in failure.EMPIRICAL_STRENGTH_MODES.items():
            assert failure.empirical_strength_factor(strength, 0.0) == 1.0
            for Vp in (0.005, 0.03, 0.05, 0.2):
                assert failure.empirical_strength_factor(strength, Vp) == pytest.approx(
                    math.exp(-ALPHA[mode] * Vp), rel=1e-14)
        # The coefficients this rule was validated with.
        assert ALPHA == {'compression': 6.9, 'tension': 3.9, 'shear': 6.0,
                         'ilss': 10.0, 'transverse_tension': 6.6,
                         'interlaminar_tension': 10.0}
        assert failure.EMPIRICAL_STRENGTH_VP_MAX == 0.05

    def test_unknown_names_are_rejected(self):
        with pytest.raises(ValueError, match="Unknown strength 'sigma_1'"):
            failure.empirical_strength_factor('sigma_1', 0.02)
        for call in (
            lambda: failure.degraded_strengths(T800, SPHERE, 0.03,
                                               strength_degradation='judd'),  # type: ignore[arg-type]
            lambda: failure.degraded_interlaminar_strengths(
                T800, SPHERE, 0.03, strength_degradation='judd'),  # type: ignore[arg-type]
            lambda: failure._check_strength_degradation('judd'),
        ):
            with pytest.raises(ValueError, match="Unknown strength_degradation 'judd'"):
                call()

    def test_default_is_the_calibrated_rule_bit_for_bit(self):
        for radii in (SPHERE, PENNY):
            for mapping in ('isotropic', 'directional'):
                assert failure.degraded_strengths(
                    T800, radii, 0.03, porosity_degradation=mapping) == \
                    failure.degraded_strengths(
                        T800, radii, 0.03, porosity_degradation=mapping,
                        strength_degradation='empirical')
        mat = dataclasses.replace(T800, sigma_3t=50.0, tau_13=80.0)
        assert failure.degraded_interlaminar_strengths(mat, PENNY, 0.03) == \
            failure.degraded_interlaminar_strengths(
                mat, PENNY, 0.03, strength_degradation='empirical')

    @pytest.mark.parametrize('Vp', [0.0, 0.01, 0.03, 0.05])
    def test_empirical_strengths(self, Vp):
        """Each strength is the material's times its factor, whatever the
        void shape and the stiffness mapping; no porosity, no loss."""
        expected = tuple(getattr(T800, f) * math.exp(
            -ALPHA[failure.EMPIRICAL_STRENGTH_MODES[f]] * Vp) for f in FIELDS)
        for radii in (SPHERE, PENNY):
            for mapping in ('isotropic', 'directional'):
                st = failure.degraded_strengths(
                    T800, radii, Vp, porosity_degradation=mapping,
                    strength_degradation='empirical')
                assert st == pytest.approx(expected, rel=1e-14)
        if Vp == 0.0:
            assert st == tuple(float(getattr(T800, f)) for f in FIELDS)
            assert st == pytest.approx(failure.degraded_strengths(T800, SPHERE, 0.0),
                                       rel=1e-12)

    def test_it_loses_more_than_the_heuristic(self):
        """At 3 % voids the heuristic keeps 96 % of a matrix strength and
        all of a fibre one; the calibrated law keeps 74 to 89 %."""
        heuristic = failure.degraded_strengths(T800, SPHERE, 0.03,
                                               strength_degradation='stiffness')
        empirical = failure.degraded_strengths(T800, SPHERE, 0.03,
                                               strength_degradation='empirical')
        base = [getattr(T800, f) for f in FIELDS]
        assert all(e < h for e, h in zip(empirical, heuristic, strict=True))
        assert [round(h / b, 3) for h, b in zip(heuristic, base, strict=True)] == \
            [1.0, 1.0, 0.959, 0.959, 0.959, 0.959]
        assert [round(e / b, 3) for e, b in zip(empirical, base, strict=True)] == \
            [0.89, 0.813, 0.82, 0.835, 0.835, 0.741]

    def test_strength_floor(self):
        weak = dataclasses.replace(T800, sigma_2t=0.5)
        st = failure.degraded_strengths(weak, SPHERE, 0.99,
                                        strength_degradation='empirical')
        assert 0.5 * math.exp(-ALPHA['transverse_tension'] * 0.99) \
            < Calibration.STRENGTH_FLOOR_MPA
        assert st[2] == Calibration.STRENGTH_FLOOR_MPA

    def test_interlaminar_strengths(self):
        """Both slots are always filled and take the factor of their own
        mode, ``Z_t`` the interlaminar-tension one (not the transverse-tension
        one, even when ``Y_t`` stands in for it) and ``S_13`` the
        interlaminar-shear one, whether the material sets the strength or
        the criterion's stand-in fills it, under either stiffness mapping."""
        Vp = 0.03
        f_tt, f_ilss = (math.exp(-ALPHA[m] * Vp) for m in ('interlaminar_tension', 'ilss'))
        mat = dataclasses.replace(T800, sigma_3t=50.0, tau_13=80.0)
        for mapping in ('isotropic', 'directional'):
            Zt, S13 = failure.degraded_interlaminar_strengths(
                mat, PENNY, Vp, porosity_degradation=mapping, criterion='hashin',
                strength_degradation='empirical')
            assert (Zt, S13) == pytest.approx((50.0 * f_tt, 80.0 * f_ilss), rel=1e-14)
            for criterion, field in (('tsai_wu', 'tau_12'), ('max_stress', 'tau_12'),
                                     ('hashin', 'tau_ilss'), ('brewer_lagace', 'tau_ilss')):
                Zt, S13 = failure.degraded_interlaminar_strengths(
                    T800, PENNY, Vp, porosity_degradation=mapping,
                    criterion=criterion, strength_degradation='empirical')
                assert Zt == pytest.approx(T800.sigma_2t * f_tt, rel=1e-14)
                assert S13 == pytest.approx(getattr(T800, field) * f_ilss, rel=1e-14)
        # A material that sets tau_13 to its stand-in changes nothing.
        same = dataclasses.replace(T800, tau_13=T800.tau_12)
        assert failure.degraded_interlaminar_strengths(
            same, SPHERE, Vp, criterion='tsai_wu', strength_degradation='empirical')[1] == \
            failure.degraded_interlaminar_strengths(
                T800, SPHERE, Vp, criterion='tsai_wu', strength_degradation='empirical')[1]
        with pytest.raises(ValueError, match="strength_degradation='empirical' needs the "
                                             "criterion"):
            failure.degraded_interlaminar_strengths(T800, SPHERE, Vp,
                                                    strength_degradation='empirical')
        # The heuristic still leaves an unset strength to the criterion.
        assert failure.degraded_interlaminar_strengths(
            T800, SPHERE, Vp, strength_degradation='stiffness') == (None, None)

    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin', 'max_stress'])
    def test_interlaminar_shear_follows_its_own_law_under_every_criterion(self, criterion):
        """Under pure ``13`` shear the load factor loses ``exp(-10 Vp)``,
        the short-beam law, whichever strength the criterion reads there;
        pure in-plane shear loses ``exp(-8 Vp)``."""
        mat = dataclasses.replace(T800, n_plies=4)
        Vp = 0.04
        pf = PorosityField(mat, Vp)
        mesh = CompositeMesh(pf, mat, nx=2, ny=2, nz=4, ply_angles='UD')
        pristine = CompositeMesh(PorosityField(mat, 0.0), mat, nx=2, ny=2, nz=4,
                                 ply_angles='UD')

        def retention(component):
            s = np.zeros((mesh.n_elements, 8, 6))
            s[:, :, component] = 10.0
            lam = [failure.first_ply_failure_load_factor(
                s, m.porosity, m.elements, mat, SPHERE, criterion,
                strength_degradation='empirical') for m in (mesh, pristine)]
            return lam[0] / lam[1]

        assert retention(4) == pytest.approx(math.exp(-ALPHA['ilss'] * Vp), rel=1e-12)
        assert retention(5) == pytest.approx(math.exp(-ALPHA['shear'] * Vp), rel=1e-12)


# ----------------------------------------------------------------------
# Failure criteria and load factors
# ----------------------------------------------------------------------

def _random_state(seed=3):
    """Random ply-local stresses on a porous 4-ply mesh, every component
    large enough to govern somewhere."""
    mat = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=4)
    pf = PorosityField(mat, 0.03, distribution='clustered', seed=1)
    mesh = CompositeMesh(pf, mat, nx=3, ny=2, nz=4, ply_angles=[0, 90, 90, 0])
    rng = np.random.default_rng(seed)
    scale = np.array([600.0, 30.0, 30.0, 40.0, 40.0, 40.0])
    s = rng.normal(size=(mesh.n_elements, 8, 6)) * scale
    pre = rng.normal(size=s.shape) * scale * 0.3
    return mat, mesh, s, pre


class TestCriteria:
    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin', 'max_stress'])
    def test_default_is_the_calibrated_rule_bit_for_bit(self, criterion):
        mat, mesh, s, pre = _random_state()
        args = (s, mesh.porosity, mesh.elements, mat, SPHERE, criterion)
        a = failure.evaluate_failure(*args)
        b = failure.evaluate_failure(*args, strength_degradation='empirical')
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(
            failure._element_load_factors(*args, prestress_local=pre),
            failure._element_load_factors(*args, prestress_local=pre,
                                          strength_degradation='empirical'))
        assert failure.first_ply_failure_load_factor(*args) == \
            failure.first_ply_failure_load_factor(*args, strength_degradation='empirical')

    def test_maximum_stress_reads_the_factor_directly(self):
        """Under one stress component the maximum-stress load factor is the
        degraded strength over the stress, so the rule's factor shows up
        exactly: fibre compression loses ``exp(-6.9 Vp)``."""
        mat = dataclasses.replace(T800, n_plies=4)
        Vp = 0.04
        pf = PorosityField(mat, Vp)
        mesh = CompositeMesh(pf, mat, nx=2, ny=2, nz=4, ply_angles='UD')
        for component, sign, field in ((0, -1.0, 'sigma_1c'), (0, 1.0, 'sigma_1t'),
                                       (1, 1.0, 'sigma_2t'), (5, 1.0, 'tau_12')):
            s = np.zeros((mesh.n_elements, 8, 6))
            s[:, :, component] = sign * 100.0
            lam = failure.first_ply_failure_load_factor(
                s, mesh.porosity, mesh.elements, mat, SPHERE, 'max_stress',
                strength_degradation='empirical')
            factor = math.exp(-ALPHA[failure.EMPIRICAL_STRENGTH_MODES[field]] * Vp)
            assert lam == pytest.approx(getattr(mat, field) * factor / 100.0, rel=1e-12)

    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin', 'max_stress'])
    def test_the_index_rises_and_the_load_factor_falls(self, criterion):
        mat, mesh, s, _ = _random_state()
        args = (s, mesh.porosity, mesh.elements, mat, SPHERE, criterion)
        fi_h, per_h, _ = failure.evaluate_failure(*args, strength_degradation='stiffness')
        fi_e, per_e, _ = failure.evaluate_failure(*args, strength_degradation='empirical')
        assert fi_e > fi_h
        lam_h = failure._element_load_factors(*args, strength_degradation='stiffness')
        lam_e = failure._element_load_factors(*args, strength_degradation='empirical')
        assert np.all(lam_e < lam_h)
        if criterion != 'tsai_wu':
            # Separate-mode indices only rise when every strength falls.
            assert np.all(per_e >= per_h)

    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin', 'max_stress'])
    def test_load_factor_paths_agree(self, criterion):
        """The load factor is the scale that brings the index of the same
        rule to one, and the public function is the minimum over elements,
        with and without a prestress."""
        mat, mesh, s, pre = _random_state()
        pre = 0.5 * pre           # safe on its own under the empirical strengths
        args = (mesh.porosity, mesh.elements, mat, SPHERE, criterion)
        lam = failure._element_load_factors(s, *args, strength_degradation='empirical')
        assert failure.first_ply_failure_load_factor(
            s, *args, strength_degradation='empirical') == float(lam.min())
        fi, _, _ = failure.evaluate_failure(float(lam.min()) * s, *args,
                                            strength_degradation='empirical')
        assert fi == pytest.approx(1.0, rel=1e-9)
        np.testing.assert_allclose(
            failure._element_load_factors(s, *args, prestress_local=0.0 * pre,
                                          strength_degradation='empirical'),
            lam, rtol=1e-9)
        assert failure.evaluate_failure(pre, *args,
                                        strength_degradation='empirical')[0] < 1.0
        lam_p = failure._element_load_factors(s, *args, prestress_local=pre,
                                              strength_degradation='empirical')
        lam_min = float(lam_p.min())
        assert failure.first_ply_failure_load_factor(
            s, *args, prestress_local=pre, strength_degradation='empirical') == lam_min
        assert 0.0 < lam_min < float(lam.max())
        fi_p, _, _ = failure.evaluate_failure(lam_min * s + pre, *args,
                                              strength_degradation='empirical')
        assert fi_p == pytest.approx(1.0, rel=1e-9)

    def test_a_prestress_beyond_the_empirical_strengths_leaves_no_margin(self):
        """A residual stress the heuristic strengths carry can already fail
        the calibrated ones: the load factor is then zero, not negative."""
        mat, mesh, s, pre = _random_state()
        args = (mesh.porosity, mesh.elements, mat, SPHERE, 'tsai_wu')
        assert failure.evaluate_failure(pre, *args, strength_degradation='stiffness')[0] < 1.0
        assert failure.evaluate_failure(pre, *args, strength_degradation='empirical')[0] > 1.0
        assert failure.first_ply_failure_load_factor(
            s, *args, prestress_local=pre, strength_degradation='stiffness') > 0.0
        assert failure.first_ply_failure_load_factor(
            s, *args, prestress_local=pre, strength_degradation='empirical') == 0.0

    def test_a_hybrid_stack_takes_each_material_s_strengths(self):
        """The rule reaches every material of a ply stack: the stack's
        index is the per-material evaluation, merged."""
        carbon = MATERIALS['T800_epoxy']
        glass = MATERIALS['glass_epoxy']
        stack = PlyStack([carbon, glass, glass, carbon], 0.2)
        pf = PorosityField(stack, 0.03)
        mesh = CompositeMesh(pf, stack, nx=3, ny=2, nz=4, ply_angles=[0, 90, 90, 0])
        rng = np.random.default_rng(5)
        s = rng.normal(size=(mesh.n_elements, 8, 6)) * np.array(
            [400.0, 20.0, 20.0, 25.0, 25.0, 25.0])
        ids = mesh.elem_material_ids
        fi, per, _ = failure.evaluate_failure(
            s, mesh.porosity, mesh.elements, stack, SPHERE, 'max_stress',
            element_material_ids=ids, strength_degradation='empirical')
        for i, mat in enumerate(stack.materials):
            sel = ids == i
            _, per_one, _ = failure.evaluate_failure(
                s[sel], mesh.porosity, mesh.elements[sel], mat, SPHERE, 'max_stress',
                strength_degradation='empirical')
            np.testing.assert_allclose(per[sel], per_one, rtol=1e-13)
        assert fi == pytest.approx(per.max(), rel=1e-13)
        heuristic, _, _ = failure.evaluate_failure(
            s, mesh.porosity, mesh.elements, stack, SPHERE, 'max_stress',
            element_material_ids=ids, strength_degradation='stiffness')
        assert fi > heuristic
        lam = failure.first_ply_failure_load_factor(
            s, mesh.porosity, mesh.elements, stack, SPHERE, 'max_stress',
            element_material_ids=ids, strength_degradation='empirical')
        assert lam == pytest.approx(1.0 / fi, rel=1e-12)

    def test_unknown_rule_is_rejected(self):
        mat, mesh, s, _ = _random_state()
        args = (s, mesh.porosity, mesh.elements, mat, SPHERE, 'tsai_wu')
        with pytest.raises(ValueError, match="Unknown strength_degradation 'sqrt'"):
            failure.evaluate_failure(*args, strength_degradation='sqrt')  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown strength_degradation 'sqrt'"):
            failure.first_ply_failure_load_factor(
                *args, strength_degradation='sqrt')  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# Threading through the FE path
# ----------------------------------------------------------------------

#: A thin 4-ply cross-ply of the AS4/3501-6 preset (it has CTEs), so the
#: thermal path runs too.
MAT4 = dataclasses.replace(MATERIALS['AS4_3501_6_epoxy'], n_plies=4)
LAYUP = [0.0, 90.0, 90.0, 0.0]

#: Fields of ``FieldResults`` the rule may change; every other one must be
#: bit-identical between the two rules.
STRENGTH_FIELDS = {
    'strength_degradation', 'max_failure_index', 'per_element_failure_index',
    'failure_mode_indices', 'failure_mode_maxima', 'per_element_mode_failure_index',
    'first_ply_failure_load_factor', 'interior_first_ply_failure_load_factor',
    'interior_max_failure_index', 'residual_max_failure_index',
}


def _coupon(Vp: float = 0.03, distribution: str = 'clustered'):
    pf = PorosityField(MAT4, Vp, distribution=distribution, seed=1)
    mesh = CompositeMesh(pf, MAT4, nx=6, ny=3, nz=4, ply_angles=LAYUP)
    return pf, mesh


def _same(x, y) -> bool:
    if x is None or y is None or isinstance(x, (str, bool)):
        return x == y
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    if dataclasses.is_dataclass(x):
        return all(_same(getattr(x, f.name), getattr(y, f.name))
                   for f in dataclasses.fields(x))
    return bool(np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True))


class TestFEThreading:
    def test_attribute_and_validation(self):
        pf, mesh = _coupon()
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP)
        assert fe.strength_degradation == 'empirical'
        fe_h = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation='stiffness')
        assert fe_h.strength_degradation == 'stiffness'
        with pytest.raises(ValueError, match="Unknown strength_degradation 'Empirical'"):
            FESolver(mesh, MAT4, pf, strength_degradation='Empirical')  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown strength_degradation 'x'"):
            fe.solve('compression', strength_degradation='x')  # type: ignore[arg-type]

    @pytest.mark.parametrize('loading, kw', [
        ('compression', {}), ('tension', {}), ('shear', {}),
        ('compression', {'delta_T': -150.0}), ('thermal', {'delta_T': -150.0}),
    ])
    @pytest.mark.parametrize('criterion', ['tsai_wu', 'hashin'])
    def test_only_the_strength_results_change(self, loading, kw, criterion):
        """Displacement, stresses, stiffness, knockdown and everything else
        that is not a failure quantity are bit-identical between the rules;
        the failure index rises and the load factor falls."""
        pf, mesh = _coupon()
        a = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                     strength_degradation='stiffness').solve(
            loading, failure_criterion=criterion, **kw)
        b = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                     strength_degradation='empirical').solve(
            loading, failure_criterion=criterion, **kw)
        assert (a.strength_degradation, b.strength_degradation) == ('stiffness', 'empirical')
        names = {f.name for f in dataclasses.fields(a)}
        assert STRENGTH_FIELDS <= names
        for name in sorted(names - STRENGTH_FIELDS):
            assert _same(getattr(a, name), getattr(b, name)), name
        assert b.max_failure_index > a.max_failure_index
        assert b.first_ply_failure_load_factor < a.first_ply_failure_load_factor
        if 'delta_T' in kw and loading != 'thermal':
            assert b.residual_max_failure_index > a.residual_max_failure_index

    def test_no_porosity_no_difference(self):
        """A pristine laminate has nothing to degrade under either rule."""
        pf, mesh = _coupon(Vp=0.0, distribution='uniform')
        a = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                     strength_degradation='stiffness').solve('compression')
        b = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                     strength_degradation='empirical').solve('compression')
        assert b.max_failure_index == pytest.approx(a.max_failure_index, rel=1e-12)
        assert b.first_ply_failure_load_factor == pytest.approx(
            a.first_ply_failure_load_factor, rel=1e-12)

    def test_the_keyword_of_solve_overrides_for_one_call(self):
        """``solve(strength_degradation=)`` is the result of a solver built
        with that rule, leaves the solver's rule alone, and reuses the
        factorization (the stiffness does not depend on the rule)."""
        pf, mesh = _coupon()
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation='stiffness')
        base = fe.solve('compression')
        lu_before = {k: e[2] for k, e in fe._lu_cache.items()}
        assert any(lu is not None for lu in lu_before.values())
        once = fe.solve('compression', strength_degradation='empirical')
        assert fe.strength_degradation == 'stiffness'
        assert fe._lu_cache.keys() == lu_before.keys()
        assert all(fe._lu_cache[k][2] is lu_before[k] for k in lu_before)
        built = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                         strength_degradation='empirical').solve('compression')
        assert once.strength_degradation == 'empirical'
        for f in dataclasses.fields(once):
            assert _same(getattr(once, f.name), getattr(built, f.name)), f.name
        again = fe.solve('compression')
        assert again.max_failure_index == base.max_failure_index
        back = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                        strength_degradation='empirical').solve(
            'compression', strength_degradation='stiffness')
        assert back.strength_degradation == 'stiffness'
        assert back.max_failure_index == base.max_failure_index

    def test_failure_metrics_follow_the_solver(self):
        """The solve's index and load factor are the empirical strengths
        evaluated on its stresses, and the solver's own helpers agree."""
        pf, mesh = _coupon()
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation='empirical')
        r = fe.solve('compression', failure_criterion='hashin')
        args = (r.stress_local, mesh.porosity, mesh.elements, MAT4, pf.void_shape_radii,
                'hashin')
        fi, per, _ = failure.evaluate_failure(*args, void_elements=mesh.void_elements,
                                              strength_degradation='empirical')
        lam = failure.first_ply_failure_load_factor(
            *args, void_elements=mesh.void_elements, strength_degradation='empirical')
        assert r.max_failure_index == fi
        np.testing.assert_array_equal(r.per_element_failure_index, per)
        assert r.first_ply_failure_load_factor == lam
        assert fe._degraded_strengths(0.03) == failure.degraded_strengths(
            MAT4, pf.void_shape_radii, 0.03, strength_degradation='empirical')

    def test_ud_ply_under_compression_reads_the_calibrated_loss(self):
        """A unidirectional ply under the maximum-stress criterion: the
        first-ply-failure load factor of the porous coupon over the pristine
        one is the strength retention over the stiffness retention (the
        coupon is strained, so a softer ply carries less stress)."""
        mat = dataclasses.replace(T800, n_plies=4)
        Vp = 0.03

        def solve(vp, rule):
            pf = PorosityField(mat, vp)
            mesh = CompositeMesh(pf, mat, nx=6, ny=3, nz=4, ply_angles='UD')
            return FESolver(mesh, mat, pf, ply_angles='UD',
                            strength_degradation=rule).solve(
                'compression', failure_criterion='max_stress')

        pristine = solve(0.0, 'empirical')
        porous = solve(Vp, 'empirical')
        ratio = porous.first_ply_failure_load_factor / pristine.first_ply_failure_load_factor
        stiffness = porous.effective_modulus / pristine.effective_modulus
        assert ratio * stiffness == pytest.approx(math.exp(-ALPHA['compression'] * Vp),
                                                  rel=2e-3)

    def test_a_hybrid_stack_solves_under_the_rule(self):
        carbon = MATERIALS['T800_epoxy']
        glass = MATERIALS['glass_epoxy']
        stack = PlyStack([carbon, glass, glass, carbon], 0.2)
        pf = PorosityField(stack, 0.03)
        mesh = CompositeMesh(pf, stack, nx=6, ny=3, nz=4, ply_angles=LAYUP)
        a = FESolver(mesh, stack, pf, ply_angles=LAYUP,
                     strength_degradation='stiffness').solve('tension')
        b = FESolver(mesh, stack, pf, ply_angles=LAYUP,
                     strength_degradation='empirical').solve('tension')
        assert b.knockdown == a.knockdown
        np.testing.assert_array_equal(a.stress_local, b.stress_local)
        assert b.max_failure_index > a.max_failure_index
        fi, _, _ = failure.evaluate_failure(
            b.stress_local, mesh.porosity, mesh.elements, stack, pf.void_shape_radii,
            'tsai_wu', void_elements=mesh.void_elements,
            element_material_ids=mesh.elem_material_ids,
            strength_degradation='empirical')
        assert b.max_failure_index == fi

    def test_extrapolation_is_logged(self, caplog):
        """Beyond 5 % local voids the empirical law is extrapolated: the
        solve says so, once, and only under the empirical rule."""
        pf, mesh = _coupon(Vp=0.04)                # clustered: the peak is above 5 %
        assert mesh.porosity.max() > 0.05
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP)
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            fe.solve('compression', strength_degradation='stiffness')
        assert 'calibration bound' not in caplog.text
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            fe.solve('compression')
        hits = [r for r in caplog.records if 'calibration bound' in r.getMessage()]
        assert len(hits) == 1
        assert "strength_degradation='empirical'" in hits[0].getMessage()
        assert 'Vp <= 0.05' in hits[0].getMessage()
        caplog.clear()
        pf_low, mesh_low = _coupon(Vp=0.02, distribution='uniform')
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            FESolver(mesh_low, MAT4, pf_low, ply_angles=LAYUP,
                     strength_degradation='empirical').solve('compression')
        assert 'calibration bound' not in caplog.text

    def test_a_study_reports_the_extrapolation_once(self, caplog):
        """A random-field study and a refinement study solve many times:
        each says once how many of its solves read the law beyond its
        calibration, with the largest local void content, instead of one
        note per solve. Outside a study a solve still logs its own."""
        from porosity_fe import fe_porosity_uncertainty, refinement_study
        from porosity_fe.fe import _postprocess

        def notes():
            return [r.getMessage() for r in caplog.records
                    if 'calibration bound' in r.getMessage()]

        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            study = fe_porosity_uncertainty(
                MAT4, 0.04, 'compression', n_samples=4, seed=2, cov=0.6,
                correlation_length=8.0, ply_angles=LAYUP, mesh_res=(6, 3, 4),
                strength_degradation='empirical')
        assert study.inputs['Vp_peak'].max() > 0.05
        (note,) = notes()
        assert "of 5 solves of the study (the nominal field and the draws)" in note
        assert "Vp <= 0.05" in note and "extrapolated" in note
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            # Clustered at 4 %: the midplane elements hold 6.4 %.
            refinement_study(MAT4, 0.04, 'compression', strength_degradation='empirical',
                             resolutions=[(4, 2, 4), (6, 3, 4), (8, 4, 4)],
                             ply_angles=LAYUP, porosity_config={'distribution': 'clustered'})
        (note,) = notes()
        assert "3 of 3 levels have elements" in note
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            fe_porosity_uncertainty(
                MAT4, 0.01, 'compression', n_samples=2, seed=2, cov=0.1,
                correlation_length=8.0, ply_angles=LAYUP, mesh_res=(6, 3, 4),
                strength_degradation='empirical')
        assert notes() == []                       # nothing beyond the bound
        # The collector nests and restores: after it, a solve logs again.
        pf, mesh = _coupon(Vp=0.04)
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation='empirical')
        with caplog.at_level(logging.WARNING, logger='porosity_fe'):
            with _postprocess.collect_strength_extrapolation() as outer:
                with _postprocess.collect_strength_extrapolation() as inner:
                    fe.solve('compression')
                fe.solve('compression')
            assert notes() == []
            assert len(inner) == len(outer) == 1 and inner[0][2] > 0.05
            _postprocess.log_strength_extrapolation([], 3)
            assert notes() == []
            fe.solve('compression')
        assert len(notes()) == 1

    def test_delamination_onset(self):
        """The onset check takes the rule of the solve by default and an
        explicit one when given: ``Z_t`` follows the interlaminar-tension
        law and the interlaminar shears the interlaminar-shear one."""
        from porosity_fe import delamination_onset
        pf, mesh = _coupon()
        fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation='stiffness')
        heuristic = fe.solve('tension')
        empirical = fe.solve('tension', strength_degradation='empirical')
        base = delamination_onset(heuristic, mesh, MAT4, Zc=200.0)
        d = delamination_onset(empirical, mesh, MAT4, Zc=200.0)
        np.testing.assert_array_equal(
            d.index, empirical.delamination_onset(mesh, MAT4, Zc=200.0).index)
        np.testing.assert_array_equal(
            d.index, delamination_onset(heuristic, mesh, MAT4, Zc=200.0,
                                        strength_degradation='empirical').index)
        np.testing.assert_array_equal(
            base.index, empirical.delamination_onset(
                mesh, MAT4, Zc=200.0, strength_degradation='stiffness').index)
        e = d.evaluated
        vp = d.Vp[e]
        np.testing.assert_allclose(d.Zt[e], MAT4.sigma_2t * np.exp(
            -ALPHA['interlaminar_tension'] * vp), rtol=1e-12)
        np.testing.assert_allclose(d.S13[e], MAT4.tau_ilss * np.exp(-ALPHA['ilss'] * vp),
                                   rtol=1e-12)
        np.testing.assert_allclose(d.S23[e], MAT4.tau_ilss * np.exp(-ALPHA['ilss'] * vp),
                                   rtol=1e-12)
        assert np.all(d.Zt[e] < base.Zt[e]) and np.all(d.S13[e] < base.S13[e])
        assert d.max_index > base.max_index
        assert d.onset_load_factor < base.onset_load_factor
        with pytest.raises(ValueError, match="Unknown strength_degradation"):
            delamination_onset(heuristic, mesh, MAT4, strength_degradation='x')  # type: ignore[arg-type]

    def test_refinement_study_records_it(self):
        from porosity_fe import refinement_study
        res = [(4, 2, 4), (6, 3, 4), (8, 4, 4)]
        kw = dict(resolutions=res, ply_angles=LAYUP,
                  porosity_config={'distribution': 'uniform'})
        base = refinement_study(MAT4, 0.03, 'compression', strength_degradation='stiffness',
                                **kw)
        d = refinement_study(MAT4, 0.03, 'compression', **kw)
        assert base.strength_degradation == 'stiffness'
        assert base.to_dict()['strength_degradation'] == 'stiffness'
        assert "strength_degradation='stiffness'" in base.summary()
        assert d.strength_degradation == 'empirical'
        assert d.to_dict()['strength_degradation'] == 'empirical'
        assert 'strength_degradation' not in d.summary()        # the default
        # The stiffness measure converges to the same value; the failure
        # index does not.
        assert d.levels[-1].knockdown == base.levels[-1].knockdown
        assert d.levels[-1].max_failure_index > base.levels[-1].max_failure_index
        with pytest.raises(ValueError, match="Unknown strength_degradation"):
            refinement_study(MAT4, 0.03, 'compression', strength_degradation='x', **kw)  # type: ignore[arg-type]

    def test_fe_uncertainty_passes_and_records_it(self):
        from porosity_fe import fe_porosity_uncertainty
        kw = dict(n_samples=3, seed=4, cov=0.3, correlation_length=10.0,
                  ply_angles=LAYUP, mesh_res=(6, 3, 4))
        base = fe_porosity_uncertainty(MAT4, 0.03, 'compression',
                                       strength_degradation='stiffness', **kw)
        d = fe_porosity_uncertainty(MAT4, 0.03, 'compression', **kw)
        assert base.strength_degradation == 'stiffness'
        assert base.summary()['strength_degradation'] == 'stiffness'
        assert d.strength_degradation == 'empirical'
        assert d.summary()['strength_degradation'] == 'empirical'
        np.testing.assert_array_equal(d.samples['knockdown'], base.samples['knockdown'])
        assert np.all(d.samples['first_ply_failure_load_factor']
                      < base.samples['first_ply_failure_load_factor'])
        assert d.nominal['max_failure_index'] > base.nominal['max_failure_index']


# ----------------------------------------------------------------------
# Recorded on the results and in the JSON export
# ----------------------------------------------------------------------

class TestRecorded:
    def test_field_summary_and_export(self, tmp_path):
        """The rule of the solve is on ``FieldResults``, in
        ``summary().details`` and in the JSON ``solver`` block, which the
        results schema accepts (and no other value); a ``FieldResults``
        built directly has the default, and a copy keeps it."""
        import jsonschema

        from porosity_fe import FieldResults, load_results_from_json
        schema = json.loads(_SCHEMA.read_text(encoding='utf-8'))
        pf, mesh = _coupon()
        for rule in STRENGTH_DEGRADATIONS:
            fe = FESolver(mesh, MAT4, pf, ply_angles=LAYUP, strength_degradation=rule)
            r = fe.solve('compression')
            assert r.strength_degradation == rule
            assert fe.solve('thermal', delta_T=-157.0).strength_degradation == rule
            assert r.summary().details['strength_degradation'] == rule
            path = tmp_path / f'{rule}.json'
            FESolver.export_results(r, path)
            doc = json.loads(path.read_text(encoding='utf-8'))
            assert doc['solver'] == {'formulation': 'hex8i',
                                     'porosity_degradation': 'long_voids',
                                     'strength_degradation': rule}
            jsonschema.validate(doc, schema)
            assert load_results_from_json(path) == doc
        assert r.strength_degradation == 'stiffness'               # not the default
        assert dataclasses.replace(r, knockdown=0.5).strength_degradation == 'stiffness'
        bare = FieldResults(r.displacement, r.stress_global, r.stress_local,
                            r.strain_global, r.strain_local, 1.0, 1.0)
        assert bare.strength_degradation == 'empirical'
        doc['solver']['strength_degradation'] = 'sqrt'
        with pytest.raises(jsonschema.ValidationError, match="'sqrt' is not one of"):
            jsonschema.validate(doc, schema)

    def test_a_file_without_the_key_loads_with_the_rule_it_used(self, tmp_path):
        """A fields file written before the option existed used the
        stiffness rule: the loader says so, not today's default, and keeps a
        recorded value. The onset check reads such results the same way."""
        from porosity_fe import load_results_from_json
        pf, mesh = _coupon()
        r = FESolver(mesh, MAT4, pf, ply_angles=LAYUP,
                     strength_degradation='empirical').solve('compression')
        path = tmp_path / 'fe.json'
        FESolver.export_results(r, path)
        doc = json.loads(path.read_text(encoding='utf-8'))
        assert load_results_from_json(path)['solver']['strength_degradation'] == 'empirical'
        del doc['solver']['strength_degradation']
        path.write_text(json.dumps(doc), encoding='utf-8')
        assert load_results_from_json(path)['solver']['strength_degradation'] == 'stiffness'

        from types import SimpleNamespace

        from porosity_fe import delamination_onset
        unrecorded = SimpleNamespace(**{
            f.name: getattr(r, f.name) for f in dataclasses.fields(r)
            if f.name != 'strength_degradation'})
        np.testing.assert_array_equal(
            delamination_onset(unrecorded, mesh, MAT4).index,  # type: ignore[arg-type]
            delamination_onset(r, mesh, MAT4, strength_degradation='stiffness').index)

    def test_fe_uncertainty_export(self, tmp_path):
        import jsonschema

        from porosity_fe import fe_porosity_uncertainty, save_fe_uncertainty_to_json
        schema = json.loads(_SCHEMA.read_text(encoding='utf-8'))
        study = fe_porosity_uncertainty(
            MAT4, 0.03, 'compression', n_samples=2, seed=1, cov=0.3,
            correlation_length=10.0, ply_angles=LAYUP, mesh_res=(6, 3, 4),
            strength_degradation='empirical')
        path = tmp_path / 'uq.json'
        save_fe_uncertainty_to_json(study, path)
        doc = json.loads(path.read_text(encoding='utf-8'))
        assert doc['fe_uq']['strength_degradation'] == 'empirical'
        jsonschema.validate(doc, schema)
        doc['fe_uq']['strength_degradation'] = 'sqrt'
        with pytest.raises(jsonschema.ValidationError, match="'sqrt' is not one of"):
            jsonschema.validate(doc, schema)


# ----------------------------------------------------------------------
# Material cards
# ----------------------------------------------------------------------

class TestMaterialCards:
    def test_degraded_ply(self):
        from porosity_fe.material_cards import degraded_ply
        mat = dataclasses.replace(T800, sigma_3t=50.0, tau_13=80.0)
        base = degraded_ply(mat, 0.04, strength_degradation='stiffness')
        ply = degraded_ply(mat, 0.04)
        assert (base.strength_degradation, ply.strength_degradation) == (
            'stiffness', 'empirical')
        assert ply.to_dict()['strength_degradation'] == 'empirical'
        for name in ('E11', 'E22', 'E33', 'G12', 'G13', 'G23', 'nu12', 'nu13', 'nu23'):
            assert getattr(ply, name) == getattr(base, name)
        np.testing.assert_array_equal(ply.stiffness, base.stiffness)
        assert (ply.Xt, ply.Xc, ply.Yt, ply.Yc, ply.S12, ply.S23) == \
            failure.degraded_strengths(mat, SPHERE, 0.04, strength_degradation='empirical')
        assert ply.Zt == pytest.approx(50.0 * math.exp(-10.0 * 0.04), rel=1e-14)
        assert ply.S13 == pytest.approx(80.0 * math.exp(-10.0 * 0.04), rel=1e-14)
        pristine = degraded_ply(mat, 0.04, strengths='pristine',
                                strength_degradation='empirical')
        assert pristine.Xc == mat.sigma_1c
        with pytest.raises(ValueError, match="Unknown strength_degradation 'x'"):
            degraded_ply(mat, 0.04, strength_degradation='x')  # type: ignore[arg-type]

    @pytest.mark.parametrize('fmt, comment', [('abaqus', '**'), ('nastran', '$')])
    def test_the_cards_carry_the_rule(self, fmt, comment):
        from porosity_fe.material_cards import material_cards
        base = material_cards(T800, 0.04, fmt, strength_degradation='stiffness')
        cards = material_cards(T800, 0.04, fmt)
        assert cards == material_cards(T800, 0.04, fmt, strength_degradation='empirical')
        header = ' '.join(line[len(comment):].strip() for line in cards.splitlines()
                          if line.startswith(comment))
        assert "calibrated Judd-Wright law" in header and "no allowables" in header
        assert 'not calibrated' not in header
        assert cards != base
        # Only the lines of the strength limits move (in Nastran the
        # dimensional F12 follows them); the elastic data do not.
        changed = [(a, b) for a, b in zip(
            [ln for ln in base.splitlines() if not ln.startswith(comment)],
            [ln for ln in cards.splitlines() if not ln.startswith(comment)],
            strict=True) if a != b]
        assert len(changed) == (1 if fmt == 'abaqus' else 3)
        elastic = material_cards(T800, 0.04, fmt, strengths='none')
        assert elastic == material_cards(T800, 0.04, fmt, strengths='none',
                                         strength_degradation='empirical')
        pristine = material_cards(T800, 0.04, fmt, strengths='pristine',
                                  strength_degradation='empirical')
        assert pristine == material_cards(T800, 0.04, fmt, strengths='pristine')
        with pytest.raises(ValueError, match="strength_degradation must be one of"):
            material_cards(T800, 0.04, fmt, strength_degradation='x')  # type: ignore[arg-type]
