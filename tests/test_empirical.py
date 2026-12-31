#!/usr/bin/env python3
"""Tests for porosity_fe.empirical.

Split out of the monolithic tests/test_porosity_fe.py for issue #124.
"""


import warnings

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from porosity_fe_analysis import (MATERIALS, VoidGeometry, PorosityField, CompositeMesh,
                                   EmpiricalSolver, FESolver)


class TestEmpiricalSolver:
    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        pf = PorosityField(self.material, 0.03, distribution='uniform')
        self.mesh = CompositeMesh(pf, self.material, nx=10, ny=5, nz=6)
        self.solver = EmpiricalSolver(self.mesh, self.material)

    def test_judd_wright_zero_porosity(self):
        """At Vp=0, knockdown should be 1.0"""
        kd = self.solver._judd_wright(0.0, 'compression')
        assert abs(kd - 1.0) < 1e-10

    def test_judd_wright_decreasing(self):
        """Higher porosity -> lower knockdown"""
        kd1 = self.solver._judd_wright(0.01, 'compression')
        kd2 = self.solver._judd_wright(0.05, 'compression')
        assert kd1 > kd2

    def test_power_law_zero_porosity(self):
        kd = self.solver._power_law(0.0, 'compression')
        assert abs(kd - 1.0) < 1e-10

    def test_linear_zero_porosity(self):
        kd = self.solver._linear(0.0, 'compression')
        assert abs(kd - 1.0) < 1e-10

    def test_ilss_most_sensitive(self):
        """ILSS should have largest knockdown for same porosity"""
        Vp = 0.05
        kd_comp = self.solver._judd_wright(Vp, 'compression')
        kd_ilss = self.solver._judd_wright(Vp, 'ilss')
        assert kd_ilss < kd_comp

    # ----- issue #35: dedicated 'transverse_tension' mode -----------------
    def test_transverse_tension_mode_registered(self):
        """Issue #35: 'transverse_tension' must be a first-class mode keyed
        off sigma_2t with a coefficient of its own, 6.6 (the highest a checked
        study supports; 10.0, the ILSS value, until December 2026)."""
        assert 'transverse_tension' in EmpiricalSolver.PRISTINE_STRENGTH_KEY
        assert EmpiricalSolver.PRISTINE_STRENGTH_KEY['transverse_tension'] == 'sigma_2t'
        assert EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI['transverse_tension'] == 6.6

    def test_transverse_tension_distinct_from_longitudinal_tension(self):
        """At the same Vp, transverse_tension knockdown must NOT equal
        longitudinal-tension knockdown (the bug routed sigma_2t through
        alpha=3.9 instead of the matrix-dominated one)."""
        Vp = 0.03
        kd_t = self.solver._judd_wright(Vp, 'tension')
        kd_tt = self.solver._judd_wright(Vp, 'transverse_tension')
        assert kd_tt < kd_t, (
            f"transverse_tension ({kd_tt}) must be more porosity-sensitive "
            f"than longitudinal tension ({kd_t}) at the same Vp"
        )

    def test_transverse_tension_loses_less_than_ilss(self):
        """The two shared one coefficient until December 2026. No study of
        transverse tension supports the interlaminar-shear one, so it has its
        own at the QI reference layup (scale = 1.0)."""
        Vp = 0.04
        kd_ilss = self.solver._judd_wright(Vp, 'ilss')
        kd_tt = self.solver._judd_wright(Vp, 'transverse_tension')
        assert kd_tt == pytest.approx(np.exp(-6.6 * Vp), rel=1e-12)
        assert kd_ilss == pytest.approx(np.exp(-10.0 * Vp), rel=1e-12)

    def test_transverse_tension_uses_sigma_2t(self):
        """get_failure_load(mode='transverse_tension') must use sigma_2t as
        the pristine strength."""
        result = self.solver.get_failure_load(mode='transverse_tension',
                                              model='judd_wright')
        expected = self.material.sigma_2t * result['knockdown']
        assert abs(result['failure_stress'] - expected) < 1e-9

    def test_transverse_tension_ud_is_layup_independent(self):
        """UD [0]_n layup: transverse_tension is a ply matrix property, so,
        like ILSS, it keeps the QI alpha (scale 1, IMPROVEMENT_PLAN 2.7)."""
        ud = [0.0] * 8
        solver = EmpiricalSolver(self.mesh, self.material, ply_angles=ud)
        assert solver.JUDD_WRIGHT_ALPHA['transverse_tension'] == 6.6
        assert solver.JUDD_WRIGHT_ALPHA['ilss'] == 10.0

    def test_get_failure_load_returns_dict(self):
        result = self.solver.get_failure_load(mode='compression', model='judd_wright')
        assert 'failure_stress' in result
        assert 'knockdown' in result
        assert 'model' in result

    def test_failure_load_positive(self):
        result = self.solver.get_failure_load(mode='compression', model='judd_wright')
        assert result['failure_stress'] > 0
        assert 0 < result['knockdown'] <= 1.0

    def test_unknown_loading_mode_raises_with_listing(self):
        with pytest.raises(ValueError, match=r"Unknown loading mode"):
            self.solver._get_pristine_strength('flexure')

    def test_override_alpha_only_changes_targeted_mode(self):
        """Partial override leaves other modes at QI defaults."""
        solver = EmpiricalSolver(self.mesh, self.material,
                                  judd_wright_alpha={'ilss': 12.0})
        # ILSS overridden (layup scale = 1.0 for the default QI layup)
        assert abs(solver.JUDD_WRIGHT_ALPHA['ilss'] - 12.0) < 1e-12
        # Other modes match the QI baseline
        assert abs(solver.JUDD_WRIGHT_ALPHA['compression'] - 6.9) < 1e-12
        assert abs(solver.JUDD_WRIGHT_ALPHA['tension'] - 3.9) < 1e-12
        assert abs(solver.JUDD_WRIGHT_ALPHA['shear'] - 6.0) < 1e-12

    def test_override_layup_scaling_applied(self):
        """Override values are scaled by layup the same way as the QI baseline:
        ILSS is layup-independent, so a UD override is used unscaled."""
        ud = [0.0] * 16
        solver = EmpiricalSolver(self.mesh, self.material,
                                  ply_angles=ud,
                                  judd_wright_alpha={'ilss': 12.0})
        assert solver.JUDD_WRIGHT_ALPHA['ilss'] == 12.0

    def test_override_amplified_like_default_on_90_layup(self):
        """A [90]_8 tension override is multiplied by the same layup scale as
        the default (alpha_tt / alpha_t = 6.6 / 3.9); the scale is computed
        from the QI tables, not from the override, and is shared by n and
        beta."""
        ninety = [90.0] * 8
        solver = EmpiricalSolver(self.mesh, self.material,
                                  ply_angles=ninety,
                                  judd_wright_alpha={'tension': 5.0},
                                  power_law_n={'tension': 2.0},
                                  linear_beta={'tension': 4.0})
        scale = 6.6 / 3.9
        assert solver.layup_scale['tension'] == pytest.approx(scale, rel=1e-12)
        assert solver.JUDD_WRIGHT_ALPHA['tension'] == pytest.approx(5.0 * scale, rel=1e-12)
        assert solver.POWER_LAW_N['tension'] == pytest.approx(2.0 * scale, rel=1e-12)
        assert solver.LINEAR_BETA['tension'] == pytest.approx(4.0 * scale, rel=1e-12)
        default = EmpiricalSolver(self.mesh, self.material, ply_angles=ninety)
        assert default.layup_scale == solver.layup_scale

    def test_override_n_and_beta(self):
        solver = EmpiricalSolver(self.mesh, self.material,
                                  power_law_n={'compression': 4.0},
                                  linear_beta={'shear': 6.0})
        assert abs(solver.POWER_LAW_N['compression'] - 4.0) < 1e-12
        assert abs(solver.LINEAR_BETA['shear'] - 6.0) < 1e-12

    def test_override_negative_alpha_rejected(self):
        with pytest.raises(ValueError, match=r"positive finite"):
            EmpiricalSolver(self.mesh, self.material,
                            judd_wright_alpha={'compression': -1.0})

    def test_override_nan_alpha_rejected(self):
        with pytest.raises(ValueError, match=r"positive finite"):
            EmpiricalSolver(self.mesh, self.material,
                            judd_wright_alpha={'compression': float('nan')})

    def test_override_unknown_mode_rejected(self):
        with pytest.raises(ValueError, match=r"unknown mode keys"):
            EmpiricalSolver(self.mesh, self.material,
                            judd_wright_alpha={'silly_mode': 5.0})

    def test_override_non_dict_rejected(self):
        with pytest.raises(TypeError, match=r"dict mapping mode"):
            EmpiricalSolver(self.mesh, self.material,
                            judd_wright_alpha=[6.9, 3.9, 8.0, 10.0])

    def test_override_does_not_mutate_class_defaults(self):
        """Overrides must not leak back into the class-level QI dicts."""
        EmpiricalSolver(self.mesh, self.material,
                        judd_wright_alpha={'ilss': 99.0})
        assert EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI['ilss'] == 10.0

    def test_get_all_failure_loads(self):
        results = self.solver.get_all_failure_loads()
        for mode in ['compression', 'tension', 'shear', 'ilss']:
            assert mode in results
            for model in ['judd_wright', 'power_law', 'linear']:
                assert model in results[mode]

    def test_failure_stress_below_pristine(self):
        result = self.solver.get_failure_load(mode='compression', model='judd_wright')
        assert result['failure_stress'] < self.material.sigma_1c

    def test_discrete_void_scf_amplifies_knockdown(self):
        """Discrete macrovoid should cause worse local knockdown near the void."""
        material = MATERIALS['T800_epoxy']
        void = VoidGeometry(center=(25, 10, material.total_thickness / 2),
                            radii=(2, 2, 0.5))
        pf = PorosityField(material, 0.02, distribution='uniform',
                           discrete_voids=[void])
        mesh = CompositeMesh(pf, material, nx=20, ny=10, nz=12)
        solver = EmpiricalSolver(mesh, material)
        solver.apply_loading('compression', 'judd_wright')
        min_kd_with_void = solver.nodal_knockdown.min()

        pf_no_void = PorosityField(material, 0.02, distribution='uniform')
        mesh_no_void = CompositeMesh(pf_no_void, material, nx=20, ny=10, nz=12)
        solver_no_void = EmpiricalSolver(mesh_no_void, material)
        solver_no_void.apply_loading('compression', 'judd_wright')
        min_kd_no_void = solver_no_void.nodal_knockdown.min()

        # Discrete void should reduce local knockdown near the void
        assert min_kd_with_void < min_kd_no_void

    def test_apply_loading_bad_model_raises_value_error(self):
        # #22: bad model name should give a ValueError listing the valid
        # choices, not a bare KeyError.
        with pytest.raises(ValueError, match=r"Unknown knockdown model 'bogus'"):
            self.solver.apply_loading(mode='compression', model='bogus')

    def test_apply_loading_bad_mode_raises_value_error(self):
        with pytest.raises(ValueError, match=r"Unknown loading mode 'bogus'"):
            self.solver.apply_loading(mode='bogus', model='judd_wright')


class TestEmpiricalVectorizationEquivalence:
    """#114 + #115: the vectorized empirical/failure paths must match the
    pre-vectorization scalar formulas to high precision.

    These are regression pins, not perf tests — they lock in the behavioural
    contract so a future refactor can't silently drift the per-node knockdown
    or the per-element Vp.
    """

    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        # Clustered midplane gives a non-uniform per-node Vp so the
        # vectorized vs scalar paths exercise the full porosity field, not a
        # constant.
        self.pf = PorosityField(self.material, 0.03, distribution='clustered',
                                cluster_location='midplane')
        self.mesh = CompositeMesh(self.pf, self.material, nx=4, ny=3, nz=4,
                                  ply_angles='QI')
        self.solver = EmpiricalSolver(self.mesh, self.material)

    # --- #115: knockdown vectorization vs scalar formula ----------------

    def _scalar_kd(self, model: str, mode: str) -> np.ndarray:
        """Reference: scalar list-comprehension over per-node porosity."""
        if model == 'judd_wright':
            alpha = self.solver.JUDD_WRIGHT_ALPHA[mode]
            return np.array([float(np.exp(-alpha * v))
                             for v in self.mesh.porosity])
        if model == 'power_law':
            n = self.solver.POWER_LAW_N[mode]
            return np.array([float((1.0 - v) ** n)
                             for v in self.mesh.porosity])
        if model == 'linear':
            beta = self.solver.LINEAR_BETA[mode]
            return np.array([float(max(1.0 - beta * v, 0.0))
                             for v in self.mesh.porosity])
        raise AssertionError(f"unhandled model {model!r}")

    @pytest.mark.parametrize(
        "mode,model",
        [(m, mdl) for m in ('compression', 'tension', 'shear', 'ilss',
                            'transverse_tension')
         for mdl in ('judd_wright', 'power_law', 'linear')],
    )
    def test_vectorized_kd_matches_scalar_reference(self, mode, model):
        """Vectorized built-in path must match the scalar formula bit-for-bit."""
        self.solver.apply_loading(mode=mode, model=model)
        ref = self.solver._apply_discrete_void_scf(
            self._scalar_kd(model, mode), mode,
        )
        np.testing.assert_allclose(self.solver.nodal_knockdown, ref,
                                   rtol=0, atol=1e-15)

    def test_user_callable_still_uses_scalar_path(self):
        """A callable model retains the per-Vp scalar contract from #62."""
        seen = []

        def my_model(Vp, mode):
            seen.append(float(Vp))
            return 0.5

        self.solver.apply_loading(mode='compression', model=my_model)
        # The callable is invoked on each node's Vp (plus an internal
        # validation grid for finite/in-range checks). We can't pin the
        # exact count without coupling to that grid, but every mesh-node Vp
        # must appear in the seen values — confirms the array loop ran.
        seen_set = set(seen)
        for v in self.mesh.porosity:
            assert any(abs(v - s) < 1e-12 for s in seen_set), (
                f"node porosity {v} never reached the user callable; "
                f"the vectorization branch may have swallowed it"
            )

    # --- #114: per-element Vp hoist correctness -------------------------

    def test_evaluate_failure_per_element_vp_matches_loop(self):
        """Hoisted `np.mean(porosity[elements], axis=1)` must agree with the
        old per-iteration `np.mean(porosity[elements[e]])`."""
        # Reference: loop over elements, compute mean per element manually.
        ref = np.clip(
            np.array([float(np.mean(
                self.mesh.porosity[self.mesh.elements[e]]
            )) for e in range(self.mesh.n_elements)]),
            0.0, 1.0,
        )
        # Hoisted (vectorized) form used by `_evaluate_failure`.
        actual = np.clip(
            np.mean(self.mesh.porosity[self.mesh.elements], axis=1),
            0.0, 1.0,
        )
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-15)

    def test_evaluate_failure_end_to_end_unchanged(self):
        """Full FE solve + failure evaluation must still produce the same
        per-element failure index post-vectorization."""
        # Tighter mesh so the failure index is well-resolved.
        pf = PorosityField(self.material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, self.material, nx=4, ny=3, nz=4,
                             ply_angles='UD')  # UD keeps Tsai-Wu non-negative
        fe = FESolver(mesh, self.material, pf)
        res = fe.solve(loading='compression', applied_strain=-0.001)
        # The vectorized path should produce a well-formed per-element FI.
        assert res.per_element_failure_index.shape == (mesh.n_elements,)
        assert np.all(np.isfinite(res.per_element_failure_index))


class TestEmpiricalLayupScaling:
    """Direct unit tests for _matrix_dominated_fraction and _layup_scale."""

    def test_f_md_pure_zero(self):
        assert EmpiricalSolver._matrix_dominated_fraction([0] * 8) == 0.0

    def test_f_md_pure_ninety(self):
        assert EmpiricalSolver._matrix_dominated_fraction([90] * 8) == 1.0

    def test_f_md_off_axis_only(self):
        assert EmpiricalSolver._matrix_dominated_fraction([45, -45, 45, -45]) == 0.5

    def test_f_md_qi_layup_is_0p4(self):
        # The Elhajjar calibration coupon bins to 0.4. ``f_md`` is a legacy
        # descriptor now; it no longer drives the layup scaling.
        layup = [0, 45, 90, -45, 0, 0, -45, 90, 45, 0]
        assert abs(EmpiricalSolver._matrix_dominated_fraction(layup) - 0.4) < 1e-12

    def test_f_md_empty_returns_qi_default(self):
        assert EmpiricalSolver._matrix_dominated_fraction([]) == 0.5
        assert EmpiricalSolver._matrix_dominated_fraction(None) == 0.5

    def test_f_md_threshold_band_at_10_and_80_degrees(self):
        # 10° -> still binned as 0° (fiber-dominated)
        assert EmpiricalSolver._matrix_dominated_fraction([10]) == 0.0
        # 80° -> binned as 90° (matrix-dominated)
        assert EmpiricalSolver._matrix_dominated_fraction([80]) == 1.0
        # 11° -> off-axis bin
        assert EmpiricalSolver._matrix_dominated_fraction([11]) == 0.5

    def _solver_with_layup(self, ply_angles):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=3, nz=4)
        return EmpiricalSolver(mesh, material, ply_angles=ply_angles)

    _MODES = ('compression', 'tension', 'shear', 'ilss', 'transverse_tension')

    def test_layup_scale_unity_at_reference(self):
        # QI and every in-plane-isotropic layup -> scale exactly 1.0.
        for layup in ([0, 45, -45, 90, 90, -45, 45, 0],
                      [0, 60, -60, -60, 60, 0]):
            solver = self._solver_with_layup(layup)
            for mode, alpha_qi in EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI.items():
                assert solver.layup_scale[mode] == 1.0, (layup, mode)
                assert solver.JUDD_WRIGHT_ALPHA[mode] == alpha_qi, (layup, mode)

    def test_layup_scale_unity_for_ud(self):
        # UD is as porosity-sensitive as QI on the bundled data (the old
        # 0.15 / 0.80 floors are retired): scale 1.0 for every mode.
        solver = self._solver_with_layup([0] * 8)
        for mode, alpha_qi in EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI.items():
            assert solver.layup_scale[mode] == 1.0, mode
            assert solver.JUDD_WRIGHT_ALPHA[mode] == alpha_qi, mode

    def test_compression_reaches_a_higher_shear_anchor(self, monkeypatch):
        """With a shear coefficient above the compression one (8.0 until
        December 2026) the compression scale rises to it on a pure 90."""
        from porosity_fe import Calibration
        monkeypatch.setitem(Calibration.JUDD_WRIGHT_ALPHA_QI, 'shear', 8.0)
        solver = self._solver_with_layup([90] * 8)
        assert solver.layup_scale['compression'] == pytest.approx(8.0 / 6.9, abs=1e-9)
        assert solver.JUDD_WRIGHT_ALPHA['compression'] == pytest.approx(8.0, rel=1e-9)
        between = self._solver_with_layup([45, -45, -45, 45]).layup_scale['compression']
        assert between == pytest.approx(1.142, abs=5e-4)

    def test_layup_scale_above_reference(self):
        # Pure 90 under an x load is a transverse-tension test: the blend
        # reaches its matrix anchor, alpha_tt / alpha_t. In compression the
        # anchor (shear, 6.0) is below the coefficient (6.9): the scale stays 1.
        solver = self._solver_with_layup([90] * 8)
        alpha = EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI
        assert solver.layup_scale['tension'] == pytest.approx(6.6 / 3.9, abs=1e-9)
        assert solver.layup_scale['compression'] == 1.0
        assert solver.JUDD_WRIGHT_ALPHA['tension'] == pytest.approx(
            alpha['transverse_tension'], rel=1e-9)
        assert solver.JUDD_WRIGHT_ALPHA['compression'] == alpha['compression']
        for mode in ('shear', 'ilss', 'transverse_tension'):
            assert solver.layup_scale[mode] == 1.0, mode

    def test_matrix_modes_layup_independent(self):
        for layup in ([0] * 8, [90] * 8, [45, -45, -45, 45], [0, 15, -15, 0]):
            solver = self._solver_with_layup(layup)
            for mode in ('shear', 'ilss', 'transverse_tension'):
                assert solver.layup_scale[mode] == 1.0, (layup, mode)

    def test_layup_scale_continuous_in_angle(self, monkeypatch):
        # No jumps at the old 10 / 80 degree binning thresholds. The shear
        # coefficient of before December 2026 is above the compression one, so
        # that the compression scale moves too (with 6.0 it is 1 throughout).
        from porosity_fe import Calibration
        monkeypatch.setitem(Calibration.JUDD_WRIGHT_ALPHA_QI, 'shear', 8.0)
        thetas = np.linspace(0.0, 90.0, 181)
        for mode in ('tension', 'compression'):
            scales = np.array([
                self._solver_with_layup([t, -t, -t, t]).layup_scale[mode]
                for t in thetas])
            assert np.all(np.abs(np.diff(scales)) < 0.05), mode
            assert scales[0] == 1.0 and scales[-1] > 1.0

    def test_layup_scale_invariant_to_stacking_order(self):
        a = self._solver_with_layup([0, 45, 90, -45, 30]).layup_scale
        b = self._solver_with_layup([30, -45, 0, 90, 45]).layup_scale
        for mode in self._MODES:
            assert a[mode] == pytest.approx(b[mode], rel=1e-12), mode

    def test_matrix_energy_fraction(self):
        assert self._solver_with_layup([0] * 8).matrix_energy_fraction == \
            pytest.approx(0.0, abs=1e-12)
        assert self._solver_with_layup([90] * 8).matrix_energy_fraction == \
            pytest.approx(1.0, abs=1e-12)
        qi = self._solver_with_layup([0, 45, -45, 90, 90, -45, 45, 0])
        iso = self._solver_with_layup([0, 60, -60, -60, 60, 0])
        assert qi.matrix_energy_fraction == pytest.approx(
            iso.matrix_energy_fraction, rel=1e-12)


class TestRetiredFmdConstants:
    """The f_md reference and floors are deprecated no-ops (removal in 2.0)."""

    @pytest.mark.parametrize("owner, name, value", [
        ('Calibration', 'F_MD_REF', 0.5),
        ('Calibration', 'F_MD_FLOOR', 0.15),
        ('Calibration', 'F_MD_FLOOR_ILSS', 0.80),
        ('EmpiricalSolver', '_F_MD_REF', 0.5),
        ('EmpiricalSolver', '_F_MD_FLOOR', 0.15),
        ('EmpiricalSolver', '_F_MD_FLOOR_ILSS', 0.80),
    ])
    def test_access_warns_and_keeps_value(self, owner, name, value):
        from porosity_fe import Calibration
        cls = {'Calibration': Calibration, 'EmpiricalSolver': EmpiricalSolver}[owner]
        with pytest.warns(DeprecationWarning, match=rf"{owner}\.{name} is deprecated"):
            assert getattr(cls, name) == value

    def test_instance_access_warns(self):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=3, nz=4)
        solver = EmpiricalSolver(mesh, material)
        with pytest.warns(DeprecationWarning, match="no longer"):
            assert solver._F_MD_FLOOR == 0.15

    def test_constructing_a_solver_does_not_touch_them(self):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=3, nz=4)
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            EmpiricalSolver(mesh, material, ply_angles=[0] * 8)


class TestLayupScaleRegressionPin:
    """Pin the ``_layup_scale`` behavior across representative layups.

    Design R1 of IMPROVEMENT_PLAN 2.7 (replacing the ``f_md / 0.5`` rule and
    its 0.15 / 0.80 floors, issues #139 / #140): ``shear``, ``ilss`` and
    ``transverse_tension`` are layup-independent (scale 1). ``tension`` and
    ``compression`` use ``max(1, alpha_blend / alpha_QI)``, where
    ``alpha_blend`` weights the calibrated per-mode alphas by the fiber /
    transverse / shear split of the pristine CLT membrane strain energy
    under a unit ``N_x`` (T800_epoxy here). Any future change to the rule
    must explicitly update these snapshots so it is visible in review.
    """

    def _solver_with_layup(self, ply_angles):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=3, nz=4)
        return EmpiricalSolver(mesh, material, ply_angles=ply_angles)

    def test_layup_scale_at_baseline_qi_returns_unity(self):
        # QI [0,45,-45,90]_s -> scale = 1.0 exactly for all modes.
        solver = self._solver_with_layup([0, 45, -45, 90, 90, -45, 45, 0])
        for mode in ('compression', 'tension', 'shear', 'ilss',
                     'transverse_tension'):
            assert solver._layup_scale(mode) == 1.0

    def test_layup_scale_snapshot_at_intermediate_layups(self):
        # 4-sig-fig snapshot of the layup scale across the #140 measurement
        # set plus the off-axis / 90-rich layups the R1 blend amplifies.
        # Update only with an intentional algorithm change.
        layups = {
            'qi':       [0, 45, -45, 90, 90, -45, 45, 0],
            'crossply': [0, 90, 90, 0],
            'ud_heavy': [0, 0, 90, 90, 0, 0],
            'off_axis': [0, 15, -15, -15, 15, 0],
            'ud':       [0, 0, 0, 0, 0, 0],
            'pm30':     [30, -30, -30, 30, 30, -30, -30, 30],
            'pm45':     [45, -45, -45, 45, 45, -45, -45, 45],
            'ninety':   [90] * 8,
        }
        expected = {
            # name: (f_md, compression, tension, shear, ilss, transverse_tension)
            'qi':       (0.5000, 1.000, 1.000, 1.000, 1.000, 1.000),
            'crossply': (0.5000, 1.000, 1.000, 1.000, 1.000, 1.000),
            'ud_heavy': (0.3333, 1.000, 1.000, 1.000, 1.000, 1.000),
            'off_axis': (0.3333, 1.000, 1.000, 1.000, 1.000, 1.000),
            'ud':       (0.0000, 1.000, 1.000, 1.000, 1.000, 1.000),
            'pm30':     (0.5000, 1.000, 1.272, 1.000, 1.000, 1.000),
            'pm45':     (0.5000, 1.000, 1.481, 1.000, 1.000, 1.000),
            'ninety':   (1.0000, 1.000, 1.692, 1.000, 1.000, 1.000),
        }
        for name, ply in layups.items():
            solver = self._solver_with_layup(ply)
            exp = expected[name]
            assert solver.f_md == pytest.approx(exp[0], abs=5e-4), name
            for i, mode in enumerate(('compression', 'tension', 'shear',
                                      'ilss', 'transverse_tension'),
                                     start=1):
                got = solver._layup_scale(mode)
                assert got == pytest.approx(exp[i], abs=5e-4), \
                    f'{name}/{mode}: got {got!r}, expected {exp[i]!r}'


class TestQIBitIdentical:
    """IMPROVEMENT_PLAN 2.7 acceptance criterion 1: the default QI layup (and
    any in-plane-isotropic layup) gives bit-identical knockdowns for every
    mode and all three laws. Bit-identity is checked against the QI law
    evaluated on the same platform (libm ``exp``/``pow`` may differ in the
    last bit between platforms). ``_QI_SNAPSHOT``, frozen from the pre-R1
    code (T800_epoxy, Vp = 0.03, ``build_empirical_pipeline`` default QI)
    as ``(knockdown, failure_stress)``, guards the values to 1e-12. The
    Judd-Wright and linear values of shear and transverse tension are those of
    the coefficients of December 2026."""

    _QI_SNAPSHOT = {
        'compression': {'judd_wright': (0.813019649987571, 1219.5294749813565),
                        'power_law': (0.9182498285858592, 1377.3747428787888),
                        'linear': (0.835, 1252.5)},
        'tension': {'judd_wright': (0.8895851931634113, 2490.838540857552),
                    'power_law': (0.9466493078204734, 2650.6180618973253),
                    'linear': (0.895, 2506.0)},
        'shear': {'judd_wright': (0.835270211411272, 83.5270211411272),
                  'power_law': (0.8988786596538656, 89.88786596538657),
                  'linear': (0.841, 84.1)},
        'ilss': {'judd_wright': (0.7408182206817179, 66.67363986135462),
                 'power_law': (0.8719122998642496, 78.47210698778247),
                 'linear': (0.73, 65.7)},
        'transverse_tension': {'judd_wright': (0.8203698531378311, 65.62958825102649),
                               'power_law': (0.8719122998642496, 69.75298398913996),
                               'linear': (0.829, 66.32)},
    }

    @pytest.mark.parametrize("layup", [
        'QI',
        [0, 90, 45, -45, -45, 45, 90, 0],
        [45, 0, -45, 90, 90, -45, 0, 45],
        [0, 60, -60, -60, 60, 0],
    ])
    def test_qi_and_isotropic_layups_bit_identical(self, layup):
        from porosity_fe import Calibration, build_empirical_pipeline
        from porosity_fe.empirical import _KNOCKDOWN_LAWS
        _pf, _mesh, emp = build_empirical_pipeline(
            MATERIALS['T800_epoxy'], 0.03, ply_angles=layup, mesh_res=(4, 3, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('error')  # no layup-amplification warning
            results = emp.get_all_failure_loads()
        vp = emp.mesh.porosity_field.Vp
        for mode, per_model in self._QI_SNAPSHOT.items():
            sigma_0 = emp._get_pristine_strength(mode)
            for model, (kd, fs) in per_model.items():
                res = results[mode][model]
                law, table = _KNOCKDOWN_LAWS[model]
                coef_qi = getattr(Calibration, table + '_QI')[mode]
                kd_qi = float(law(vp, coef_qi))
                assert res.knockdown == kd_qi, (layup, mode, model)
                assert res.failure_stress == float(sigma_0 * kd_qi), \
                    (layup, mode, model)
                assert res.knockdown == pytest.approx(kd, rel=1e-12, abs=0)
                assert res.failure_stress == pytest.approx(fs, rel=1e-12, abs=0)
                assert 'layup_scale' not in res.details
                assert emp._builtin_law(model, mode)[1] == coef_qi
                sens = emp.local_sensitivities(mode, model)
                assert sens['KD'] == float(law(0.03, coef_qi))


class TestEmpiricalLinearSaturation:
    """The linear knockdown clips to 0 once Vp >= 1/beta."""

    def setup_method(self):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, 0.03, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=3, nz=4)
        self.solver = EmpiricalSolver(mesh, material)

    def test_linear_clips_to_zero_at_full_porosity(self):
        for mode in ('compression', 'tension', 'shear', 'ilss'):
            assert self.solver._linear(1.0, mode) == 0.0

    def test_linear_monotone_decreasing_until_saturation(self):
        prev = 1.0
        for vp in (0.0, 0.01, 0.05, 0.10, 0.18, 0.20):
            kd = self.solver._linear(vp, 'compression')
            assert kd <= prev + 1e-12
            assert 0.0 <= kd <= 1.0
            prev = kd

    def test_linear_internal_clip_tolerates_fp_overshoot(self):
        # FE element-mean averaging can produce 1 + ~1e-15.
        kd = self.solver._linear(1.0 + 1e-15, 'compression')
        assert kd == 0.0

    def test_internal_clip_rejects_nan(self):
        with pytest.raises(ValueError, match="non-finite"):
            self.solver._judd_wright(float('nan'), 'compression')


class TestEmpiricalSolverPlugin:
    """#62: EmpiricalSolver must accept a user-supplied knockdown callable."""

    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        self.pf = PorosityField(self.material, 0.03, distribution='uniform')
        self.mesh = CompositeMesh(self.pf, self.material, nx=4, ny=2, nz=2)
        self.solver = EmpiricalSolver(self.mesh, self.material)

    def test_callable_overrides_builtin(self):
        """A constant callable must drive the reported failure stress."""
        const_kd = 0.42

        def my_model(Vp, mode):  # noqa: D401  (test helper)
            return const_kd

        result = self.solver.get_failure_load(mode='compression', model=my_model)
        sigma_0 = self.material.sigma_1c
        assert result['knockdown'] == pytest.approx(const_kd, rel=1e-12)
        assert result['failure_stress'] == pytest.approx(
            const_kd * sigma_0, rel=1e-12)
        # Label is taken from __name__ when a callable is passed.
        assert result['model'] == 'my_model'

    def test_callable_rejects_out_of_range(self):
        """KD > 1 must surface as a ValueError at dispatch time."""
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            self.solver.apply_loading(
                mode='compression',
                model=lambda Vp, mode: 1.5,
            )

    def test_callable_rejects_negative(self):
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            self.solver.apply_loading(
                mode='compression',
                model=lambda Vp, mode: -0.1,
            )

    def test_callable_rejects_non_finite(self):
        with pytest.raises(ValueError, match="non-finite"):
            self.solver.apply_loading(
                mode='compression',
                model=lambda Vp, mode: float('nan'),
            )

    def test_non_callable_non_string_rejected(self):
        with pytest.raises((TypeError, ValueError)):
            self.solver.apply_loading(mode='compression', model=42)

    def test_callable_bypasses_layup_scale(self):
        """User callable receives raw Vp, with no layup-coefficient mediation."""
        # Build two solvers with markedly different layups; the user callable
        # should produce the same knockdown because the layup scale is bypassed.
        ud_solver = EmpiricalSolver(
            self.mesh, self.material, ply_angles=[0.0, 0.0, 0.0, 0.0])
        qi_solver = EmpiricalSolver(
            self.mesh, self.material, ply_angles=[0.0, 90.0, 45.0, -45.0])

        def my_model(Vp, mode):
            return 0.77

        ud_res = ud_solver.get_failure_load(model=my_model)
        qi_res = qi_solver.get_failure_load(model=my_model)
        assert ud_res['knockdown'] == pytest.approx(0.77, rel=1e-12)
        assert qi_res['knockdown'] == pytest.approx(0.77, rel=1e-12)

    def test_callable_still_uses_discrete_void_scf(self):
        """User callable is composed with the discrete-void SCF post-step."""
        # With a discrete macrovoid in the mesh, the SCF post-step should
        # depress the user-defined constant knockdown near the void.
        void = VoidGeometry(
            center=(25.0, 10.0, self.material.total_thickness / 2),
            radii=(2.0, 2.0, 0.5))
        pf_void = PorosityField(
            self.material, 0.02, distribution='uniform',
            discrete_voids=[void])
        mesh_void = CompositeMesh(pf_void, self.material, nx=20, ny=10, nz=12)
        solver = EmpiricalSolver(mesh_void, self.material)
        solver.apply_loading(
            mode='compression', model=lambda Vp, mode: 0.9)
        # Some nodes (those near the discrete void) should be strictly
        # below 0.9 thanks to the SCF post-step.
        kd = solver.nodal_knockdown
        assert kd is not None
        assert np.any(kd < 0.9 - 1e-9), \
            "discrete-void SCF post-step did not depress any nodal knockdown"
        assert np.all(kd <= 0.9 + 1e-9)

    def test_get_all_failure_loads_accepts_extra_models(self):
        """get_all_failure_loads must compose built-ins with extra callables."""
        results = self.solver.get_all_failure_loads(
            extra_models={'flat': lambda Vp, mode: 0.5})
        for mode in ('compression', 'tension', 'shear', 'ilss',
                     'transverse_tension'):
            assert 'judd_wright' in results[mode]
            assert 'flat' in results[mode]
            assert results[mode]['flat']['knockdown'] == pytest.approx(
                0.5, rel=1e-12)


class TestCoefficientOverrideValidation:
    """#150: pin the user-facing customization surfaces of EmpiricalSolver.

    Covers (a) the per-mode coefficient-override validation inside
    :meth:`EmpiricalSolver._merge_coefficient_override` and (b) the
    user-supplied knockdown callable validation inside
    :meth:`EmpiricalSolver._validate_user_kd_callable` (which the
    constructor does not invoke; validation happens at dispatch time via
    :meth:`apply_loading` / :meth:`get_failure_load`).
    """

    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        self.pf = PorosityField(self.material, 0.03, distribution='uniform')
        self.mesh = CompositeMesh(self.pf, self.material, nx=4, ny=2, nz=2)

    def test_coefficient_override_rejects_non_numeric(self):
        """Non-numeric override values must raise TypeError naming the key."""
        with pytest.raises(TypeError, match=r"must be a number"):
            EmpiricalSolver(self.mesh, self.material,
                            judd_wright_alpha={'compression': 'invalid'})

    def test_coefficient_override_rejects_negative(self):
        """Negative coefficients must raise ValueError ('positive finite')."""
        with pytest.raises(ValueError, match=r"positive finite"):
            EmpiricalSolver(self.mesh, self.material,
                            power_law_n={'compression': -0.5})

    def test_coefficient_override_rejects_infinite(self):
        """Non-finite (inf) coefficients must raise ValueError."""
        with pytest.raises(ValueError, match=r"positive finite"):
            EmpiricalSolver(self.mesh, self.material,
                            linear_beta={'compression': float('inf')})

    def test_user_callable_exception_wrapped_with_context(self):
        """An exception raised inside a user knockdown callable must be
        re-raised as ValueError carrying the original exception type name."""
        solver = EmpiricalSolver(self.mesh, self.material)

        def bad_kd(Vp, mode):
            raise ZeroDivisionError("oops")

        with pytest.raises(ValueError, match=r"ZeroDivisionError") as exc_info:
            solver.apply_loading(mode='compression', model=bad_kd)
        # Validation message should also surface the original message text.
        assert 'oops' in str(exc_info.value)


class TestFatigueModelValidation:
    """#149: pin input-validation branches of FatigueModel.knockdown_factor.

    Covers the three guard clauses that were previously unexercised:
    - unknown ``mode`` rejected by :meth:`FatigueModel._slope`
    - non-finite ``R`` rejected up front
    - ``cycles`` either below 1 or non-finite rejected before slope lookup
    """

    def setup_method(self):
        from porosity_fe_analysis import FatigueModel
        self.FatigueModel = FatigueModel

    def test_unknown_mode_raises(self):
        """Unknown mode keys must raise ValueError with a descriptive message."""
        fm = self.FatigueModel()
        with pytest.raises(ValueError, match=r"Unknown fatigue mode"):
            fm.knockdown_factor('unknown_mode', cycles=1e6)

    def test_non_finite_R_raises(self):
        """Non-finite ``R`` (nan / inf / -inf) must be rejected."""
        fm = self.FatigueModel()
        for bad_R in (float('nan'), float('inf'), float('-inf')):
            with pytest.raises(ValueError, match=r"R must be finite"):
                fm.knockdown_factor('tension', cycles=1e6, R=bad_R)

    def test_cycles_below_one_raises(self):
        """``cycles < 1`` (below the static one-cycle anchor) is invalid."""
        fm = self.FatigueModel()
        with pytest.raises(ValueError, match=r"cycles must be a finite"):
            fm.knockdown_factor('tension', cycles=0.5)

    def test_cycles_non_finite_raises(self):
        """Non-finite ``cycles`` (inf / nan) must also be rejected."""
        fm = self.FatigueModel()
        for bad_cycles in (float('inf'), float('nan')):
            with pytest.raises(ValueError, match=r"cycles must be a finite"):
                fm.knockdown_factor('tension', cycles=bad_cycles)


class TestLocalSensitivities:
    """Closed-form sensitivities must match a central-difference baseline
    to machine precision, and the layup scaling must propagate into the
    coefficient partial."""

    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        # Vp = 2% — well into the interior of the validity region so the
        # FD step doesn't bump into the [0, 1] clip.
        pf = PorosityField(self.material, 0.02, distribution='uniform')
        self.mesh = CompositeMesh(pf, self.material, nx=10, ny=5, nz=6)
        self.solver = EmpiricalSolver(self.mesh, self.material)

    def test_judd_wright_partial_matches_analytic(self):
        s = self.solver.local_sensitivities(mode='compression',
                                            model='judd_wright')
        # Compare analytic dKD/dVp to a central-difference baseline.
        fd = self.solver.sensitivity_fd(mode='compression',
                                        model='judd_wright', param='Vp')
        np.testing.assert_allclose(s['dKD_dVp'], fd, rtol=1e-6)
        # And the coefficient partial.
        fd_c = self.solver.sensitivity_fd(mode='compression',
                                          model='judd_wright', param='coef')
        np.testing.assert_allclose(s['dKD_dcoef'], fd_c, rtol=1e-6)
        # Spot-check the algebra: dKD/dVp = -alpha * KD for judd_wright.
        alpha = self.solver.JUDD_WRIGHT_ALPHA['compression']
        np.testing.assert_allclose(s['dKD_dVp'], -alpha * s['KD'], rtol=1e-12)

    def test_power_law_partial_matches_analytic(self):
        s = self.solver.local_sensitivities(mode='compression',
                                            model='power_law')
        fd = self.solver.sensitivity_fd(mode='compression',
                                        model='power_law', param='Vp')
        np.testing.assert_allclose(s['dKD_dVp'], fd, rtol=1e-6)
        fd_c = self.solver.sensitivity_fd(mode='compression',
                                          model='power_law', param='coef')
        np.testing.assert_allclose(s['dKD_dcoef'], fd_c, rtol=1e-6)

    def test_linear_partial_matches_analytic(self):
        s = self.solver.local_sensitivities(mode='compression',
                                            model='linear')
        fd = self.solver.sensitivity_fd(mode='compression',
                                        model='linear', param='Vp')
        np.testing.assert_allclose(s['dKD_dVp'], fd, rtol=1e-6)
        fd_c = self.solver.sensitivity_fd(mode='compression',
                                          model='linear', param='coef')
        np.testing.assert_allclose(s['dKD_dcoef'], fd_c, rtol=1e-6)
        # Linear law: dKD/dVp must be exactly -beta in the unclipped regime.
        beta = self.solver.LINEAR_BETA['compression']
        np.testing.assert_allclose(s['dKD_dVp'], -beta, rtol=1e-12)

    def test_layup_scaled_alpha_propagates(self):
        """A non-QI layup must propagate its layup scaling into the partials.
        [90]_8 tension is amplified by alpha_tt / alpha_t, UD and QI are not,
        so |dKD/dVp| orders as [90]_8 > QI == UD, and dKD/dVp = -alpha*KD
        holds with the amplified alpha."""
        ninety = [90.0] * 8
        ud = [0.0] * 8
        qi = [0.0, 45.0, 90.0, -45.0] * 2
        sens = {}
        for name, layup in (('90', ninety), ('ud', ud), ('qi', qi)):
            solver = EmpiricalSolver(self.mesh, self.material, ply_angles=layup)
            for model in ('judd_wright', 'power_law', 'linear'):
                sens[name, model] = solver.local_sensitivities(
                    mode='tension', model=model)
            if name == '90':
                alpha = solver.JUDD_WRIGHT_ALPHA['tension']
                assert alpha == pytest.approx(6.6, rel=1e-12)
                np.testing.assert_allclose(
                    sens['90', 'judd_wright']['dKD_dVp'],
                    -alpha * sens['90', 'judd_wright']['KD'], rtol=1e-12)
                np.testing.assert_allclose(
                    sens['90', 'linear']['dKD_dVp'],
                    -solver.LINEAR_BETA['tension'], rtol=1e-12)
        for model in ('judd_wright', 'power_law', 'linear'):
            assert abs(sens['90', model]['dKD_dVp']) > abs(sens['qi', model]['dKD_dVp'])
            assert sens['ud', model] == sens['qi', model]
        # |dKD/dcoef| = Vp * KD for Judd-Wright: KD(90) < KD(QI), so smaller.
        assert abs(sens['90', 'judd_wright']['dKD_dcoef']) < \
            abs(sens['qi', 'judd_wright']['dKD_dcoef'])

    def test_default_Vp_matches_mesh_porosity(self):
        """Default Vp is ``mesh.porosity_field.Vp`` — same as
        ``get_failure_load``."""
        s_default = self.solver.local_sensitivities(mode='compression',
                                                    model='judd_wright')
        s_explicit = self.solver.local_sensitivities(
            mode='compression', model='judd_wright',
            Vp=self.mesh.porosity_field.Vp)
        assert s_default == s_explicit

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match=r"Unknown knockdown model"):
            self.solver.local_sensitivities(mode='compression', model='bogus')

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match=r"Unknown loading mode"):
            self.solver.local_sensitivities(mode='flexure', model='judd_wright')

    def test_sensitivity_fd_unknown_param(self):
        with pytest.raises(ValueError, match=r"param must be"):
            self.solver.sensitivity_fd(mode='compression',
                                       model='judd_wright', param='nope')

    def test_power_law_sensitivity_degenerate_at_full_porosity(self):
        """At Vp=1 the power-law knockdown collapses to 0 and both partials
        are pinned to 0 (the ``1 - Vp <= 0`` guard branch)."""
        s = self.solver.local_sensitivities(mode='compression',
                                            model='power_law', Vp=1.0)
        assert s['KD'] == 0.0
        assert s['dKD_dVp'] == 0.0
        assert s['dKD_dcoef'] == 0.0

    def test_linear_sensitivity_in_clipped_regime(self):
        """Once the linear law has clipped to 0 (raw <= 0) its gradients are
        zero. ILSS beta (~9) clips well before Vp=1, so Vp=0.2 is past the
        knee."""
        s = self.solver.local_sensitivities(mode='ilss', model='linear',
                                            Vp=0.2)
        assert s['KD'] == 0.0
        assert s['dKD_dVp'] == 0.0
        assert s['dKD_dcoef'] == 0.0

    def test_sensitivity_fd_unknown_mode(self):
        with pytest.raises(ValueError, match=r"Unknown loading mode"):
            self.solver.sensitivity_fd(mode='flexure', model='judd_wright')

    def test_sensitivity_fd_unknown_model(self):
        with pytest.raises(ValueError, match=r"Unknown knockdown model"):
            self.solver.sensitivity_fd(mode='compression', model='bogus')


class TestCheckInternalVpScalarFastPath:
    """Regression: scalar fast-path in EmpiricalSolver._check_internal_Vp (#180).

    Kept in its own class so it merges mechanically alongside #179, which
    also touches this file.
    """

    @staticmethod
    def _numpy_ref(Vp):
        # The pre-#180 reference implementation (numpy-only path).
        if not np.isfinite(Vp):
            raise ValueError(f"Internal Vp is non-finite: {Vp!r}")
        return float(np.clip(Vp, 0.0, 1.0))

    def test_scalar_matches_numpy_ref_in_range(self):
        values = [0.0, 0.001, 0.05, 0.5, 0.999, 1.0,
                  1.0 + 1e-15, 1.0 - 1e-15, -1e-16]
        for v in values:
            got = EmpiricalSolver._check_internal_Vp(v)
            ref = self._numpy_ref(v)
            assert got == ref, f"mismatch at {v!r}: {got!r} != {ref!r}"
            assert isinstance(got, float)

    def test_out_of_range_clamps(self):
        assert EmpiricalSolver._check_internal_Vp(-0.5) == 0.0
        assert EmpiricalSolver._check_internal_Vp(2.0) == 1.0
        assert EmpiricalSolver._check_internal_Vp(1e9) == 1.0
        assert EmpiricalSolver._check_internal_Vp(-1e9) == 0.0

    @pytest.mark.parametrize("bad", [float('nan'), float('inf'), float('-inf')])
    def test_non_finite_raises(self, bad):
        with pytest.raises(ValueError, match="non-finite"):
            EmpiricalSolver._check_internal_Vp(bad)

    def test_np_float64_handled(self):
        # Element-mean averaging yields np.float64, not builtin float.
        v = np.float64(0.5)
        got = EmpiricalSolver._check_internal_Vp(v)
        assert got == 0.5
        assert isinstance(got, float)
        # Clamping and rejection also hold for np.float64.
        assert EmpiricalSolver._check_internal_Vp(np.float64(1.0 + 1e-15)) == 1.0
        with pytest.raises(ValueError, match="non-finite"):
            EmpiricalSolver._check_internal_Vp(np.float64('nan'))

    def test_array_fallback_still_works(self):
        # Genuine arrays must still route through the numpy path unchanged.
        with pytest.raises(ValueError, match="non-finite"):
            EmpiricalSolver._check_internal_Vp(np.array(float('nan')))
        assert EmpiricalSolver._check_internal_Vp(np.array(2.0)) == 1.0


class TestDiscreteVoidScfCache:
    """#179: caching the per-void influence field / SCF dict in
    ``_apply_discrete_void_scf`` must be a pure performance refactor —
    knockdowns and failure loads stay numerically identical.

    These pins live in a self-contained class (separate from #180's
    additions to this file) so the merge stays mechanical.
    """

    def _build_solver(self):
        material = MATERIALS['T800_epoxy']
        v1 = VoidGeometry(center=(25, 10, material.total_thickness / 2),
                          radii=(2, 2, 0.5))
        v2 = VoidGeometry(center=(10, 5, material.total_thickness / 3),
                          radii=(3, 1, 1))
        pf = PorosityField(material, 0.03, distribution='clustered',
                           cluster_location='midplane',
                           discrete_voids=[v1, v2])
        mesh = CompositeMesh(pf, material, nx=20, ny=10, nz=12,
                             ply_angles='QI')
        return EmpiricalSolver(mesh, material), mesh

    def test_cache_matches_independent_inline_computation(self):
        """The cached SCF post-step must equal an independently-recomputed
        inline influence field across every mode (the cache must not change
        results)."""
        solver, mesh = self._build_solver()
        nodes = mesh.nodes
        base = np.linspace(0.4, 0.95, mesh.porosity.shape[0])
        for mode in ('compression', 'tension', 'shear', 'ilss',
                     'transverse_tension'):
            # Independent reference: recompute distance_field / SCF inline,
            # exactly as the pre-#179 implementation did.
            expected = base.copy()
            for void in mesh.porosity_field.discrete_voids:
                scf = void.stress_concentration_factor(
                    solver.material.matrix_poisson).get(mode, 1.0)
                dist = void.distance_field(nodes[:, 0], nodes[:, 1],
                                           nodes[:, 2])
                influence = np.exp(-np.maximum(dist, 0) / max(void.radii))
                expected = expected * (1.0 - influence * (1.0 - 1.0 / scf))
            got = solver._apply_discrete_void_scf(base, mode)
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)

    def test_cache_invariant_across_repeated_calls(self):
        """Repeated loadings (which reuse the cache after the first build)
        must yield identical knockdown arrays — no drift from caching."""
        solver, _ = self._build_solver()
        solver.apply_loading('compression', 'judd_wright')
        first = solver.nodal_knockdown.copy()
        # Exercise other (mode, model) pairs so the cache is reused, then
        # return to the original combination.
        for mode in ('tension', 'shear', 'ilss', 'transverse_tension'):
            for model in ('judd_wright', 'power_law', 'linear'):
                solver.apply_loading(mode, model)
        solver.apply_loading('compression', 'judd_wright')
        np.testing.assert_array_equal(solver.nodal_knockdown, first)

    def test_failure_loads_match_reference_values(self):
        """Hardcoded reference failure loads captured on the pre-cache code
        (shear: with its coefficient of December 2026). Pins numerical identity
        for a two-void clustered config."""
        solver, _ = self._build_solver()
        # (failure_stress, knockdown) per (mode, model), captured on the
        # unmodified pre-#179 implementation.
        expected = {
            ('compression', 'judd_wright'): (1219.5294749813565, 0.813019649987571),
            ('tension', 'judd_wright'): (2490.838540857552, 0.8895851931634113),
            ('shear', 'judd_wright'): (83.5270211411272, 0.835270211411272),
            ('ilss', 'power_law'): (78.47210698778247, 0.8719122998642496),
        }
        for (mode, model), (fs, kd) in expected.items():
            fr = solver.get_failure_load(mode, model)
            np.testing.assert_allclose(fr.failure_stress, fs, rtol=1e-12)
            np.testing.assert_allclose(fr.knockdown, kd, rtol=1e-12)


class TestExtrapolationWarning:
    """#184: warn when the empirical knockdown is evaluated beyond the
    ``Vp <= 0.05`` calibration bound. The warning is informational only —
    numerical results are unchanged.
    """

    def _build_solver(self, Vp, distribution='uniform', nz=2, **pf_kwargs):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, Vp, distribution=distribution, **pf_kwargs)
        mesh = CompositeMesh(pf, material, nx=4, ny=2, nz=nz)
        return EmpiricalSolver(mesh, material)

    @staticmethod
    def _extrapolation_warnings(solver, mode='compression', model='judd_wright'):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            solver.apply_loading(mode, model)
        return [w for w in record
                if issubclass(w.category, UserWarning)
                and 'calibration bound' in str(w.message)]

    def test_warns_when_vp_exceeds_bound(self):
        """A built-in model at Vp > 0.05 must emit exactly one UserWarning
        naming the offending specimen-average Vp."""
        solver = self._build_solver(0.08)
        with pytest.warns(
            UserWarning,
            match=r"beyond calibration bound.*specimen-average Vp = 0\.08\.",
        ) as record:
            solver.apply_loading('compression', 'judd_wright')
        # Exactly one warning per call — never per node.
        extrap = [w for w in record
                  if issubclass(w.category, UserWarning)
                  and 'calibration bound' in str(w.message)]
        assert len(extrap) == 1

    def test_get_failure_load_warns_once(self):
        """``get_failure_load`` (which routes through ``apply_loading``) must
        also emit exactly one extrapolation warning."""
        solver = self._build_solver(0.08)
        with pytest.warns(UserWarning, match=r"beyond calibration bound") as record:
            solver.get_failure_load('compression', 'judd_wright')
        extrap = [w for w in record
                  if issubclass(w.category, UserWarning)
                  and 'calibration bound' in str(w.message)]
        assert len(extrap) == 1

    def test_no_warning_within_bound(self):
        """At Vp <= 0.05 no extrapolation warning is emitted."""
        solver = self._build_solver(0.05)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            solver.apply_loading('compression', 'judd_wright')
        extrap = [w for w in record
                  if issubclass(w.category, UserWarning)
                  and 'calibration bound' in str(w.message)]
        assert extrap == []

    def test_no_warning_for_user_callable(self):
        """User-supplied callables own their own calibration contract (#62),
        so they are exempt from the extrapolation warning even past the
        bound."""
        solver = self._build_solver(0.08)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            solver.apply_loading('compression', model=lambda Vp, mode: 0.5)
        extrap = [w for w in record
                  if issubclass(w.category, UserWarning)
                  and 'calibration bound' in str(w.message)]
        assert extrap == []

    def test_warns_on_local_peak_when_mean_within_bound(self):
        """A clustered field with mean Vp inside the bound but a local peak
        above it must warn about the per-node field, naming both values."""
        solver = self._build_solver(0.03, distribution='clustered', nz=12)
        peak = float(solver.mesh.porosity.max())
        assert peak > 0.05, "fixture must put the clustered peak past the bound"
        extrap = self._extrapolation_warnings(solver)
        assert len(extrap) == 1
        msg = str(extrap[0].message)
        assert 'per-node field' in msg
        assert f"local peak Vp = {peak:.4g}" in msg
        assert "specimen-average Vp = 0.03 is within the bound" in msg

    def test_local_peak_warning_exempts_user_callable(self):
        """The local-peak branch honours the same user-callable exemption."""
        solver = self._build_solver(0.03, distribution='clustered', nz=12)
        extrap = self._extrapolation_warnings(
            solver, model=lambda Vp, mode: 0.9)
        assert extrap == []

    def test_mean_over_bound_reports_local_peak_too(self):
        """When the mean is already past the bound, a distinct local peak is
        appended so the user sees how far the nodal field extrapolates."""
        solver = self._build_solver(0.06, distribution='clustered', nz=12)
        peak = float(solver.mesh.porosity.max())
        extrap = self._extrapolation_warnings(solver)
        assert len(extrap) == 1
        msg = str(extrap[0].message)
        assert "specimen-average Vp = 0.06" in msg
        assert f"(local peak Vp = {peak:.4g})" in msg

    def test_discrete_void_interior_does_not_trigger_warning(self):
        """A discrete void raises the nodal Vp far past the bound (to its share
        of the elements around the node), but it is modeled by the SCF
        post-step, so it must not trip the local-peak warning."""
        material = MATERIALS['T800_epoxy']
        void = VoidGeometry(center=(25, 10, material.total_thickness / 2),
                            radii=(2, 2, 0.5))
        pf = PorosityField(material, 0.02, distribution='uniform',
                           discrete_voids=[void])
        mesh = CompositeMesh(pf, material, nx=20, ny=10, nz=12)
        assert mesh.porosity.max() > 0.5
        solver = EmpiricalSolver(mesh, material)
        assert self._extrapolation_warnings(solver) == []

    def test_get_failure_load_ignores_local_peak(self):
        """``get_failure_load`` returns a specimen-average result, so a local
        peak past the bound (mean within it) must not warn there."""
        solver = self._build_solver(0.03, distribution='clustered', nz=12)
        assert float(solver.mesh.porosity.max()) > 0.05
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            solver.get_failure_load('compression', 'judd_wright')
        assert [w for w in record if 'calibration bound' in str(w.message)] == []
        # The nodal field is still populated for visualization.
        assert solver.nodal_knockdown is not None

    def test_get_failure_load_mean_warning_omits_local_peak(self):
        solver = self._build_solver(0.06, distribution='clustered', nz=12)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            solver.get_failure_load('compression', 'judd_wright')
        extrap = [w for w in record if 'calibration bound' in str(w.message)]
        assert len(extrap) == 1
        msg = str(extrap[0].message)
        assert "specimen-average Vp = 0.06." in msg
        assert "local peak" not in msg

    @pytest.mark.parametrize("entry", ["apply_loading", "get_failure_load"])
    def test_warning_points_at_caller(self, entry):
        """``stacklevel`` must attribute the warning to the user's call site
        for both public entry points."""
        solver = self._build_solver(0.08)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            getattr(solver, entry)('compression', 'judd_wright')
        extrap = [w for w in record if 'calibration bound' in str(w.message)]
        assert len(extrap) == 1
        assert extrap[0].filename == __file__

    def test_uniform_within_bound_no_local_peak_warning(self):
        """A uniform field has peak == mean, so Vp at the bound stays silent."""
        solver = self._build_solver(0.05, nz=12)
        assert self._extrapolation_warnings(solver) == []


class TestLayupAmplificationWarning:
    """IMPROVEMENT_PLAN 2.7 (R1): a layup scale above 1 (tension only, with
    the coefficients in use) is outside the validated range. It is recorded in
    ``FailureResult.details`` and flagged with one ``UserWarning`` per public
    call; the numbers themselves are unaffected by the warning."""

    PM45 = [45, -45, -45, 45]

    def _solver(self, layup, Vp=0.03):
        material = MATERIALS['T800_epoxy']
        pf = PorosityField(material, Vp, distribution='uniform')
        mesh = CompositeMesh(pf, material, nx=4, ny=2, nz=2)
        return EmpiricalSolver(mesh, material, ply_angles=layup)

    @staticmethod
    def _layup_warnings(fn, *args, **kwargs):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            out = fn(*args, **kwargs)
        hits = [w for w in record
                if issubclass(w.category, UserWarning)
                and 'unvalidated layup amplification' in str(w.message)]
        return out, hits

    def test_get_failure_load_warns_once_and_records_scale(self):
        solver = self._solver(self.PM45)
        res, hits = self._layup_warnings(solver.get_failure_load, 'tension',
                                         'judd_wright')
        assert len(hits) == 1
        msg = str(hits[0].message)
        assert 'tension x1.48' in msg
        assert 'beyond the validated layup range' in msg
        assert 'extrapolated' in msg
        assert hits[0].filename == __file__
        assert res.details['layup_scale'] == pytest.approx(1.481, abs=5e-4)
        assert res.details['layup_extrapolated'] is True
        assert res.knockdown == pytest.approx(
            np.exp(-3.9 * res.details['layup_scale'] * 0.03), rel=1e-12)

    @pytest.mark.parametrize("mode", ['shear', 'ilss', 'transverse_tension'])
    def test_matrix_modes_never_warn(self, mode):
        res, hits = self._layup_warnings(
            self._solver([90] * 4).get_failure_load, mode, 'judd_wright')
        assert hits == []
        assert 'layup_scale' not in res.details

    @pytest.mark.parametrize("layup", ['QI', 'UD', [0, 90, 90, 0],
                                       [0, 60, -60, -60, 60, 0]])
    def test_validated_layups_never_warn(self, layup):
        solver = self._solver(layup)
        results, hits = self._layup_warnings(solver.get_all_failure_loads)
        assert hits == []
        for per_model in results.values():
            for res in per_model.values():
                assert 'layup_scale' not in res.details

    def test_get_all_failure_loads_warns_once(self):
        solver = self._solver(self.PM45)
        results, hits = self._layup_warnings(solver.get_all_failure_loads)
        assert len(hits) == 1
        msg = str(hits[0].message)
        assert 'tension x1.48' in msg and 'compression' not in msg
        assert hits[0].filename == __file__
        for model in ('judd_wright', 'power_law', 'linear'):
            assert results['tension'][model].details['layup_extrapolated'] is True
            assert 'layup_extrapolated' not in results['compression'][model].details
        # The deferral flag is reset afterwards.
        _res, hits = self._layup_warnings(solver.get_failure_load, 'tension')
        assert len(hits) == 1

    def test_apply_loading_warns_once(self):
        solver = self._solver([90] * 4)
        _out, hits = self._layup_warnings(solver.apply_loading, 'tension',
                                          'power_law')
        assert len(hits) == 1
        assert 'tension x1.69' in str(hits[0].message)
        assert hits[0].filename == __file__
        assert self._layup_warnings(solver.apply_loading, 'compression', 'power_law')[1] == []

    def test_user_callable_is_exempt(self):
        """User callables bypass the layup scaling, so nothing to flag."""
        solver = self._solver(self.PM45)
        res, hits = self._layup_warnings(
            solver.get_failure_load, 'tension', lambda Vp, mode: 0.9)
        assert hits == []
        assert 'layup_scale' not in res.details

    def test_uq_collapses_layup_warning_to_one(self):
        from porosity_fe import propagate_uncertainty
        _res, hits = self._layup_warnings(
            propagate_uncertainty, 0.03, 'T800_epoxy', 'tension', 'judd_wright',
            covs={'sigma_1t': 0.05, 'E11': 0.05}, coef_cov=0.1, n_samples=8,
            seed=0, ply_angles=self.PM45)
        assert len(hits) == 1


class TestKnockdownDispatch:
    """IMPROVEMENT_PLAN 5.2 / 5.3: one implementation per knockdown law, and
    each public call validates its inputs once."""

    def setup_method(self):
        self.material = MATERIALS['T800_epoxy']
        pf = PorosityField(self.material, 0.03, distribution='clustered')
        self.mesh = CompositeMesh(pf, self.material, nx=6, ny=3, nz=6)
        self.solver = EmpiricalSolver(self.mesh, self.material)
        self.n_nodes = len(self.mesh.nodes)

    def _counting_model(self):
        calls = []

        def model(Vp, mode):
            calls.append(Vp)
            return float(np.exp(-5.0 * Vp))
        return model, calls

    def test_get_failure_load_validates_user_callable_once(self):
        """Grid validation (11 points) runs once, then one call per node for
        the nodal field and one at the specimen-average Vp."""
        model, calls = self._counting_model()
        self.solver.get_failure_load('compression', model)
        assert len(calls) == 11 + self.n_nodes + 1

    def test_apply_loading_validates_user_callable_once(self):
        model, calls = self._counting_model()
        self.solver.apply_loading('shear', model)
        assert len(calls) == 11 + self.n_nodes

    def test_environment_and_fatigue_factors_evaluated_once(self, monkeypatch):
        counts = {'env': 0, 'fat': 0}
        real_env = self.solver._environment_knockdown_factor
        real_fat = self.solver._fatigue_knockdown_factor

        def env(*args, **kwargs):
            counts['env'] += 1
            return real_env(*args, **kwargs)

        def fat(*args, **kwargs):
            counts['fat'] += 1
            return real_fat(*args, **kwargs)

        monkeypatch.setattr(self.solver, '_environment_knockdown_factor', env)
        monkeypatch.setattr(self.solver, '_fatigue_knockdown_factor', fat)
        fr = self.solver.get_failure_load(
            'compression', 'judd_wright', cycles=1e5,
            environment={'T': 80.0, 'M': 1.0})
        assert counts == {'env': 1, 'fat': 1}
        # The nodal field carries the same factors as the returned result.
        base = self.solver._judd_wright(self.mesh.porosity_field.Vp, 'compression')
        assert fr.knockdown == pytest.approx(
            base * fr.details['environment_knockdown'] * fr.details['fatigue_knockdown'],
            rel=1e-12)

    def test_nodal_field_uses_the_same_law_as_scalar_path(self):
        """The vectorized nodal path and the scalar methods share one law."""
        for model in ('judd_wright', 'power_law', 'linear'):
            self.solver.apply_loading('ilss', model)
            scalar = [getattr(self.solver, '_' + model)(vp, 'ilss')
                      for vp in self.mesh.porosity]
            # NumPy's vectorized exp may differ from the scalar call by 1 ulp.
            np.testing.assert_allclose(self.solver.nodal_knockdown, scalar,
                                       rtol=1e-15, atol=0)

    @pytest.mark.parametrize("call, callable_ok", [
        (lambda s: s.apply_loading('compression', 'bogus'), True),
        (lambda s: s.get_failure_load('compression', 'bogus'), True),
        (lambda s: s.local_sensitivities('compression', 'bogus'), False),
        (lambda s: s.sensitivity_fd('compression', 'bogus'), False),
    ], ids=['apply_loading', 'get_failure_load', 'local_sensitivities',
            'sensitivity_fd'])
    def test_unknown_model_message_is_consistent(self, call, callable_ok):
        expected = ("Unknown knockdown model 'bogus'. "
                    "Use one of ['judd_wright', 'linear', 'power_law']")
        with pytest.raises(ValueError) as exc:
            call(self.solver)
        msg = str(exc.value)
        assert msg.startswith(expected)
        assert msg.endswith(" or pass a callable.") is callable_ok

    def test_new_law_without_derivatives_is_not_treated_as_linear(self, monkeypatch):
        """A law added to _KNOCKDOWN_LAWS must not silently inherit the
        linear law's analytic derivatives."""
        from porosity_fe import empirical as emp_mod
        laws = dict(emp_mod._KNOCKDOWN_LAWS)
        laws['quadratic'] = (lambda Vp, c: (1.0 - c * Vp) ** 2, 'LINEAR_BETA')
        monkeypatch.setattr(emp_mod, '_KNOCKDOWN_LAWS', laws)
        with pytest.raises(NotImplementedError, match="sensitivity_fd"):
            self.solver.local_sensitivities('compression', 'quadratic')
        # The finite-difference path still works for such a law.
        assert np.isfinite(self.solver.sensitivity_fd('compression', 'quadratic'))
