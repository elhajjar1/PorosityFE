"""Dedicated unit tests for :mod:`porosity_fe.pipeline` (IMPROVEMENT_PLAN 6.6).

tests/test_cli.py covers the parallel sweep (serial/parallel agreement,
worker-exception propagation, completion-order independence) and
tests/test_integration.py the ``ConfigResult`` dict shim. This module pins
the serial orchestration contracts that were only exercised incidentally:
the ``build_empirical_pipeline`` factory (including ``solver_kwargs=``),
``_resolve_n_jobs`` edge cases, ``_analyze_one``'s output, what
``compare_configurations`` / ``sweep_configurations`` return, and the
closed-form headline numbers they carry.

Headline knockdowns are checked against the Judd-Wright closed form
``KD = exp(-alpha * Vp)`` with the QI coefficients (the default QI layup
has a layup scale of exactly 1 for every mode).
"""

import dataclasses
import logging
import math

import numpy as np
import pytest

from porosity_fe import (
    MATERIALS,
    POROSITY_CONFIGS,
    Calibration,
    CompositeMesh,
    ConfigArtifacts,
    ConfigResult,
    EmpiricalSolver,
    PorosityField,
    build_empirical_pipeline,
    compare_configurations,
    load_results_from_json,
    save_results_to_json,
    sweep_configurations,
)
from porosity_fe import pipeline
from porosity_fe.pipeline import (
    _DEFAULT_MESH_RES,
    _DEFAULT_NZ_MAX,
    _analyze_one,
    _default_mesh_resolution,
    _log_result_summary,
    _resolve_n_jobs,
)

T800 = MATERIALS['T800_epoxy']
TINY = (4, 3, 3)
TWO_CONFIGS = {
    'uniform_spherical': POROSITY_CONFIGS['uniform_spherical'],
    'clustered_midplane': POROSITY_CONFIGS['clustered_midplane'],
}


def _jw(mode, Vp):
    """Closed-form QI Judd-Wright knockdown."""
    return math.exp(-Calibration.JUDD_WRIGHT_ALPHA_QI[mode] * Vp)


class TestBuildEmpiricalPipeline:
    """``build_empirical_pipeline`` wires field -> mesh -> solver consistently."""

    def test_returns_linked_triple(self):
        """The solver wraps the returned mesh, which wraps the returned field."""
        pf, mesh, emp = build_empirical_pipeline(T800, 0.02, mesh_res=TINY)
        assert isinstance(pf, PorosityField)
        assert isinstance(mesh, CompositeMesh)
        assert isinstance(emp, EmpiricalSolver)
        assert mesh.porosity_field is pf
        assert emp.mesh is mesh
        assert pf.Vp == 0.02
        assert pf.material is T800 and mesh.material is T800 and emp.material is T800

    def test_mesh_res_order_is_nx_ny_nz(self):
        """``mesh_res`` maps to (nx, ny, nz) in that order."""
        _, mesh, _ = build_empirical_pipeline(T800, 0.02, mesh_res=(5, 2, 3))
        assert (mesh.nx, mesh.ny, mesh.nz) == (5, 2, 3)
        assert len(mesh.elements) == 5 * 2 * 3
        assert len(mesh.nodes) == 6 * 3 * 4

    def test_default_mesh_is_production_resolution(self):
        """Omitting ``mesh_res`` uses the single-source production default:
        30 x 10 in plane, one element layer per ply."""
        assert _DEFAULT_MESH_RES == (30, 10, None)
        _, mesh, _ = build_empirical_pipeline(T800, 0.02)
        assert (mesh.nx, mesh.ny, mesh.nz) == _default_mesh_resolution(24) \
            == (30, 10, 24)
        assert mesh.layup_discrepancies() == []

    @pytest.mark.parametrize("name", sorted(MATERIALS))
    def test_default_mesh_resolves_every_preset(self, name):
        """Every preset (8, 16 and 24 plies) gets nz = n_plies, so the FE
        laminate on the default mesh is the requested one."""
        mat = MATERIALS[name]
        _, mesh, _ = build_empirical_pipeline(mat, 0.02)
        assert (mesh.nx, mesh.ny, mesh.nz) == (30, 10, mat.n_plies)
        assert mesh.layup_discrepancies() == []

    @pytest.mark.parametrize("pattern, n_plies, expected", [
        ([0.0], 100, 48),                              # UD: any nz resolves it
        ([0.0] * 4 + [90.0] * 4, 64, 48),              # 4-ply blocks, 4/3 ply per layer
        ([0.0] * 6 + [90.0] * 6, 60, 40),              # 6-ply blocks: 1.5 plies per layer
        ([45.0] * 8 + [-45.0] * 8 + [0.0] * 8, 72, 45),     # 1.6 plies per layer
    ])
    def test_thick_blocked_layups_resolve_within_the_cap(self, caplog, pattern, n_plies,
                                                         expected):
        """Issue #226: above the cap the default nz is the largest whose
        element layers each cover plies of one angle."""
        thick = dataclasses.replace(T800, n_plies=n_plies)
        with caplog.at_level(logging.INFO, logger="porosity_fe_analysis"):
            assert _default_mesh_resolution(n_plies, pattern) == (30, 10, expected)
        assert "each element layer covers plies of one angle" in caplog.text
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        _, mesh, _ = build_empirical_pipeline(thick, 0.02, ply_angles=pattern)
        assert mesh.nz == expected and mesh.layup_discrepancies() == []

    def test_unresolvable_thick_layup_warns(self, caplog):
        thick = dataclasses.replace(T800, n_plies=64)
        with caplog.at_level(logging.INFO, logger="porosity_fe_analysis"):
            _, mesh, _ = build_empirical_pipeline(thick, 0.02, ply_angles=[0.0, 90.0])
        assert mesh.nz == _DEFAULT_NZ_MAX and mesh.layup_discrepancies()
        warnings_ = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("merge plies of different angles" in r.getMessage()
                   and "mesh_res=(30, 10, 64)" in r.getMessage() for r in warnings_)

    def test_nz_max(self):
        thick = dataclasses.replace(T800, n_plies=64)
        _, mesh, _ = build_empirical_pipeline(thick, 0.02, ply_angles=[0.0, 90.0], nz_max=64)
        assert mesh.nz == 64 and mesh.layup_discrepancies() == []
        assert _default_mesh_resolution(20, nz_max=8) == (30, 10, 8)
        assert _default_mesh_resolution(20, 'UD', nz_max=8) == (30, 10, 8)
        # An explicit mesh_res wins over nz_max.
        _, mesh, _ = build_empirical_pipeline(thick, 0.02, mesh_res=(6, 3, 16), nz_max=64)
        assert mesh.nz == 16
        for bad in (0, -3, 2.5, True, "48"):
            with pytest.raises(ValueError, match="nz_max must be a positive integer"):
                _default_mesh_resolution(64, nz_max=bad)

    def test_default_nz_is_capped_for_thick_laminates(self, caplog):
        """Above ``_DEFAULT_NZ_MAX`` plies the default stops at the cap (and
        says so) instead of growing the FE mesh with the ply count."""
        assert _default_mesh_resolution(_DEFAULT_NZ_MAX) == (30, 10, _DEFAULT_NZ_MAX)
        with caplog.at_level(logging.INFO, logger="porosity_fe_analysis"):
            assert _default_mesh_resolution(200) == (30, 10, _DEFAULT_NZ_MAX)
        assert "nz capped at 48 for the 200-ply laminate" in caplog.text
        thick = dataclasses.replace(T800, n_plies=60)
        _, mesh, _ = build_empirical_pipeline(thick, 0.02)
        assert mesh.nz == _DEFAULT_NZ_MAX
        # The mesh caps stay far away: 30 * 10 * 48 elements.
        assert mesh.n_elements == 14_400 < CompositeMesh._MAX_TOTAL_ELEMENTS

    @pytest.mark.parametrize("bad", [0, -24, 2.5, True, None, "24"])
    def test_default_mesh_rejects_bad_ply_counts(self, bad):
        with pytest.raises(ValueError, match="n_plies must be a positive integer"):
            _default_mesh_resolution(bad)

    def test_empirical_failure_loads_do_not_depend_on_nz(self):
        """The failure loads use the specimen-average Vp, so the old 12-layer
        and the ply-resolving default mesh give the same numbers bit for
        bit (same platform); only the sampled nodal field differs."""
        cfg = POROSITY_CONFIGS['interface_penny']
        _, old_mesh, old = build_empirical_pipeline(
            T800, 0.03, mesh_res=(30, 10, 12), porosity_config=cfg)
        _, new_mesh, new = build_empirical_pipeline(T800, 0.03, porosity_config=cfg)
        a, b = old.get_all_failure_loads(), new.get_all_failure_loads()
        for mode in a:
            for model in a[mode]:
                assert a[mode][model].failure_stress == b[mode][model].failure_stress
                assert a[mode][model].knockdown == b[mode][model].knockdown
        assert old.nodal_knockdown.shape == (old_mesh.n_nodes,)
        assert new.nodal_knockdown.shape == (new_mesh.n_nodes,)

    def test_default_layup_is_qi(self):
        """Default layup is QI: the QI coefficients are used unscaled."""
        _, _, emp = build_empirical_pipeline(T800, 0.03, mesh_res=TINY)
        assert emp.f_md == pytest.approx(0.5)
        assert set(emp.layup_scale.values()) == {1.0}
        r = emp.get_failure_load('compression', 'judd_wright')
        assert r.knockdown == pytest.approx(_jw('compression', 0.03), rel=1e-12)

    def test_ply_angles_reach_mesh_and_solver(self):
        """'UD' is forwarded to both mesh (all-0 plies) and solver (f_md = 0)."""
        _, mesh, emp = build_empirical_pipeline(T800, 0.03, ply_angles='UD', mesh_res=TINY)
        assert np.all(mesh.ply_angles == 0.0)
        assert emp.f_md == 0.0
        assert emp.matrix_energy_fraction == pytest.approx(0.0, abs=1e-12)
        # UD is not less sensitive than QI (IMPROVEMENT_PLAN 2.7): scale 1.
        alpha = Calibration.JUDD_WRIGHT_ALPHA_QI['compression']
        r = emp.get_failure_load('compression', 'judd_wright')
        assert r.knockdown == pytest.approx(math.exp(-alpha * 0.03), rel=1e-12)

    def test_explicit_ply_list(self):
        """An explicit all-90 layup reaches the solver: tension is amplified to
        the transverse-tension alpha (scale 6.6 / 3.9)."""
        _, mesh, emp = build_empirical_pipeline(T800, 0.02, ply_angles=[90, 90], mesh_res=TINY)
        assert emp.f_md == 1.0
        assert set(np.unique(mesh.ply_angles)) == {90.0}
        with pytest.warns(UserWarning, match="unvalidated layup amplification"):
            r = emp.get_failure_load('tension', 'judd_wright')
        alpha = Calibration.JUDD_WRIGHT_ALPHA_QI['tension'] * (6.6 / 3.9)
        assert r.knockdown == pytest.approx(math.exp(-alpha * 0.02), rel=1e-12)
        assert r.details['layup_scale'] == pytest.approx(6.6 / 3.9, rel=1e-12)

    def test_porosity_config_forwarded(self):
        """``porosity_config`` keys reach the ``PorosityField`` constructor."""
        cfg = {'distribution': 'clustered', 'cluster_location': 'surface', 'void_shape': 'penny'}
        pf, _, _ = build_empirical_pipeline(T800, 0.02, porosity_config=cfg, mesh_res=TINY)
        assert pf.distribution == 'clustered'
        assert pf.cluster_location == 'surface'

    def test_seed_argument_wins_and_config_not_mutated(self):
        """Explicit ``seed=`` overrides a seed in the config without mutating it."""
        cfg = {'distribution': 'uniform', 'seed': 1}
        pf, _, _ = build_empirical_pipeline(T800, 0.02, porosity_config=cfg, seed=99, mesh_res=TINY)
        assert pf.seed == 99
        assert cfg == {'distribution': 'uniform', 'seed': 1}

    def test_seed_from_config_when_argument_absent(self):
        """A seed carried only in ``porosity_config`` is honoured."""
        pf, _, _ = build_empirical_pipeline(T800, 0.02, porosity_config={'seed': 5}, mesh_res=TINY)
        assert pf.seed == 5

    def test_percent_input_rejected_with_hint(self):
        """Vp is a fraction; a percent-looking value fails with a hint."""
        with pytest.raises(ValueError, match="Did you pass a percent"):
            build_empirical_pipeline(T800, 3.0, mesh_res=TINY)

    def test_invalid_porosity_config_key(self):
        """Unknown field kwargs surface as the constructor's TypeError."""
        with pytest.raises(TypeError):
            build_empirical_pipeline(T800, 0.02, porosity_config={'bogus': 1}, mesh_res=TINY)


class TestSolverKwargs:
    """``solver_kwargs=`` forwards coefficient overrides to ``EmpiricalSolver``."""

    def test_judd_wright_alpha_override(self):
        """An alpha override replaces the QI default for that mode only."""
        _, _, emp = build_empirical_pipeline(
            T800, 0.03, mesh_res=TINY, solver_kwargs={'judd_wright_alpha': {'compression': 2.0}})
        assert emp.get_failure_load('compression', 'judd_wright').knockdown == pytest.approx(
            math.exp(-2.0 * 0.03), rel=1e-12)
        assert emp.get_failure_load('ilss', 'judd_wright').knockdown == pytest.approx(
            _jw('ilss', 0.03), rel=1e-12)

    def test_power_law_and_linear_overrides(self):
        """``power_law_n`` and ``linear_beta`` overrides follow their closed forms."""
        _, _, emp = build_empirical_pipeline(
            T800, 0.04, mesh_res=TINY,
            solver_kwargs={'power_law_n': {'shear': 1.5}, 'linear_beta': {'tension': 2.5}})
        assert emp.get_failure_load('shear', 'power_law').knockdown == pytest.approx(
            (1 - 0.04) ** 1.5, rel=1e-12)
        assert emp.get_failure_load('tension', 'linear').knockdown == pytest.approx(
            1 - 2.5 * 0.04, rel=1e-12)

    def test_override_is_layup_scaled(self):
        """Overrides are scaled by the layup like the defaults (all-90
        tension -> x alpha_transverse_tension / alpha_tension = 6.6 / 3.9)."""
        _, _, emp = build_empirical_pipeline(
            T800, 0.02, ply_angles=[90], mesh_res=TINY,
            solver_kwargs={'judd_wright_alpha': {'tension': 2.0, 'compression': 2.0}})
        assert emp.JUDD_WRIGHT_ALPHA['tension'] == pytest.approx(2.0 * 6.6 / 3.9)
        assert emp.JUDD_WRIGHT_ALPHA['compression'] == 2.0

    def test_none_and_empty_are_equivalent_to_defaults(self):
        """``None`` and ``{}`` both leave the default coefficients in place."""
        coefs = []
        for kw in (None, {}):
            _, _, emp = build_empirical_pipeline(T800, 0.02, mesh_res=TINY, solver_kwargs=kw)
            coefs.append((emp.JUDD_WRIGHT_ALPHA, emp.POWER_LAW_N, emp.LINEAR_BETA))
        assert coefs[0] == coefs[1]

    def test_invalid_override_propagates(self):
        """Validation in ``EmpiricalSolver`` is not swallowed by the factory."""
        with pytest.raises(ValueError, match="unknown mode keys"):
            build_empirical_pipeline(T800, 0.02, mesh_res=TINY,
                                     solver_kwargs={'judd_wright_alpha': {'peel': 1.0}})

    def test_unknown_solver_kwarg_raises_type_error(self):
        """A misspelt keyword is a TypeError, not silently ignored."""
        with pytest.raises(TypeError):
            build_empirical_pipeline(T800, 0.02, mesh_res=TINY, solver_kwargs={'judd_wright_alfa': {}})

    def test_ply_angles_cannot_be_smuggled_twice(self):
        """``ply_angles`` belongs to the factory; repeating it in solver_kwargs is an error."""
        with pytest.raises(TypeError):
            build_empirical_pipeline(T800, 0.02, mesh_res=TINY, solver_kwargs={'ply_angles': 'UD'})


class TestResolveNJobs:
    """Edge cases of ``_resolve_n_jobs`` not covered by tests/test_cli.py."""

    def test_cpu_count_unavailable_falls_back_to_one(self, monkeypatch):
        """If ``os.cpu_count()`` returns None, 'all cores' means one worker."""
        monkeypatch.setattr(pipeline.os, 'cpu_count', lambda: None)
        for n in (None, 0, -1, -8):
            assert _resolve_n_jobs(n) == 1

    def test_any_negative_means_all_cores(self, monkeypatch):
        """Every non-positive value, not just -1, resolves to the core count."""
        monkeypatch.setattr(pipeline.os, 'cpu_count', lambda: 6)
        assert _resolve_n_jobs(-3) == 6

    def test_returns_builtin_int(self):
        """numpy integers are normalised to ``int``."""
        out = _resolve_n_jobs(np.int64(3))
        assert out == 3 and type(out) is int


class TestAnalyzeOne:
    """The picklable per-(Vp, config) worker."""

    def test_output_contract(self):
        """Echoes (Vp, name) and returns the documented dict keys and objects."""
        cfg = POROSITY_CONFIGS['interface_penny']
        Vp, name, result = _analyze_one(0.02, 'any-label', cfg, 'IM7_8551_epoxy', 0.0, 3)
        assert (Vp, name) == (0.02, 'any-label')
        assert set(result) == {'config', 'mesh', 'porosity_field', 'empirical_solver', 'empirical'}
        assert result['config'] is cfg
        assert result['porosity_field'].distribution == 'interface'
        assert result['porosity_field'].seed == 3
        assert result['porosity_field'].material is MATERIALS['IM7_8551_epoxy']
        assert (result['mesh'].nx, result['mesh'].ny, result['mesh'].nz) == \
            _default_mesh_resolution(MATERIALS['IM7_8551_epoxy'].n_plies) == (30, 10, 24)

    def test_empirical_table_complete_and_closed_form(self):
        """All 5 modes x 3 built-in models; J-W values follow exp(-alpha*Vp)."""
        _, _, result = _analyze_one(0.03, 'u', POROSITY_CONFIGS['uniform_spherical'], 'T800_epoxy', -1500.0)
        emp = result['empirical']
        assert set(emp) == set(Calibration.JUDD_WRIGHT_ALPHA_QI)
        for mode, models in emp.items():
            assert set(models) == {'judd_wright', 'power_law', 'linear'}
            assert models['judd_wright'].knockdown == pytest.approx(_jw(mode, 0.03), rel=1e-12)

    def test_unknown_material_raises_key_error(self):
        """The worker resolves presets by name; validation is the caller's job."""
        with pytest.raises(KeyError):
            _analyze_one(0.02, 'u', {}, 'unobtainium', 0.0)


class TestCompareConfigurationsSerial:
    """Serial ``compare_configurations`` return values."""

    def test_default_configs_are_bundled_presets(self):
        """``configs=None`` sweeps every bundled configuration, in order."""
        results = compare_configurations(0.02)
        assert list(results) == list(POROSITY_CONFIGS)

    def test_result_fields(self):
        """Each ``ConfigResult`` carries Vp, name, config, seed and the J-W headline."""
        results = compare_configurations(0.03, configs=TWO_CONFIGS, seed=11)
        for name, r in results.items():
            assert isinstance(r, ConfigResult)
            assert r.Vp == 0.03
            assert r.config_name == name
            assert r.config is TWO_CONFIGS[name]
            assert r.seed == 11
            assert r.model == 'judd_wright'
            assert r.knockdown == pytest.approx(_jw('compression', 0.03), rel=1e-12)
            assert r.failure_stress == pytest.approx(T800.sigma_1c * r.knockdown, rel=1e-12)
            assert r.knockdown == r.empirical['compression']['judd_wright'].knockdown

    def test_zero_porosity_is_pristine(self):
        """Vp = 0 gives knockdown 1 and the pristine strength in every mode/model."""
        r = compare_configurations(0.0, configs={'u': {}})['u']
        assert r.knockdown == 1.0
        assert r.failure_stress == T800.sigma_1c
        for models in r.empirical.values():
            for fr in models.values():
                assert fr.knockdown == 1.0

    def test_empirical_results_independent_of_distribution(self):
        """Empirical path uses mean Vp, so every distribution gives the same table."""
        results = compare_configurations(0.03)
        tables = [{(m, k): v.knockdown for m, d in r.empirical.items() for k, v in d.items()}
                  for r in results.values()]
        assert all(t == tables[0] for t in tables[1:])

    def test_applied_stress_is_unused(self):
        """Changing ``applied_stress`` does not change the numbers (#132)."""
        a = compare_configurations(0.03, configs=TWO_CONFIGS, applied_stress=-1500.0)
        b = compare_configurations(0.03, configs=TWO_CONFIGS, applied_stress=123.0)
        for name in TWO_CONFIGS:
            assert a[name].failure_stress == b[name].failure_stress

    def test_other_material_changes_pristine_strength(self):
        """The material preset drives the pristine strength, not the knockdown."""
        res = compare_configurations(0.03, material_name='glass_epoxy', configs={'u': {}})['u']
        assert res.knockdown == pytest.approx(_jw('compression', 0.03), rel=1e-12)
        assert res.failure_stress == pytest.approx(MATERIALS['glass_epoxy'].sigma_1c * res.knockdown, rel=1e-12)

    def test_return_artifacts_are_the_live_objects(self):
        """Artifacts align with results by name and hold the objects that produced them."""
        results, artifacts = compare_configurations(0.02, configs=TWO_CONFIGS, return_artifacts=True)
        assert list(artifacts) == list(results) == list(TWO_CONFIGS)
        for name, art in artifacts.items():
            assert isinstance(art, ConfigArtifacts)
            assert art.field_results is None
            assert art.empirical_solver.mesh is art.mesh
            assert art.mesh.porosity_field is art.porosity_field
            assert art.porosity_field.Vp == 0.02
            assert art.porosity_field.distribution == TWO_CONFIGS[name]['distribution']
            assert art.empirical_solver.get_failure_load().knockdown == results[name].knockdown

    def test_single_config_never_builds_a_pool(self, monkeypatch):
        """One task runs inline even with n_jobs > 1 (no ProcessPoolExecutor)."""
        def _no_pool(*args, **kwargs):
            raise AssertionError("ProcessPoolExecutor should not be constructed")

        monkeypatch.setattr(pipeline.concurrent.futures, 'ProcessPoolExecutor', _no_pool)
        results = compare_configurations(0.02, configs={'u': {}}, n_jobs=4)
        assert list(results) == ['u']

    def test_n_jobs_one_never_builds_a_pool(self, monkeypatch):
        """``n_jobs=1`` stays serial for multi-config sweeps."""
        def _no_pool(*args, **kwargs):
            raise AssertionError("ProcessPoolExecutor should not be constructed")

        monkeypatch.setattr(pipeline.concurrent.futures, 'ProcessPoolExecutor', _no_pool)
        assert list(compare_configurations(0.02, configs=TWO_CONFIGS, n_jobs=1)) == list(TWO_CONFIGS)

    def test_serial_logging(self, caplog):
        """Serial runs log a per-config header, the tornado line and the rankings."""
        with caplog.at_level(logging.INFO, logger='porosity_fe_analysis'):
            compare_configurations(0.02, configs=TWO_CONFIGS)
        text = caplog.text
        for name in TWO_CONFIGS:
            assert f"Configuration: {name}" in text
            assert f"Tornado [{name}]" in text
        assert "RANKINGS" in text
        assert "POROSITY ANALYSIS: Vp = 2.0%" in text


class TestLogResultSummary:
    """Formatting branches of ``_log_result_summary``."""

    @staticmethod
    def _raw():
        _, _, raw = _analyze_one(0.02, 'u', {}, 'T800_epoxy', 0.0)
        return raw

    def test_parallel_single_line(self, caplog):
        """Parallel mode emits one 'done' line quoting both J-W knockdowns."""
        raw = self._raw()
        with caplog.at_level(logging.INFO, logger='porosity_fe_analysis'):
            _log_result_summary('cfgX', raw, is_parallel=True)
        comp = raw['empirical']['compression']['judd_wright']['knockdown']
        ilss = raw['empirical']['ilss']['judd_wright']['knockdown']
        assert f"Configuration cfgX done — compression KD (J-W) {comp:.3f}, ILSS KD (J-W) {ilss:.3f}" in caplog.text

    def test_missing_solver_degrades_gracefully(self, caplog):
        """Without an ``empirical_solver`` the tornado line explains how to get it."""
        raw = self._raw()
        del raw['empirical_solver']
        with caplog.at_level(logging.INFO, logger='porosity_fe_analysis'):
            _log_result_summary('cfgY', raw, is_parallel=False)
        assert "sensitivities unavailable" in caplog.text
        assert "return_artifacts=True" in caplog.text


class TestSweepConfigurations:
    """``sweep_configurations`` over several porosity levels (serial path)."""

    def test_unknown_material_rejected(self):
        """Material names are validated before any work, listing the presets."""
        with pytest.raises(ValueError, match="Available presets"):
            sweep_configurations([0.02], material_name='T800epoxy', configs=TWO_CONFIGS)

    def test_order_follows_input_not_sorted(self):
        """Output keys keep the caller's order (no sorting)."""
        out = sweep_configurations([0.04, 0.01, 0.02], configs={'u': {}})
        assert list(out) == [0.04, 0.01, 0.02]

    def test_keys_are_floats_and_duplicates_collapse(self):
        """Keys are coerced to float; numerically equal inputs collapse to one entry."""
        out = sweep_configurations([np.float64(0.03), 0.03, 0], configs={'u': {}})
        assert list(out) == [0.03, 0.0]
        assert all(type(k) is float for k in out)

    def test_accepts_generator(self):
        """Any iterable of fractions works, including a one-shot generator."""
        out = sweep_configurations((v / 100 for v in (1, 2)), configs={'u': {}})
        assert list(out) == [0.01, 0.02]

    def test_matches_compare_configurations(self):
        """Each level equals a standalone serial ``compare_configurations`` call."""
        out = sweep_configurations([0.01, 0.05], configs=TWO_CONFIGS, seed=4)
        for Vp, results in out.items():
            single = compare_configurations(Vp, configs=TWO_CONFIGS, seed=4)
            assert list(results) == list(single)
            for name in results:
                assert results[name].Vp == Vp
                assert results[name].seed == 4
                assert results[name].knockdown == single[name].knockdown
                assert results[name].failure_stress == single[name].failure_stress

    def test_knockdown_decreases_with_porosity(self):
        """Across levels the headline knockdown follows exp(-alpha*Vp), hence decreases."""
        levels = [0.0, 0.01, 0.03, 0.05]
        out = sweep_configurations(levels, configs={'u': {}})
        kds = [out[v]['u'].knockdown for v in levels]
        assert kds == pytest.approx([_jw('compression', v) for v in levels], rel=1e-12)
        assert all(b < a for a, b in zip(kds, kds[1:], strict=False))

    def test_return_artifacts_per_level(self):
        """With ``return_artifacts`` each level maps to a (results, artifacts) pair."""
        out = sweep_configurations([0.01, 0.02], configs=TWO_CONFIGS, return_artifacts=True)
        for Vp, pair in out.items():
            results, artifacts = pair
            assert list(results) == list(artifacts) == list(TWO_CONFIGS)
            assert all(a.porosity_field.Vp == Vp for a in artifacts.values())

    def test_one_task_list_for_all_levels(self, monkeypatch):
        """All (Vp, config) pairs go to a single ``_run_config_tasks`` call."""
        calls = []
        real = pipeline._run_config_tasks

        def spy(tasks, workers):
            calls.append((list(tasks), workers))
            return real(tasks, workers)

        monkeypatch.setattr(pipeline, '_run_config_tasks', spy)
        sweep_configurations([0.01, 0.02, 0.03], configs=TWO_CONFIGS, applied_stress=7.0, seed=2)
        assert len(calls) == 1
        tasks, workers = calls[0]
        assert workers == 1
        assert len(tasks) == 3 * len(TWO_CONFIGS)
        assert [(t[0], t[1]) for t in tasks] == [
            (v, n) for v in (0.01, 0.02, 0.03) for n in TWO_CONFIGS]
        assert all(t[3:] == ('T800_epoxy', 7.0, 2) for t in tasks)

    def test_empty_level_list(self):
        """No porosity levels -> empty result, no work."""
        assert sweep_configurations([], configs=TWO_CONFIGS) == {}



def test_empty_configs_run_nothing():
    """An explicit empty ``configs`` means no configurations, not the
    bundled five (``configs or POROSITY_CONFIGS`` used to swap them in)."""
    from porosity_fe import compare_configurations, sweep_configurations
    assert compare_configurations(0.02, configs={}) == {}
    assert sweep_configurations([0.02, 0.04], configs={}) == {0.02: {}, 0.04: {}}


# ----------------------------------------------------------------------
# The laminate of a sweep (layup and ply thickness)
# ----------------------------------------------------------------------

class TestSweepLaminate:
    def test_default_laminate_is_the_call_without_it(self):
        assert compare_configurations(0.02, configs=TWO_CONFIGS, ply_angles='QI') == \
            compare_configurations(0.02, configs=TWO_CONFIGS)

    def test_an_explicit_layup_sets_the_ply_count(self):
        angles = [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]
        results, artifacts = compare_configurations(
            0.02, configs=TWO_CONFIGS, ply_angles=angles, t_ply=0.2,
            return_artifacts=True)
        for name in TWO_CONFIGS:
            mesh = artifacts[name].mesh
            assert mesh.material.n_plies == 8 and mesh.material.t_ply == 0.2
            assert list(mesh._ply_layup) == angles
            assert mesh.nodes[:, 2].max() == pytest.approx(1.6)
            assert artifacts[name].empirical_solver.layup_scale['tension'] == 1.0
        assert results[next(iter(TWO_CONFIGS))].Vp == 0.02

    def test_the_layup_changes_the_knockdown(self):
        qi = compare_configurations(0.02, configs=TWO_CONFIGS)
        with pytest.warns(UserWarning, match="layup amplification"):
            pm45 = compare_configurations(0.02, configs=TWO_CONFIGS,
                                          ply_angles=[45, -45, -45, 45])
        name = next(iter(TWO_CONFIGS))
        kd = lambda r: r[name].empirical['tension']['judd_wright'].knockdown  # noqa: E731
        assert kd(pm45) < kd(qi)

    def test_parallel_and_sweep_match_serial(self):
        angles = (0.0, 90.0, 90.0, 0.0)
        serial = compare_configurations(0.03, configs=TWO_CONFIGS, ply_angles=angles,
                                        t_ply=0.15)
        assert compare_configurations(0.03, configs=TWO_CONFIGS, ply_angles=angles,
                                      t_ply=0.15, n_jobs=2) == serial
        swept = sweep_configurations([0.02, 0.03], configs=TWO_CONFIGS,
                                     ply_angles=angles, t_ply=0.15)
        assert swept[0.03] == serial

    def test_task_tuples_carry_the_laminate_only_when_given(self, monkeypatch):
        calls = []
        real = pipeline._run_config_tasks

        def spy(tasks, workers):
            calls.append(list(tasks))
            return real(tasks, workers)

        monkeypatch.setattr(pipeline, '_run_config_tasks', spy)
        compare_configurations(0.02, configs=TWO_CONFIGS)
        compare_configurations(0.02, configs=TWO_CONFIGS, t_ply=0.2)
        sweep_configurations([0.02], configs=TWO_CONFIGS, ply_angles='UD')
        assert all(len(t) == 6 for t in calls[0])
        assert all(t[6:] == ('QI', 0.2) for t in calls[1])
        assert all(t[6:] == ('UD', None) for t in calls[2])

    @pytest.mark.parametrize("kwargs, match", [
        ({'ply_angles': []}, "ply_angles is empty"),
        ({'t_ply': 0.0}, "positive ply thickness"),
        ({'t_ply': -0.1}, "positive ply thickness"),
        ({'t_ply': float('nan')}, "positive ply thickness"),
        ({'t_ply': True}, "positive ply thickness"),
        ({'t_ply': '0.2'}, "positive ply thickness"),
    ])
    def test_a_bad_laminate_raises_before_any_work(self, monkeypatch, kwargs, match):
        def unreachable(*args, **kwargs):
            raise AssertionError("no task should run")
        monkeypatch.setattr(pipeline, '_run_config_tasks', unreachable)
        with pytest.raises(ValueError, match=match):
            compare_configurations(0.02, configs=TWO_CONFIGS, **kwargs)
        with pytest.raises(ValueError, match=match):
            sweep_configurations([0.02], configs=TWO_CONFIGS, **kwargs)

    def test_laminate_material(self):
        preset = MATERIALS['T800_epoxy']
        assert pipeline._laminate_material(preset) is preset
        assert pipeline._laminate_material(preset, 'UD') is preset
        changed = pipeline._laminate_material(preset, [0, 90], 0.3)
        assert (changed.n_plies, changed.t_ply, changed.E11) == (2, 0.3, preset.E11)
        assert pipeline._sweep_material('T800_epoxy', [0, 90]).n_plies == 2


class TestSweepJsonLaminate:
    def test_entries_record_the_laminate_of_their_artifacts(self, tmp_path):
        results, artifacts = compare_configurations(
            0.02, configs=TWO_CONFIGS, ply_angles=[0, 90, 90, 0], t_ply=0.2,
            return_artifacts=True)
        path = tmp_path / 'sweep.json'
        save_results_to_json(results, path, artifacts=artifacts)
        doc = load_results_from_json(path)
        for name in TWO_CONFIGS:
            assert doc[name]['laminate'] == {
                'ply_angles': [0.0, 90.0, 90.0, 0.0], 'n_plies': 4, 't_ply_mm': 0.2}
        assert doc['units']['ply_angles'] == 'degrees'
        assert doc['units']['t_ply_mm'] == 'mm'

    def test_without_artifacts_the_file_is_what_it_was(self, tmp_path):
        results = compare_configurations(0.02, configs=TWO_CONFIGS)
        path = tmp_path / 'sweep.json'
        save_results_to_json(results, path)
        doc = load_results_from_json(path)
        for name in TWO_CONFIGS:
            assert set(doc[name]) == {'config', 'void_volume_fraction', 'empirical'}
        assert 'ply_angles' not in doc['units']

    def test_artifacts_without_a_mesh_record_nothing(self):
        from porosity_fe.io import _laminate_record
        assert _laminate_record(None) is None
        assert _laminate_record(object()) is None
