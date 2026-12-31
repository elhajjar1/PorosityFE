#!/usr/bin/env python3
"""Tests for porosity_fe.cli.

Split out of the monolithic tests/test_porosity_fe.py for issue #124.
"""


import numpy as np
import pytest
import os
import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import json

from porosity_fe_analysis import (POROSITY_CONFIGS, compare_configurations, load_results_from_json,
                                   JSON_SCHEMA_VERSION, FORMAT_EMPIRICAL_SWEEP)

import porosity_fe_analysis
from porosity_fe import Calibration


# Tiny single-config dict keeps the argparse-driver tests fast (#58).
_TINY_CONFIGS = {'uniform_spherical': {'distribution': 'uniform',
                                       'void_shape': 'spherical'}}


class TestValidateCLISmoke:
    """Smoke tests for the validate_porosity CLI entry point (#12)."""

    def test_help_exits_zero(self):
        from validate_porosity_cli import main
        with pytest.raises(SystemExit) as exc:
            main(['--help'])
        assert exc.value.code == 0

    def test_version_fallback_uses_package_version(self, monkeypatch):
        """Without installed metadata the CLI reports
        ``porosity_fe.__version__`` rather than its own literal."""
        import importlib.metadata as ilm

        import porosity_fe
        from validate_porosity_cli import _resolve_version

        def _missing(_name):
            raise ilm.PackageNotFoundError("porosity-fe")

        monkeypatch.setattr(ilm, "version", _missing)
        monkeypatch.setattr(porosity_fe, "__version__", "9.9.9-test")
        assert _resolve_version() == "9.9.9-test"


# A schema-valid dataset whose (fiber, matrix) maps to the
# AS4_3501_6_epoxy preset, so the whole validate pipeline (load ->
# predict -> MAE -> report) runs end to end against a single tiny file.
_MIN_VALID_DATASET = {
    "reference": "Synthetic (2026). Minimal dataset for validate-CLI coverage.",
    "material": {
        "fiber": "AS4 fabric",
        "matrix": "3501-6 epoxy",
        "fiber_volume_fraction": 0.55,
        "n_plies": 16,
        "ply_angles": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "layup_name": "woven (0)16",
    },
    "baseline_porosity_pct": 0.3,
    "properties": {
        "ilss": {
            "test_standard": "ASTM D2344",
            "void_content_pct": [0.3, 1.0, 2.0, 3.0],
            "normalized_values": [1.000, 0.930, 0.850, 0.770],
            "digitization_method": "tabulated",
        }
    },
}


def _write_min_datasets(dest: Path, *, include_invalid: bool = False) -> Path:
    """Write a minimal datasets directory for the validate CLI."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "synthetic_valid.json").write_text(
        json.dumps(_MIN_VALID_DATASET), encoding="utf-8")
    if include_invalid:
        # Fails schema validation (reference too short, no material/
        # properties) so the pipeline records a dataset-level error the CLI
        # must count and survive rather than crash on.
        (dest / "synthetic_invalid.json").write_text(
            json.dumps({"reference": "x"}), encoding="utf-8")
    return dest


class TestValidatePorosityCLIRun:
    """End-to-end exercise of ``validate_porosity_cli.main``.

    Previously only ``main(['--help'])`` was covered; the real run path
    (dataset load -> report generation -> summary) had no test, leaving the
    shipped standalone executable at ~24% coverage.
    """

    def test_run_writes_reports(self, tmp_path):
        from validate_porosity_cli import main
        ds = _write_min_datasets(tmp_path / "ds")
        out = tmp_path / "out"
        rc = main(['--datasets', str(ds), '--output-dir', str(out), '--quiet'])
        assert rc == 0
        assert (out / "validation_master_report.png").exists()
        assert (out / "validation_detail_report.md").exists()

    def test_run_non_quiet_prints_summary(self, tmp_path, capsys):
        from validate_porosity_cli import main
        ds = _write_min_datasets(tmp_path / "ds")
        out = tmp_path / "out"
        rc = main(['--datasets', str(ds), '--output-dir', str(out)])
        assert rc == 0
        printed = capsys.readouterr().out
        assert "Report:" in printed
        assert "Datasets processed:" in printed
        assert "Overall MAE" in printed
        assert "Toughness MAE" not in printed     # no toughness dataset

    def test_toughness_is_summarized_apart(self, tmp_path, capsys):
        """A toughness dataset gets its own summary lines and report
        section; the overall (strength) MAE stays that of the strength
        dataset alone."""
        from validate_porosity_cli import main
        ds = _write_min_datasets(tmp_path / "ds")
        (ds / "synthetic_toughness.json").write_text(json.dumps({
            "reference": "Synthetic (2026). Toughness dataset for the CLI.",
            "material": {"fiber": "T700", "matrix": "EPON 828 epoxy"},
            "baseline_porosity_pct": 0.5,
            "properties": {"G_Ic": {
                "void_content_pct": [0.5, 2.5], "normalized_values": [1.0, 0.8],
                "stage": "initiation", "precrack": "insert"}},
        }), encoding="utf-8")
        out = tmp_path / "out"
        assert main(['--datasets', str(ds), '--output-dir', str(out)]) == 0
        printed = capsys.readouterr().out
        assert "2 succeeded, 0 failed" in printed
        assert "(n=1 paper-property entries)" in printed.split("Interlaminar")[0]
        tail = printed.split("Interlaminar toughness")[1]
        assert "Toughness MAE (property-weighted)" in tail
        assert "(n=1 paper-property entries)" in tail
        report = (out / "validation_detail_report.md").read_text(encoding="utf-8")
        # One point: the baseline point is left out of the count.
        assert "| synthetic_toughness | G_Ic | initiation | insert | 1 |" in report

    def test_missing_datasets_dir_returns_2(self, tmp_path, capsys):
        from validate_porosity_cli import main
        missing = tmp_path / "does_not_exist"
        rc = main(['--datasets', str(missing),
                   '--output-dir', str(tmp_path / "out")])
        assert rc == 2
        assert "not found" in capsys.readouterr().err.lower()

    def test_failed_dataset_is_counted_not_fatal(self, tmp_path, capsys):
        from validate_porosity_cli import main
        ds = _write_min_datasets(tmp_path / "ds", include_invalid=True)
        out = tmp_path / "out"
        rc = main(['--datasets', str(ds), '--output-dir', str(out)])
        # A single bad dataset must not sink the whole run.
        assert rc == 0
        assert "1 succeeded, 1 failed" in capsys.readouterr().out

    def test_failed_property_is_reported(self, tmp_path, capsys):
        """A property whose prediction fails is left out of the MAE; the
        summary says so instead of reporting a clean run."""
        from validate_porosity_cli import main
        ds = tmp_path / "ds"
        ds.mkdir()
        bad = json.loads(json.dumps(_MIN_VALID_DATASET))
        bad["properties"]["ilss"]["normalized_values"] = [1.0]
        (ds / "mismatch.json").write_text(json.dumps(bad), encoding="utf-8")
        rc = main(['--datasets', str(ds), '--output-dir', str(tmp_path / "out")])
        out = capsys.readouterr().out
        assert rc == 0
        assert "[ERROR] mismatch / ilss: 4 void contents for 1 values." in out
        assert "Property entries failed: 1 (left out of the MAE)" in out

    def test_debug_writes_log(self, tmp_path):
        from validate_porosity_cli import main
        ds = _write_min_datasets(tmp_path / "ds")
        out = tmp_path / "out"
        # --debug attaches a DEBUG file handler to the root logger; snapshot
        # and restore it so the handler/level can't leak into later tests.
        root = logging.getLogger()
        saved_handlers = root.handlers[:]
        saved_level = root.level
        try:
            rc = main(['--datasets', str(ds), '--output-dir', str(out),
                       '--quiet', '--debug'])
            assert rc == 0
            logs = list(out.glob("validate_porosity_*.log"))
            assert len(logs) == 1
            assert logs[0].stat().st_size > 0
        finally:
            for h in root.handlers[:]:
                if h not in saved_handlers:
                    root.removeHandler(h)
                    h.close()
            root.setLevel(saved_level)


class TestValidatePorosityCLIHelpers:
    """Unit coverage for the version / bundled-path resolution helpers."""

    def test_resolve_version_returns_nonempty_string(self):
        from validate_porosity_cli import _resolve_version
        v = _resolve_version()
        assert isinstance(v, str) and v

    def test_resolve_bundled_dirs_source(self):
        from validate_porosity_cli import (_resolve_bundled_datasets_dir,
                                            _resolve_bundled_schema_dir)
        assert _resolve_bundled_datasets_dir().endswith(
            os.path.join('validation', 'datasets'))
        assert _resolve_bundled_schema_dir().endswith(
            os.path.join('validation', 'schemas'))

    def test_resolve_bundled_dirs_frozen(self, tmp_path, monkeypatch):
        import validate_porosity_cli as vc
        monkeypatch.setattr(vc.sys, 'frozen', True, raising=False)
        monkeypatch.setattr(vc.sys, '_MEIPASS', str(tmp_path), raising=False)
        assert vc._resolve_bundled_datasets_dir() == os.path.join(
            str(tmp_path), 'validation', 'datasets')
        assert vc._resolve_bundled_schema_dir() == os.path.join(
            str(tmp_path), 'validation', 'schemas')

    def test_ensure_validation_imports_frozen_prepends_meipass(
            self, tmp_path, monkeypatch):
        import sys as _sys
        import validate_porosity_cli as vc
        # Mutate a throwaway copy of sys.path so monkeypatch restores it.
        monkeypatch.setattr(_sys, 'path', list(_sys.path))
        monkeypatch.setattr(vc.sys, 'frozen', True, raising=False)
        monkeypatch.setattr(vc.sys, '_MEIPASS', str(tmp_path), raising=False)
        vc._ensure_validation_imports()
        assert _sys.path[0] == str(tmp_path)


def _extract_knockdowns(results: dict) -> dict:
    """Flatten the per-config knockdown numbers for equality checks.

    Picks the numerical scalars the parallel/serial paths must agree on,
    skipping the embedded ``mesh`` / ``porosity_field`` / ``empirical_solver``
    objects (those are different instances per call by construction).
    """
    flat = {}
    for name, r in results.items():
        emp = r['empirical']
        for mode in ('compression', 'tension', 'shear', 'ilss'):
            for model in ('judd_wright', 'power_law', 'linear'):
                key = (name, mode, model)
                flat[key] = emp[mode][model]['knockdown']
    return flat


def _crashing_worker(*args, **kwargs):
    """Module-level stand-in for ``_analyze_one`` used by the parallel
    exception-propagation test (#154).

    Has to live at module scope so ``ProcessPoolExecutor`` can pickle it
    by qualified name when ``compare_configurations`` submits tasks.
    """
    raise RuntimeError("Worker crash")


class TestParallelSweep:
    """Parallel ``compare_configurations`` path (#52)."""

    def test_parallel_matches_serial(self):
        """n_jobs>1 must produce numerically identical results to n_jobs=1.

        The pipeline is deterministic linear algebra (no RNG), so the
        parallel path is expected to be bit-identical, not merely close.
        We assert ``assert_allclose`` with a tight tolerance to allow for
        BLAS reorder noise on multi-threaded platforms.
        """
        configs = {
            'uniform_spherical': POROSITY_CONFIGS['uniform_spherical'],
            'clustered_midplane': POROSITY_CONFIGS['clustered_midplane'],
        }
        serial = compare_configurations(
            0.03, configs=configs, n_jobs=1)
        parallel = compare_configurations(
            0.03, configs=configs, n_jobs=2)

        # Same config-name set, in the same order (deterministic assembly).
        assert list(serial.keys()) == list(parallel.keys())

        s_flat = _extract_knockdowns(serial)
        p_flat = _extract_knockdowns(parallel)
        assert set(s_flat) == set(p_flat)
        for k in s_flat:
            np.testing.assert_allclose(
                p_flat[k], s_flat[k], rtol=1e-10, atol=0.0,
                err_msg=f"Knockdown drift between serial and parallel for {k}")

    def test_resolve_n_jobs_normalises_zero_and_negative(self):
        """0/-1/None all mean "use all cores"."""
        from porosity_fe_analysis import _resolve_n_jobs
        cores = os.cpu_count() or 1
        assert _resolve_n_jobs(None) == cores
        assert _resolve_n_jobs(0) == cores
        assert _resolve_n_jobs(-1) == cores
        assert _resolve_n_jobs(1) == 1
        assert _resolve_n_jobs(4) == 4

    def test_analyze_one_returns_picklable_dict(self):
        """The (Vp, name) -> result tuple must round-trip through pickle.

        Guards the ProcessPoolExecutor contract: if a future refactor
        adds an un-picklable member (lambda, open file handle) the
        parallel path silently degrades to a cryptic worker error. This
        test catches it at the helper level.
        """
        import pickle
        from porosity_fe_analysis import _analyze_one
        Vp, name, result = _analyze_one(
            0.02, 'uniform_spherical',
            POROSITY_CONFIGS['uniform_spherical'],
            'T800_epoxy', -1500.0, None)
        assert Vp == 0.02
        assert name == 'uniform_spherical'
        # Round-trip the whole result dict (mesh + porosity_field +
        # empirical_solver + emp_results all included).
        round_tripped = pickle.loads(pickle.dumps(result))
        assert (round_tripped['empirical']['compression']['judd_wright']
                ['knockdown']
                == result['empirical']['compression']['judd_wright']
                ['knockdown'])

    def test_single_config_does_not_spawn_pool(self):
        """One task should run inline even when n_jobs>1 to avoid
        ProcessPoolExecutor's fork overhead. We can't observe the pool
        directly without monkeypatching, but we can assert the result
        matches the serial path."""
        configs = {'uniform_spherical': POROSITY_CONFIGS['uniform_spherical']}
        serial = compare_configurations(0.03, configs=configs, n_jobs=1)
        also_serial = compare_configurations(0.03, configs=configs, n_jobs=4)
        s_flat = _extract_knockdowns(serial)
        p_flat = _extract_knockdowns(also_serial)
        for k in s_flat:
            assert p_flat[k] == s_flat[k]

    def test_parallel_worker_exception_propagates(self, monkeypatch):
        """A worker exception must re-raise in the parent, not be
        silently swallowed (#154).

        ``compare_configurations`` collects parallel results via
        ``future.result()`` inside an ``as_completed`` loop; that call
        re-raises whatever the worker raised. We pin that contract by
        monkeypatching ``_analyze_one`` on the pipeline module to raise
        ``RuntimeError`` unconditionally. On Linux the
        ``ProcessPoolExecutor`` default start method is fork, so the
        child inherits the patched module attribute and the exception
        crosses the process boundary as expected.
        """
        from porosity_fe import pipeline as _pipeline

        monkeypatch.setattr(_pipeline, "_analyze_one", _crashing_worker)

        # Two configs so we actually take the parallel branch
        # (``len(tasks) > 1`` and ``workers > 1``).
        configs = {
            'uniform_spherical': POROSITY_CONFIGS['uniform_spherical'],
            'clustered_midplane': POROSITY_CONFIGS['clustered_midplane'],
        }
        with pytest.raises(RuntimeError, match="Worker crash"):
            compare_configurations(0.03, configs=configs, n_jobs=2)

    def test_parallel_results_assembled_by_config_name(self):
        """Result-dict key order must match caller-supplied config insertion
        order, never worker completion order (#154).

        ``as_completed`` yields futures in completion order, which is
        non-deterministic, so the assembly loop has to re-iterate the
        original ``configs`` mapping. We run the sweep 10 times with
        distinctive names to make any worker-completion-order leak
        obvious; even a single iteration with reversed keys would fail.
        """
        configs = {
            'cfg_alpha': POROSITY_CONFIGS['uniform_spherical'],
            'cfg_beta': POROSITY_CONFIGS['clustered_midplane'],
        }
        expected_order = list(configs.keys())
        for _ in range(10):
            results = compare_configurations(
                0.03, configs=configs, n_jobs=2)
            assert list(results.keys()) == expected_order


class TestCLIMain:
    """Argparse-driven entry point (issue #58)."""

    def test_help_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--help'])
        assert exc.value.code == 0
        assert 'porosity-analyze' in capsys.readouterr().out

    def test_version_flag(self, capsys):
        """--version prints '<prog> <__version__>' and exits 0 (issue #80)."""
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--version'])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert 'porosity-analyze' in out
        assert porosity_fe_analysis.__version__ in out

    def test_list_materials(self, capsys):
        assert porosity_fe_analysis.main(['--list-materials']) == 0
        out = capsys.readouterr().out
        assert 'T800_epoxy' in out

    def test_unknown_material_errors(self):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', 'unobtainium'])
        assert exc.value.code == 2

    def test_out_of_range_vp_errors(self):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--vp', '1.5'])
        assert exc.value.code == 2

    def test_single_vp_writes_roundtrippable_json(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--material', 'T800_epoxy',
            '--vp', '0.03',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        out_file = tmp_path / 'porosity_analysis_results_3pct.json'
        assert out_file.exists()
        data = load_results_from_json(str(out_file))
        assert data['schema_version'] == JSON_SCHEMA_VERSION
        assert data['format'] == FORMAT_EMPIRICAL_SWEEP
        assert 'uniform_spherical' in data

    def test_seed_is_recorded_in_provenance(self, tmp_path, monkeypatch):
        # Regression for #79: --seed must reach provenance, not be dropped.
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.03',
            '--seed', '12345',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        out_file = tmp_path / 'porosity_analysis_results_3pct.json'
        payload = json.loads(out_file.read_text(encoding='utf-8'))
        assert payload['provenance']['seed'] == 12345

    def test_default_cwd_when_no_output_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.chdir(tmp_path)
        rc = porosity_fe_analysis.main(['--vp', '0.02', '--quiet'])
        assert rc == 0
        assert (tmp_path / 'porosity_analysis_results_2pct.json').exists()

    def test_non_integer_vp_label_no_collision(self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.025',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        assert (tmp_path / 'porosity_analysis_results_2p5pct.json').exists()

    def test_levels_sharing_a_label_are_refused(self, tmp_path, monkeypatch, capsys):
        """Review finding: 0.03 and 0.0300004 both wrote ..._3pct.json, the
        second silently overwriting the first."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--vp', '0.03', '0.0300004',
                                       '--output-dir', str(tmp_path), '--quiet'])
        assert exc.value.code == 2
        assert "would write the same output files" in capsys.readouterr().err
        assert not list(tmp_path.glob('*.json'))
        # Repeating one level is not a collision.
        assert porosity_fe_analysis.main(['--vp', '0.02', '0.02', '--output-dir',
                                          str(tmp_path), '--quiet']) == 0

    def test_quiet_silences_progress_banner(
            self, tmp_path, monkeypatch, capsys):
        """Regression for #78: --quiet must suppress the analysis banner,
        per-configuration lines, and trailing summary -- not just the
        final 6-line trailer."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        captured = capsys.readouterr()
        # Banner / per-config / mesh / trailer strings must all be gone.
        assert 'POROSITY ANALYSIS' not in captured.out
        assert 'Configuration:' not in captured.out
        assert 'Mesh generated' not in captured.out
        assert 'RANKINGS' not in captured.out
        assert 'COMPLETE ANALYSIS FINISHED' not in captured.out
        assert 'Saved:' not in captured.out

    def test_default_emits_progress(self, tmp_path, monkeypatch, capsys):
        """Without --quiet, the analysis banner and progress should still
        appear so we don't break the interactive UX."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path),
        ])
        assert rc == 0
        captured = capsys.readouterr()
        assert 'POROSITY ANALYSIS' in captured.out
        assert 'COMPLETE ANALYSIS FINISHED' in captured.out

    def test_quiet_and_verbose_are_mutually_exclusive(self, tmp_path):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main([
                '--vp', '0.02',
                '--output-dir', str(tmp_path),
                '--quiet', '--verbose',
            ])
        assert exc.value.code == 2

    def test_jobs_cli_flag_passed_through(self, tmp_path, monkeypatch):
        """``--jobs N`` from the CLI must thread into compare_configurations
        as ``n_jobs=N`` (#52). We monkeypatch the function with a recording
        shim instead of spinning up real workers — the actual parallel
        sweep is exercised by ``TestParallelSweep`` above."""
        seen = {}
        original = porosity_fe_analysis.compare_configurations

        def _spy(*args, **kwargs):
            seen['n_jobs'] = kwargs.get('n_jobs')
            return original(*args, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis,
                            'compare_configurations', _spy)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path),
            '--quiet',
            '--jobs', '2',
        ])
        assert rc == 0
        assert seen.get('n_jobs') == 2

    def test_jobs_default_is_serial(self, tmp_path, monkeypatch):
        """Default ``--jobs`` (omitted) must resolve to ``n_jobs=1`` so
        the legacy deterministic behaviour is preserved for unsuspecting
        callers and CI."""
        seen = {}
        original = porosity_fe_analysis.compare_configurations

        def _spy(*args, **kwargs):
            seen['n_jobs'] = kwargs.get('n_jobs')
            return original(*args, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis,
                            'compare_configurations', _spy)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        assert seen.get('n_jobs') == 1

    # #127: --vp / --vp-pct unit reconciliation -------------------------

    def test_vp_pct_alias_converts_to_fraction(self, tmp_path, monkeypatch):
        """`--vp-pct 2` must run as if `--vp 0.02` were passed."""
        seen = []
        original = porosity_fe_analysis.compare_configurations

        def _spy(*args, **kwargs):
            # First positional arg of compare_configurations is the Vp.
            Vp = args[0] if args else kwargs.get('void_volume_fraction')
            seen.append(float(Vp))
            return original(*args, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis,
                            'compare_configurations', _spy)
        rc = porosity_fe_analysis.main([
            '--vp-pct', '2',
            '--output-dir', str(tmp_path),
            '--quiet',
        ])
        assert rc == 0
        assert seen == [pytest.approx(0.02, rel=1e-12)]

    def test_vp_pct_and_vp_mutually_exclusive(self, tmp_path, capsys):
        """Passing both --vp and --vp-pct must error out cleanly."""
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main([
                '--vp', '0.02', '--vp-pct', '2',
                '--output-dir', str(tmp_path),
            ])
        # argparse exits 2 for invalid usage.
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert 'not allowed with' in err

    def test_vp_percentage_typo_gets_helpful_hint(self, tmp_path, capsys):
        """`--vp 3` (looks like a percentage) must suggest both fixes."""
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main([
                '--vp', '3',
                '--output-dir', str(tmp_path),
            ])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        # Both alternatives surfaced — user gets to pick.
        assert '--vp 0.0300' in err
        assert '--vp-pct 3' in err

    # #147: pin the two uncovered error-handling branches in cli.main so
    # future refactors can't silently drop the user-facing hints.

    def test_cli_main_vp_out_of_range_with_percentage_hint(
            self, tmp_path, capsys):
        """`--vp 5` is in the 1-100 "looks like a percentage" band, so the
        error must include BOTH the fraction-form suggestion (`--vp 0.0500`)
        and the percent-alias suggestion (`--vp-pct 5`). Regression for the
        hint added in #127/#137 — covers cli.py lines ~270-275."""
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main([
                '--vp', '5',
                '--output-dir', str(tmp_path),
            ])
        # argparse.error() exits with code 2 for invalid usage.
        assert exc.value.code == 2
        err = capsys.readouterr().err
        # Both alternatives must be surfaced so the user can pick.
        assert '--vp 0.0500' in err
        assert '--vp-pct 5' in err

    def test_cli_main_output_dir_permission_error(
            self, tmp_path, monkeypatch, capsys):
        """If output-directory creation raises OSError (e.g. permission
        denied or an invalid path), the CLI must surface the failure on
        stderr and return exit code 2 rather than crashing with a
        traceback. Covers cli.py lines ~284-287."""
        def _raise_permission_error(*args, **kwargs):
            raise PermissionError("denied")

        # The CLI now uses ``Path.mkdir`` (issue #113 modernisation), so
        # patch the directory-creation primitive on the Path class so the
        # call inside main() picks up the raising stub.
        from pathlib import Path as _Path
        monkeypatch.setattr(
            _Path, 'mkdir',
            _raise_permission_error,
        )
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path / 'nope'),
            '--quiet',
        ])
        assert rc == 2
        err = capsys.readouterr().err
        # Error message should mention the underlying failure so the user
        # knows what went wrong.
        assert 'denied' in err.lower() or 'permission' in err.lower()

    # --plots rendering path + solver-failure exit codes -----------------

    def test_plots_flag_writes_all_figures(self, tmp_path, monkeypatch):
        """``--plots`` must render the per-config figures, the per-Vp model
        comparison, and the cross-Vp knockdown curves. Covers the cli.py
        --plots branch and, transitively, viz.plot_model_comparison /
        plot_knockdown_curves (both previously uncovered)."""
        import matplotlib.pyplot as plt

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        open_before = set(plt.get_fignums())
        rc = porosity_fe_analysis.main([
            '--vp', '0.02',
            '--output-dir', str(tmp_path),
            '--plots',
            '--quiet',
        ])
        assert rc == 0
        # Every saved figure is closed (IMPROVEMENT_PLAN 4.5).
        assert set(plt.get_fignums()) == open_before
        for fname in (
            'porosity_profile_uniform_spherical_2pct.png',
            'porosity_mesh_3d_uniform_spherical_2pct.png',
            'porosity_mesh_detail_uniform_spherical_2pct.png',
            'porosity_damage_uniform_spherical_2pct.png',
            'porosity_comparison_2pct.png',
            'porosity_knockdown_curves.png',
        ):
            assert (tmp_path / fname).exists(), f"missing {fname}"

    def test_compare_value_error_returns_2(self, tmp_path, monkeypatch, capsys):
        """A ``ValueError`` from the sweep is surfaced as a bad-input exit
        (return code 2)."""
        def _bad_input(*args, **kwargs):
            raise ValueError("bad Vp")

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis,
                            'compare_configurations', _bad_input)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--quiet'])
        assert rc == 2
        assert 'bad input' in capsys.readouterr().err.lower()

    def test_compare_solver_failure_returns_3(self, tmp_path, monkeypatch,
                                              capsys):
        """Any other exception from the sweep is surfaced as a solver
        failure (return code 3)."""
        def _crash(*args, **kwargs):
            raise RuntimeError("singular stiffness matrix")

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis,
                            'compare_configurations', _crash)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--quiet'])
        assert rc == 3
        assert 'solver failure' in capsys.readouterr().err.lower()


class TestSweepAcrossPorosityLevels:
    """IMPROVEMENT_PLAN 4.6: one pool for every (Vp, config) pair."""

    def test_sweep_matches_per_vp_calls(self):
        from porosity_fe import sweep_configurations
        swept = sweep_configurations([0.02, 0.04], configs=_TINY_CONFIGS, n_jobs=2)
        assert list(swept) == [0.02, 0.04]
        for Vp, results in swept.items():
            single = compare_configurations(Vp, configs=_TINY_CONFIGS)
            s_flat, w_flat = _extract_knockdowns(single), _extract_knockdowns(results)
            assert set(s_flat) == set(w_flat)
            for k in s_flat:
                np.testing.assert_allclose(w_flat[k], s_flat[k], rtol=1e-10, atol=0.0)

    def test_sweep_returns_artifacts_and_collapses_duplicates(self):
        from porosity_fe import sweep_configurations
        swept = sweep_configurations([0.03, 0.03], configs=_TINY_CONFIGS,
                                     return_artifacts=True)
        assert list(swept) == [0.03]
        results, artifacts = swept[0.03]
        assert set(results) == set(artifacts) == set(_TINY_CONFIGS)

    def test_cli_uses_one_sweep_for_several_levels(self, tmp_path, monkeypatch):
        from porosity_fe import pipeline
        calls = []
        real = pipeline.sweep_configurations

        def spy(vps, **kwargs):
            calls.append((list(vps), kwargs.get('n_jobs')))
            return real(vps, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        # The CLI resolves it through the compatibility shim, like
        # compare_configurations, so patch it there.
        monkeypatch.setattr(porosity_fe_analysis, 'sweep_configurations', spy,
                            raising=False)
        monkeypatch.setattr('porosity_fe.cli.sweep_configurations', spy)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '0.04', '--output-dir', str(tmp_path),
            '--quiet', '--jobs', '2'])
        assert rc == 0
        assert calls == [([0.02, 0.04], 2)]
        assert len(list(tmp_path.glob('porosity_analysis_results_*.json'))) == 2


class TestCLIOutputExitCodes:
    """IMPROVEMENT_PLAN 4.6: output failures honor the 0/2/3 contract."""

    def _run(self, tmp_path, monkeypatch, exc):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        monkeypatch.setattr(porosity_fe_analysis, 'save_results_to_json', boom)
        return porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--quiet'])

    def test_unwritable_output_exits_2(self, tmp_path, monkeypatch, capsys):
        assert self._run(tmp_path, monkeypatch, PermissionError("denied")) == 2
        assert "cannot write output" in capsys.readouterr().err

    def test_other_output_failure_exits_3(self, tmp_path, monkeypatch, capsys):
        assert self._run(tmp_path, monkeypatch, RuntimeError("broken")) == 3
        assert "writing output" in capsys.readouterr().err


class TestCLIUncertainty:
    """IMPROVEMENT_PLAN 3.4: ``porosity-analyze --uq``."""

    def test_uq_writes_one_file_per_level(self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '0.03', '--output-dir', str(tmp_path), '--quiet',
            '--uq', '--uq-samples', '20', '--seed', '1'])
        assert rc == 0
        files = sorted(tmp_path.glob('porosity_uq_*.json'))
        assert len(files) == 2
        data = load_results_from_json(files[0])
        assert data['format'] == 'porosity-fe.uq'
        assert set(data['uq']) == {'compression', 'tension', 'shear', 'ilss',
                                   'transverse_tension'}
        # The scatter between the published studies unless the user gives one.
        assert {m: u['coef_cov'] for m, u in data['uq'].items()} == \
            Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV
        assert {u['coef_cov_source'] for u in data['uq'].values()} == {'studies'}

    def test_a_scatter_of_your_own(self, tmp_path, monkeypatch, capsys):
        """A number replaces the scatter between the studies, gives a narrower
        band about the same middle, and the line printed says which was used."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        bands, printed = [], []
        for out, extra in (('studies', []), ('own', ['--uq-coef-cov', '0.10'])):
            assert porosity_fe_analysis.main([
                '--vp', '0.03', '--output-dir', str(tmp_path / out),
                '--uq', '--uq-samples', '200', *extra]) == 0
            printed.append(capsys.readouterr().out)
            bands.append(load_results_from_json(
                tmp_path / out / 'porosity_uq_3pct.json')['uq'])
        assert 'scatter of the coefficient: between the published studies' in printed[0]
        assert 'scatter of the coefficient: 0.1, as given' in printed[1]
        for mode, wide in bands[0].items():
            own = bands[1][mode]
            assert own['coef_cov'] == 0.10 and 'coef_cov_source' not in own
            a, b = wide['knockdown']['percentiles'], own['knockdown']['percentiles']
            assert a['p5'] < b['p5'] and a['p95'] > b['p95']
            assert a['p50'] == pytest.approx(b['p50'], rel=0.01)

    def test_uq_without_seed_is_reproducible(self, tmp_path, monkeypatch):
        """Review finding: without --seed the bands changed on every run,
        while the help said the seed changed nothing."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        runs = []
        for out in ('a', 'b'):
            rc = porosity_fe_analysis.main([
                '--vp', '0.03', '--output-dir', str(tmp_path / out), '--quiet',
                '--uq', '--uq-samples', '20'])
            assert rc == 0
            runs.append(load_results_from_json(tmp_path / out / 'porosity_uq_3pct.json'))
        assert runs[0]['provenance']['seed'] == 0
        assert runs[0]['uq'] == runs[1]['uq']

    def test_bad_sample_count_exits_2(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--quiet',
            '--uq', '--uq-samples', '0'])
        assert rc == 2
        assert '--uq-samples' in capsys.readouterr().err

    @pytest.mark.parametrize('argv, message', [
        (['--uq-samples', '50'], '--uq-samples needs --uq.'),
        (['--uq-coef-cov', '0.1'], '--uq-coef-cov needs --uq.'),
        (['--uq-vp-cov', '0', '--uq-strength-cov', '0.1'],
         '--uq-vp-cov, --uq-strength-cov need --uq.')])
    def test_options_need_uq(self, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--vp', '0.03', '--output-dir', str(tmp_path), *argv])
        assert exc.value.code == 2 and message in capsys.readouterr().err


class TestAppliedStressIsInert:
    """IMPROVEMENT_PLAN 4.7: --applied-stress warns that it does nothing."""

    def _run(self, tmp_path, monkeypatch, capsys, extra):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        rc = porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), '--quiet'] + extra)
        assert rc == 0
        out = capsys.readouterr()
        return out.out + out.err

    def test_explicit_value_warns(self, tmp_path, monkeypatch, capsys):
        assert "has no effect" in self._run(tmp_path, monkeypatch, capsys,
                                            ['--applied-stress', '-900'])

    def test_default_is_silent(self, tmp_path, monkeypatch, capsys):
        assert "has no effect" not in self._run(tmp_path, monkeypatch, capsys, [])


# ----------------------------------------------------------------------
# Delamination screening (delamination plan, phase 5.3)
# ----------------------------------------------------------------------

_SPEC = ['--delamination', 'strip:0:20:30', '--delam-loading', 'tension']
_TOUGH = ['--toughness', '0.212', '0.774', '2.1']


@pytest.fixture
def small_material(monkeypatch):
    """A 4-ply T800 preset, so the screening's production mesh is 30 x 10 x 4."""
    import dataclasses

    from porosity_fe.materials import MATERIALS
    monkeypatch.setitem(MATERIALS, 'T800_4ply',
                        dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=4))
    monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
    return 'T800_4ply'


def _strict_json(path):
    def refuse(token):
        raise ValueError(token)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=refuse)


class TestDelaminationScreening:
    def test_writes_the_fracture_json(self, small_material, tmp_path):
        import jsonschema
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet',
                                        *_SPEC, *_TOUGH])
        assert rc == 0
        doc = _strict_json(tmp_path / 'porosity_delamination_3pct.json')
        schema_path = Path(__file__).resolve().parent.parent / 'validation' / \
            'schemas' / 'porosity_results_schema.json'
        jsonschema.validate(instance=doc,
                            schema=json.loads(schema_path.read_text(encoding='utf-8')))
        assert doc['format'] == 'porosity-fe.fe-fields'
        frac = doc['fracture']
        assert frac['fracture_load_factor'] > 0.0 and frac['n_front_nodes'] > 0
        assert frac['toughness_uncalibrated'] is True
        parts = doc['knockdown_decomposition']
        assert parts['loading'] == 'tension'
        assert parts['knockdown_total'] < parts['knockdown_porosity_only'] < 1.0
        # The empirical output is still written.
        assert (tmp_path / 'porosity_analysis_results_3pct.json').exists()

    def test_reports_a_line_per_level(self, small_material, tmp_path, capsys):
        rc = porosity_fe_analysis.main(['--material', small_material,
                                        '--vp', '0.01', '0.03',
                                        '--output-dir', str(tmp_path), *_SPEC])
        assert rc == 0
        out = capsys.readouterr().out
        assert out.count('Delamination screening (FE)') == 2
        assert 'lambda_c = n/a (no toughness)' in out
        # The solver's own progress lines are held back without --verbose.
        assert 'Free-DOF stiffness' not in out
        for label in ('1pct', '3pct'):
            doc = _strict_json(tmp_path / f'porosity_delamination_{label}.json')
            assert doc['fracture']['fracture_load_factor'] is None
            assert doc['fracture']['toughness_uncalibrated'] is None

    def test_default_run_is_unchanged(self, small_material, tmp_path, capsys):
        """Without --delamination nothing new is written or printed, and the
        empirical JSON is the same as with it."""
        plain, screened = tmp_path / 'plain', tmp_path / 'screened'
        assert porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                          '--output-dir', str(plain)]) == 0
        out = capsys.readouterr().out
        assert 'Delamination' not in out
        assert sorted(p.name for p in plain.iterdir()) == [
            'porosity_analysis_results_3pct.json']
        assert porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                          '--output-dir', str(screened), '--quiet',
                                          *_SPEC]) == 0

        def body(path):
            doc = _strict_json(path)
            doc.pop('provenance')
            return doc

        name = 'porosity_analysis_results_3pct.json'
        assert body(plain / name) == body(screened / name)

    def test_toughness_law_options(self, small_material, tmp_path):
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet',
                                        *_SPEC, *_TOUGH, '--toughness-b', '5', '12'])
        assert rc == 0
        frac = _strict_json(tmp_path / 'porosity_delamination_3pct.json')['fracture']
        assert frac['toughness_uncalibrated'] is False
        assert 'b_I = 5' in frac['toughness_knockdown']
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet',
                                        *_SPEC, *_TOUGH, '--toughness-knockdown', 'none'])
        assert rc == 0
        frac = _strict_json(tmp_path / 'porosity_delamination_3pct.json')['fracture']
        assert frac['toughness_knockdown'].startswith('none')

    def test_porosity_degradation_option(self, small_material, tmp_path, monkeypatch, capsys):
        """``--porosity-degradation`` reaches the FE solve and the knockdown
        split, and is recorded in the JSON; it is 'long_voids' by default."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            **_TINY_CONFIGS, 'uniform_penny': {'distribution': 'uniform',
                                               'void_shape': 'penny'}})
        docs, lines = {}, {}
        for mapping in (None, 'isotropic', 'directional', 'diluted', 'long_voids'):
            out_dir = tmp_path / str(mapping)
            argv = ['--material', small_material, '--vp', '0.03',
                    '--output-dir', str(out_dir), *_SPEC, '--delam-config', 'uniform_penny']
            assert porosity_fe_analysis.main(
                argv + ([] if mapping is None else ['--porosity-degradation', mapping])) == 0
            lines[mapping] = capsys.readouterr().out
            docs[mapping] = _strict_json(out_dir / 'porosity_delamination_3pct.json')
        for mapping, doc in docs.items():
            assert doc['solver']['porosity_degradation'] == (mapping or 'long_voids')
            parts = doc['knockdown_decomposition']
            assert parts['knockdown_total'] == doc['failure']['knockdown_factor']
        for block in ('failure', 'knockdown_decomposition', 'fracture'):
            assert docs[None][block] == docs['long_voids'][block]
        iso, d = docs['isotropic'], docs['directional']
        # Flat voids in the ply plane leave the in-plane tension stiffness
        # less degraded with the directional mapping, in every solve.
        assert d['failure']['knockdown_factor'] > iso['failure']['knockdown_factor']
        assert d['knockdown_decomposition']['knockdown_porosity_only'] > \
            iso['knockdown_decomposition']['knockdown_porosity_only']
        assert d['knockdown_decomposition']['knockdown_delamination_only'] == pytest.approx(
            iso['knockdown_decomposition']['knockdown_delamination_only'], rel=1e-12)
        # Voids that thicken the plies cost every modulus.
        diluted = docs['diluted']
        assert diluted['failure']['knockdown_factor'] < iso['failure']['knockdown_factor'] - 0.02
        assert 'porosity degradation isotropic' in lines['isotropic']
        assert 'uncalibrated' not in lines['isotropic'].split('porosity degradation isotropic')[1][:20]
        assert 'porosity degradation directional (uncalibrated)' in lines['directional']
        assert 'porosity degradation' not in lines[None] + lines['long_voids']
        assert 'porosity degradation diluted' in lines['diluted']

    @pytest.mark.parametrize("argv, message", [
        (['--toughness', '0.2', '0.7', '2.0'], '--toughness need --delamination'),
        (['--delam-loading', 'shear'], '--delam-loading need --delamination'),
        (['--porosity-degradation', 'directional'],
         '--porosity-degradation needs --delamination, --fe, --material-cards, '
                 '--buckling, --fe-uq, --envelope or --progressive'),
        (['--delamination', 'strip:1:0:10', '--porosity-degradation', 'radial'],
         "invalid choice: 'radial'"),
        (['--delamination', 'circle:1:2:3'], 'unknown planform'),
        (['--delamination', 'strip:1.5:0:10'], 'must be an integer'),
        (['--delamination', 'strip:1:0'], 'takes 3 numbers'),
        (['--delamination', 'ellipse:1:25:10:0:4'], 'half_size must be positive'),
        (['--delamination', 'strip:1:a:10'], 'must be numbers'),
        (['--delamination', 'strip:1:0:10', '--toughness', '0.2', '0.7'],
         'G_IC G_IIC BK_ETA'),
        (['--delamination', 'strip:1:0:10', '--toughness', '0.2', '0.7', '-2'],
         'positive and finite'),
        (['--delamination', 'strip:1:0:10', '--toughness-b', '5', '12',
          '--toughness-knockdown', 'none'], 'cannot be combined'),
    ])
    def test_usage_errors(self, small_material, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                       '--output-dir', str(tmp_path), *argv])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err
        assert not list(tmp_path.glob('porosity_delamination_*'))

    @pytest.mark.parametrize("argv, message", [
        (['--delam-growth', '3'], '--delam-growth need --delamination'),
        (['--delamination', 'strip:1:0:10', '--paris', '0.05', '5'],
         '--paris need --delam-growth'),
        (['--delamination', 'strip:1:0:10', '--fatigue-peak', '0.5'],
         '--fatigue-peak need --delam-growth'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '0'], 'number of steps'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '2', '--fatigue-peak', '0.5'],
         '--fatigue-peak needs --paris'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '2', '--paris', '0.05',
          '--fatigue-peak', '0.5'], 'C M [THRESHOLD]'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '2', '--paris', '0.05', '5'],
         '--paris needs --fatigue-peak'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '2', '--paris', '0.05', '5',
          '--fatigue-peak', '1.2'], 'between 0 and 1'),
        (['--delamination', 'strip:1:0:10', '--delam-growth', '2', '--paris', '-1', '5',
          '--fatigue-peak', '0.5'], 'ParisLaw.C'),
    ])
    def test_growth_usage_errors(self, small_material, tmp_path, capsys, argv, message):
        self.test_usage_errors(small_material, tmp_path, capsys, argv, message)

    def test_growth_block(self, small_material, tmp_path, capsys):
        import jsonschema
        schema = json.loads((Path(__file__).resolve().parent.parent / 'validation' /
                             'schemas' / 'porosity_results_schema.json').read_text(
                                 encoding='utf-8'))
        base = ['--material', small_material, '--vp', '0.03', *_SPEC, *_TOUGH,
                '--delam-growth', '3']
        assert porosity_fe_analysis.main([*base, '--output-dir', str(tmp_path / 'qs')]) == 0
        out = capsys.readouterr().out
        doc = _strict_json(tmp_path / 'qs' / 'porosity_delamination_3pct.json')
        jsonschema.validate(instance=doc, schema=schema)
        block = doc['delamination_growth']
        assert block['kind'] == 'quasi-static' and block['n_steps'] == 3
        assert block['load_factors'][0] == pytest.approx(
            doc['fracture']['fracture_load_factor'])
        assert block['toughness_uncalibrated'] is True
        assert f"growth: 3 steps, {block['released_area_mm2'][-1]:.4g} mm^2" in out

        assert porosity_fe_analysis.main([*base, '--output-dir', str(tmp_path / 'fat'),
                                          '--paris', '0.05', '5', '--fatigue-peak',
                                          '0.6']) == 0
        out = capsys.readouterr().out
        fat = _strict_json(tmp_path / 'fat' / 'porosity_delamination_3pct.json')
        jsonschema.validate(instance=fat, schema=schema)
        block = fat['delamination_growth']
        assert block['kind'] == 'fatigue' and block['paris']['m'] == 5.0
        # The peak is 0.6 of the static critical load: lambda_c = 1 / 0.6.
        assert block['load_factors'][0] == pytest.approx(1.0 / 0.6, rel=1e-9)
        assert block['applied_strain'] == pytest.approx(
            0.6 * fat['fracture']['fracture_load_factor'] * 0.01, rel=1e-9)
        assert block['cycles'][0] == 0.0 and block['cycles'][-1] > 0.0
        assert 'fatigue growth (da/dN = C (G_max / G_c)^m' in out
        # The screening itself is the same with or without growth.
        for key in ('fracture', 'knockdown_decomposition', 'failure'):
            assert fat[key] == doc[key]

    def test_growth_needs_toughness(self, small_material, tmp_path, capsys):
        base = ['--material', small_material, '--vp', '0.03', '--quiet',
                '--output-dir', str(tmp_path), *_SPEC, '--delam-growth', '2']
        assert porosity_fe_analysis.main(base) == 2
        assert 'needs the interlaminar toughness' in capsys.readouterr().err
        assert porosity_fe_analysis.main([*base, '--paris', '0.05', '5',
                                          '--fatigue-peak', '0.5']) == 2
        assert 'has none (no toughness data' in capsys.readouterr().err

    def test_bad_input_exits_2(self, small_material, tmp_path, capsys):
        """A delamination at an interface the laminate does not have."""
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet',
                                        '--delamination', 'strip:5:20:30'])
        assert rc == 2
        assert 'delamination screening' in capsys.readouterr().err
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet',
                                        *_SPEC, '--delam-config', 'nope'])
        assert rc == 2

    def test_parse_delamination(self):
        from porosity_fe.cli import _parse_delamination
        d = _parse_delamination('ellipse:11:25:10:12:8')
        assert (d.shape, d.interface, d.center, d.half_size) == \
            ('ellipse', 11, (25.0, 10.0), (6.0, 4.0))
        d = _parse_delamination(' Rectangle : 2 : 5 : 5 : 4 : 2 ')
        assert (d.shape, d.half_size) == ('rectangle', (2.0, 1.0))
        d = _parse_delamination('strip:0:0:12.5')
        assert (d.shape, d.x_start, d.x_end) == ('strip', 0.0, 12.5)


# ----------------------------------------------------------------------
# Exit paths and small branches of porosity-analyze (issue #219)
# ----------------------------------------------------------------------

class _Viz:
    """A visualizer whose knockdown-curve plot raises; every other plot is a
    no-op."""

    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        return lambda *args, **kwargs: None

    def plot_knockdown_curves(self, *args, **kwargs):
        raise self.exc


class TestCLIExitPaths:
    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(['--output-dir', str(tmp_path), '--quiet', *argv])

    @pytest.mark.parametrize('exc, rc, message', [
        (ValueError('bad'), 2, 'bad input'), (RuntimeError('boom'), 3, 'solver failure')])
    def test_parallel_sweep_failure(self, tmp_path, monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr(porosity_fe_analysis, 'sweep_configurations', boom, raising=False)
        monkeypatch.setattr('porosity_fe.cli.sweep_configurations', boom)
        assert self._main(tmp_path, monkeypatch, '--vp', '0.02', '0.04', '--jobs', '2') == rc
        assert message in capsys.readouterr().err
        assert not list(tmp_path.glob('porosity_analysis_results_*.json'))

    @pytest.mark.parametrize('exc, rc, message', [
        (OSError('disk'), 2, 'uncertainty propagation for Vp=0.02: disk'),
        (RuntimeError('boom'), 3, 'uncertainty propagation for Vp=0.02 failed')])
    def test_uq_failure(self, tmp_path, monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_uq', boom)
        assert self._main(tmp_path, monkeypatch, '--vp', '0.02', '--uq') == rc
        assert message in capsys.readouterr().err

    @pytest.mark.parametrize('exc, rc, message', [
        (PermissionError('denied'), 2, 'cannot write knockdown curves'),
        (RuntimeError('boom'), 3, 'plotting knockdown curves failed')])
    def test_plot_failure(self, tmp_path, monkeypatch, capsys, exc, rc, message):
        monkeypatch.setattr(porosity_fe_analysis, 'FEVisualizer', _Viz(exc))
        assert self._main(tmp_path, monkeypatch, '--vp', '0.02', '--plots') == rc
        assert message in capsys.readouterr().err

    def test_delamination_unexpected_failure_exits_3(self, small_material, tmp_path,
                                                     monkeypatch, capsys):
        def boom(*args, **kwargs):
            raise RuntimeError('boom')
        monkeypatch.setattr('porosity_fe.cli._delamination_screening', boom)
        rc = porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                        '--output-dir', str(tmp_path), '--quiet', *_SPEC])
        assert rc == 3
        assert 'delamination screening for Vp=0.03 failed: boom' in capsys.readouterr().err

    def test_verbose_keeps_the_solver_messages(self, small_material, tmp_path, monkeypatch):
        """--verbose passes ``quiet_solver=False``: the logger level is left
        as it is during the screening (WARNING is forced only without it)."""
        from porosity_fe import cli
        seen = []

        def spy(options, material, configs, Vp, out_path):
            seen.append(cli.logger.getEffectiveLevel())
            return 'screened'
        monkeypatch.setattr(cli, '_delamination_screening', spy)
        for flag in ('--verbose', None):
            argv = ['--material', small_material, '--vp', '0.03',
                    '--output-dir', str(tmp_path), *_SPEC]
            assert porosity_fe_analysis.main(argv + ([flag] if flag else [])) == 0
        assert seen == [logging.DEBUG, logging.WARNING]

    def test_default_porosity_levels(self, tmp_path, monkeypatch):
        from porosity_fe.cli import DEFAULT_POROSITY_LEVELS
        assert self._main(tmp_path, monkeypatch) == 0
        assert len(list(tmp_path.glob('porosity_analysis_results_*.json'))) == \
            len(DEFAULT_POROSITY_LEVELS)

    def test_negative_vp_has_no_percent_hint(self, capsys):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--vp', '-0.1'])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert 'out of range' in err and 'looks like a percentage' not in err

    def test_resolve_via_shim_without_the_shim(self, monkeypatch):
        import sys

        from porosity_fe.cli import _resolve_via_shim
        sentinel = object()
        monkeypatch.delitem(sys.modules, 'porosity_fe_analysis')
        assert _resolve_via_shim('compare_configurations', sentinel) is sentinel


# ----------------------------------------------------------------------
# Laminate, configuration, FE and allowable-porosity options
# ----------------------------------------------------------------------

_LAYUP = ['--layup', '[0/90]s']


def _results_schema():
    path = Path(__file__).resolve().parent.parent / 'validation' / 'schemas' / \
        'porosity_results_schema.json'
    return json.loads(path.read_text(encoding='utf-8'))


class TestLaminateOptions:
    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), '--quiet', *argv])

    def test_layup_and_ply_thickness_reach_the_sweep(self, tmp_path, monkeypatch):
        seen = {}
        original = porosity_fe_analysis.compare_configurations

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'compare_configurations', spy)
        assert self._main(tmp_path, monkeypatch, '--layup', '[45/-45]s',
                          '--t-ply', '0.2') == 0
        assert seen['ply_angles'] == [45.0, -45.0, -45.0, 45.0]
        assert seen['t_ply'] == 0.2
        doc = _strict_json(tmp_path / 'porosity_analysis_results_2pct.json')
        assert doc['uniform_spherical']['laminate'] == {
            'ply_angles': [45.0, -45.0, -45.0, 45.0], 'n_plies': 4, 't_ply_mm': 0.2}
        assert doc['units']['ply_angles'] == 'degrees'
        assert doc['units']['t_ply_mm'] == 'mm'
        # [+-45] in tension is amplified over the QI knockdown.
        assert self._main(tmp_path / 'qi', monkeypatch) == 0
        qi = _strict_json(tmp_path / 'qi' / 'porosity_analysis_results_2pct.json')
        tension = lambda d: d['uniform_spherical']['empirical']['tension'][  # noqa: E731
            'judd_wright']['knockdown']
        assert tension(doc) < tension(qi)

    def test_a_default_run_passes_no_laminate_and_records_the_preset(
            self, tmp_path, monkeypatch):
        """The sweep is called exactly as before; the JSON now says which
        laminate it analysed."""
        seen = {}
        original = porosity_fe_analysis.compare_configurations

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(porosity_fe_analysis, 'compare_configurations', spy)
        assert self._main(tmp_path, monkeypatch) == 0
        assert 'ply_angles' not in seen and 't_ply' not in seen
        from porosity_fe import MATERIALS
        preset = MATERIALS['T800_epoxy']
        lam = _strict_json(tmp_path / 'porosity_analysis_results_2pct.json')[
            'uniform_spherical']['laminate']
        assert lam['n_plies'] == preset.n_plies and lam['t_ply_mm'] == preset.t_ply
        assert lam['ply_angles'][:8] == [0.0, 90.0, 45.0, -45.0, -45.0, 45.0, 90.0, 0.0]
        assert len(lam['ply_angles']) == preset.n_plies

    def test_sentinel_layups(self, tmp_path, monkeypatch):
        assert self._main(tmp_path, monkeypatch, '--layup', 'ud') == 0
        lam = _strict_json(tmp_path / 'porosity_analysis_results_2pct.json')[
            'uniform_spherical']['laminate']
        assert set(lam['ply_angles']) == {0.0}

    def test_the_parallel_sweep_takes_the_laminate(self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '0.03', '--jobs', '2', '--output-dir', str(tmp_path),
            '--quiet', *_LAYUP])
        assert rc == 0
        for label in ('2pct', '3pct'):
            lam = _strict_json(tmp_path / f'porosity_analysis_results_{label}.json')[
                'uniform_spherical']['laminate']
            assert lam['ply_angles'] == [0.0, 90.0, 90.0, 0.0]

    def test_summary_names_the_laminate(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        assert porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), *_LAYUP]) == 0
        assert 'Laminate: 4 plies of 0.183 mm, layup [0/90]s' in capsys.readouterr().out
        assert porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path)]) == 0
        assert 'Laminate:' not in capsys.readouterr().out

    @pytest.mark.parametrize("argv, message", [
        (['--layup', '[0/x]'], 'x'),
        (['--layup', ''], 'empty'),
        (['--t-ply', '0'], 't_ply must be a positive ply thickness'),
        (['--t-ply', '-0.1'], 't_ply must be a positive ply thickness'),
        (['--t-ply', 'nan'], 't_ply must be a positive ply thickness'),
    ])
    def test_bad_laminate_is_a_usage_error(self, tmp_path, monkeypatch, capsys,
                                           argv, message):
        with pytest.raises(SystemExit) as exc:
            self._main(tmp_path, monkeypatch, *argv)
        assert exc.value.code == 2
        assert message in capsys.readouterr().err
        assert not list(tmp_path.glob('*.json'))

    def test_parse_layup_option(self):
        from porosity_fe.cli import _parse_layup_option
        assert _parse_layup_option(None) == 'QI'
        assert _parse_layup_option(' qi ') == 'QI'
        assert _parse_layup_option('UD') == 'UD'
        assert _parse_layup_option('[0_2/±45]s') == [
            0.0, 0.0, 45.0, -45.0, -45.0, 45.0, 0.0, 0.0]

    def test_uq_uses_the_laminate(self, tmp_path, monkeypatch):
        assert self._main(tmp_path / 'qi', monkeypatch, '--uq', '--uq-samples', '20') == 0
        assert self._main(tmp_path / 'pm45', monkeypatch, '--uq', '--uq-samples', '20',
                          '--layup', '[45/-45]s') == 0
        p50 = lambda name: load_results_from_json(  # noqa: E731
            tmp_path / name / 'porosity_uq_2pct.json')['uq']['tension'][
                'knockdown']['percentiles']['p50']
        assert p50('pm45') < p50('qi')

    def test_delamination_screening_uses_the_laminate(self, small_material, tmp_path):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--quiet', *_SPEC, '--layup', '[0/90/90/0/0/90/90/0]'])
        assert rc == 0
        doc = _strict_json(tmp_path / 'porosity_delamination_3pct.json')
        assert doc['stress_global']['n_elements'] == 30 * 10 * 8      # the layup's 8 plies


class TestConfigsOption:
    def test_a_subset_in_the_order_given(self, tmp_path):
        rc = porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--quiet',
            '--configs', 'interface_penny', 'uniform_spherical', 'interface_penny'])
        assert rc == 0
        doc = _strict_json(tmp_path / 'porosity_analysis_results_2pct.json')
        names = [k for k in doc if k not in ('schema_version', 'format',
                                             'provenance', 'units')]
        assert names == ['interface_penny', 'uniform_spherical']

    def test_an_unknown_name_is_a_usage_error(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--vp', '0.02', '--output-dir', str(tmp_path),
                                       '--configs', 'uniform_spherical', 'bubbles'])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "Unknown --configs 'bubbles'" in err and 'interface_penny' in err


class TestVoidAspectOption:
    @staticmethod
    def _run(tmp_path, *extra):
        return porosity_fe_analysis.main(['--vp', '0.03', '--output-dir', str(tmp_path),
                                          '--quiet', *extra])

    def test_reaches_the_fe_solve(self, small_material, tmp_path, monkeypatch):
        """Every configuration without a shape of its own takes it; the JSON records it."""
        import jsonschema
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_flat': {'distribution': 'uniform', 'void_shape': 'flat'},
            'clustered_midplane': {'distribution': 'clustered'},
            'interface_penny': {'distribution': 'interface', 'void_shape': 'penny'}})
        docs = {}
        for ratio in (None, '3', '1.5', '20'):
            out = tmp_path / str(ratio)
            extra = [] if ratio is None else ['--void-aspect', ratio]
            assert self._run(out, '--material', small_material, '--fe', 'shear', *extra) == 0
            docs[ratio] = {name: _strict_json(out / f'porosity_fe_shear_{name}_3pct.json')
                           for name in ('uniform_flat', 'clustered_midplane', 'interface_penny')}
        jsonschema.validate(instance=docs['1.5']['clustered_midplane'], schema=_results_schema())
        for name in ('uniform_flat', 'clustered_midplane'):
            kept = [docs[r][name]['failure']['knockdown_factor'] for r in ('1.5', '3', '20')]
            assert kept[0] < kept[1] < kept[2]      # flatter voids cost less in the plane
            assert docs[None][name]['failure'] == docs['3'][name]['failure']
            assert docs['1.5'][name]['solver']['void_shape_radii'] == [10.0, 1.5, 1.0]
            assert docs['20'][name]['solver']['void_shape_radii'] == [20.0, 20.0, 1.0]
        assert 'void_shape_radii' not in docs[None]['clustered_midplane']['solver']
        penny = [docs[r]['interface_penny'] for r in ('1.5', None)]
        assert penny[0]['failure'] == penny[1]['failure']
        assert penny[0]['solver'] == penny[1]['solver']

    def test_reaches_the_material_cards(self, tmp_path):
        assert self._run(tmp_path, '--configs', 'uniform_flat', '--material-cards', 'abaqus',
                         '--void-aspect', '2') == 0
        text = (tmp_path / 'porosity_cards_uniform_flat_3pct.inp').read_text(encoding='utf-8')
        from porosity_fe import MATERIALS, material_cards
        expected = material_cards(MATERIALS['T800_epoxy'], 0.03, void_shape=(10, 2, 1))
        assert [ln for ln in text.splitlines() if not ln.startswith('**')] == \
            [ln for ln in expected.splitlines() if not ln.startswith('**')]

    @pytest.mark.parametrize('extra, words', [
        ((), 'acts on the FE path'),
        (('--fe', 'shear', '--configs', 'interface_penny'), 'names another void shape'),
        (('--delamination', 'strip:1:15:35', '--delam-config', 'interface_penny'),
         "the delamination screening runs on 'interface_penny', which names another void shape"),
        (('--delamination', 'strip:1:15:35', '--configs', 'interface_penny', 'uniform_flat',
          '--delam-config', 'interface_penny'), 'choose another --delam-config')])
    def test_refused_where_it_cannot_act(self, extra, words, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            self._run(tmp_path, '--void-aspect', '2', *extra)
        assert exc.value.code == 2 and words in ' '.join(capsys.readouterr().err.split())

    def test_acts_on_the_screened_configuration(self, small_material, tmp_path, monkeypatch):
        """The screening's own configuration counts, and an analysis of the others
        gives the option something to act on."""
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_flat': {'distribution': 'uniform', 'void_shape': 'flat'},
            'interface_penny': {'distribution': 'interface', 'void_shape': 'penny'}})
        common = ('--material', small_material, '--void-aspect', '2',
                  '--delamination', 'strip:1:15:35')
        assert self._run(tmp_path / 'own', *common) == 0
        doc = _strict_json(tmp_path / 'own' / 'porosity_delamination_3pct.json')
        assert doc['solver']['void_shape_radii'] == [10.0, 2.0, 1.0]
        assert self._run(tmp_path / 'both', *common, '--delam-config', 'interface_penny',
                         '--fe', 'shear') == 0
        shapes = {name: _strict_json(tmp_path / 'both' / f'porosity_{name}_3pct.json')
                  ['solver']['void_shape_radii']
                  for name in ('fe_shear_uniform_flat', 'delamination')}
        assert shapes == {'fe_shear_uniform_flat': [10.0, 2.0, 1.0],
                          'delamination': [3.0, 3.0, 0.3]}

    @pytest.mark.parametrize('ratio', ['0', '-1', 'nan', 'inf'])
    def test_bad_ratios(self, ratio, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            self._run(tmp_path, '--fe', 'shear', f'--void-aspect={ratio}')
        assert exc.value.code == 2 and 'finite ratio > 0' in capsys.readouterr().err


class TestFESolveOption:
    def test_one_fe_json_per_configuration(self, small_material, tmp_path, capsys):
        import jsonschema
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--fe', 'tension'])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'FE solve (tension): Vp = 3.00%' in out
        assert 'tension, uniform_spherical: stiffness knockdown 0.96' in out
        assert 'effective modulus' in out and 'first-ply-failure load factor' in out
        assert 'Free-DOF stiffness' not in out       # the solver's own lines
        doc = _strict_json(tmp_path / 'porosity_fe_tension_uniform_spherical_3pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        assert doc['format'] == 'porosity-fe.fe-fields'
        assert doc['stress_global']['n_elements'] == 30 * 10 * 4
        assert 0.9 < doc['failure']['knockdown_factor'] < 1.0
        assert doc['solver']['porosity_degradation'] == 'long_voids'

    @pytest.mark.parametrize("loading", ['ilss', 'flexure_3pt', 'flexure_4pt'])
    def test_the_specimen_modes_solve_their_specimen(self, small_material, tmp_path,
                                                     capsys, loading):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--fe', loading])
        assert rc == 0
        assert f'{loading}, uniform_spherical: stiffness knockdown' in capsys.readouterr().out
        doc = _strict_json(tmp_path / f'porosity_fe_{loading}_uniform_spherical_3pct.json')
        assert doc['stress_global']['n_elements'] != 30 * 10 * 4      # not the coupon
        assert ('short_beam' in doc) == (loading == 'ilss')
        if loading == 'ilss':
            import jsonschema
            jsonschema.validate(doc, _results_schema())
            beam = doc['short_beam']
            assert beam['span_mm'] == pytest.approx(4 * beam['thickness_mm'])
            assert beam['interior_apparent_strength_MPa'] == pytest.approx(
                0.75 * beam['interior_first_ply_failure_load_N']
                / (beam['width_mm'] * beam['thickness_mm']))

    def test_layup_and_degradation_reach_the_solve(self, small_material, tmp_path,
                                                   monkeypatch, capsys):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_penny': {'distribution': 'uniform', 'void_shape': 'penny'}})
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--fe', 'tension',
            '--layup', '[0/90/90/0/0/90/90/0]', '--porosity-degradation', 'directional'])
        assert rc == 0
        assert 'porosity degradation directional (uncalibrated)' in capsys.readouterr().out
        doc = _strict_json(tmp_path / 'porosity_fe_tension_uniform_penny_3pct.json')
        assert doc['stress_global']['n_elements'] == 30 * 10 * 8
        assert doc['solver']['porosity_degradation'] == 'directional'

    def test_verbose_keeps_the_solver_messages(self, small_material, tmp_path, capsys):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--fe', 'tension', '--verbose'])
        assert rc == 0
        assert 'Free-DOF stiffness' in capsys.readouterr().out

    @pytest.mark.parametrize('exc, rc, message', [
        (ValueError('bad mesh'), 2, 'FE solve for Vp=0.03, uniform_spherical: bad mesh'),
        (RuntimeError('boom'), 3, 'FE solve for Vp=0.03, uniform_spherical failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, small_material, tmp_path,
                                                  monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_fe', boom)
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--quiet', '--fe', 'shear']) == rc
        assert message in capsys.readouterr().err

    def test_usage_errors(self, small_material, tmp_path, capsys):
        for argv, message in (
                (['--fe', 'dcb'], "invalid choice: 'dcb'"),
                (['--porosity-degradation', 'directional'],
                 '--porosity-degradation needs --delamination, --fe, --material-cards, '
                 '--buckling, --fe-uq, --envelope or --progressive')):
            with pytest.raises(SystemExit) as exc:
                porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                           '--output-dir', str(tmp_path), *argv])
            assert exc.value.code == 2
            assert message in capsys.readouterr().err

    def test_without_the_flag_no_fe_file_is_written(self, small_material, tmp_path):
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(tmp_path), '--quiet']) == 0
        assert not list(tmp_path.glob('porosity_fe_*'))


class TestStrengthDegradationOption:
    """``--strength-degradation``: the rule of the FE ply strengths."""

    def _fe(self, small_material, out_dir, *extra):
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03',
            '--output-dir', str(out_dir), '--fe', 'compression', *extra]) == 0
        return _strict_json(out_dir / 'porosity_fe_compression_uniform_spherical_3pct.json')

    def test_reaches_the_fe_solve_and_the_json(self, small_material, tmp_path, capsys):
        import jsonschema
        default = self._fe(small_material, tmp_path / 'default')
        line_default = capsys.readouterr().out
        named = self._fe(small_material, tmp_path / 'named',
                         '--strength-degradation', 'empirical')
        capsys.readouterr()
        rule = self._fe(small_material, tmp_path / 'rule',
                        '--strength-degradation', 'stiffness')
        line_rule = capsys.readouterr().out
        jsonschema.validate(instance=rule, schema=_results_schema())
        assert default['solver']['strength_degradation'] == 'empirical'
        assert rule['solver']['strength_degradation'] == 'stiffness'
        assert named['solver'] == default['solver'] and named['failure'] == default['failure']
        assert 'strength rule' not in line_default
        assert '; strength rule stiffness' in line_rule
        # Only the strength results move.
        assert rule['failure']['knockdown_factor'] == default['failure']['knockdown_factor']
        assert rule['stress_global'] == default['stress_global']
        assert rule['failure']['max_failure_index'] < default['failure']['max_failure_index']
        assert rule['failure']['first_ply_failure_load_factor'] > \
            default['failure']['first_ply_failure_load_factor']

    def test_reaches_the_delamination_screening(self, small_material, tmp_path):
        docs = {}
        for rule in (None, 'stiffness'):
            out_dir = tmp_path / str(rule)
            assert porosity_fe_analysis.main(
                ['--material', small_material, '--vp', '0.03', '--output-dir', str(out_dir),
                 '--quiet', *_SPEC]
                + ([] if rule is None else ['--strength-degradation', rule])) == 0
            docs[rule] = _strict_json(out_dir / 'porosity_delamination_3pct.json')
        assert docs[None]['solver']['strength_degradation'] == 'empirical'
        assert docs['stiffness']['solver']['strength_degradation'] == 'stiffness'
        assert docs['stiffness']['knockdown_decomposition'] == \
            docs[None]['knockdown_decomposition']
        assert docs['stiffness']['fracture'] == docs[None]['fracture']
        assert docs['stiffness']['failure']['max_failure_index'] < \
            docs[None]['failure']['max_failure_index']

    def test_reaches_the_fe_uncertainty_study(self, small_material, tmp_path):
        import jsonschema
        blocks = {}
        for rule in (None, 'stiffness'):
            out_dir = tmp_path / str(rule)
            assert porosity_fe_analysis.main(
                ['--material', small_material, '--vp', '0.03', '--output-dir', str(out_dir),
                 '--quiet', '--fe-uq', 'tension', '--fe-uq-samples', '2',
                 '--porosity-cov', '0.6', '--correlation-length', '5', '--seed', '4']
                + ([] if rule is None else ['--strength-degradation', rule])) == 0
            doc = _strict_json(out_dir / 'porosity_fe_uq_tension_uniform_spherical_3pct.json')
            jsonschema.validate(instance=doc, schema=_results_schema())
            blocks[rule] = doc['fe_uq']
        assert blocks[None]['strength_degradation'] == 'empirical'
        assert blocks['stiffness']['strength_degradation'] == 'stiffness'
        assert blocks['stiffness']['statistics']['knockdown'] == \
            blocks[None]['statistics']['knockdown']
        assert blocks['stiffness']['nominal']['first_ply_failure_load_factor'] > \
            blocks[None]['nominal']['first_ply_failure_load_factor']

    def test_reaches_the_material_cards(self, tmp_path, monkeypatch):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        texts = {}
        for rule in (None, 'stiffness'):
            out_dir = tmp_path / str(rule)
            assert porosity_fe_analysis.main(
                ['--vp', '0.04', '--output-dir', str(out_dir), '--quiet',
                 '--material-cards', 'abaqus']
                + ([] if rule is None else ['--strength-degradation', rule])) == 0
            texts[rule] = (out_dir / 'porosity_cards_uniform_spherical_4pct.inp').read_text(
                encoding='utf-8')
        from porosity_fe import MATERIALS, material_cards
        assert 'calibrated Judd-Wright law' in ' '.join(texts[None].split())
        assert 'not calibrated' in ' '.join(texts['stiffness'].split())
        expected = material_cards(MATERIALS['T800_epoxy'], 0.04, 'abaqus',
                                  void_shape='spherical', strength_degradation='stiffness')
        fail = [ln for ln in expected.splitlines() if not ln.startswith('**')]
        assert fail == [ln for ln in texts['stiffness'].splitlines()
                        if not ln.startswith('**')]

    def test_reaches_the_buckling_file(self, small_material, tmp_path):
        """The failure block of the buckling file is by the rule of the run, as the
        FE file's; the buckling load does not depend on it."""
        load = {}
        for rule in ('empirical', 'stiffness'):
            assert porosity_fe_analysis.main([
                '--material', small_material, '--vp', '0.03', '--output-dir',
                str(tmp_path / rule), '--quiet', '--fe', 'compression', '--buckling',
                'compression', '--strength-degradation', rule]) == 0
            fe, buckling = (_strict_json(tmp_path / rule / f'porosity_{kind}_compression_'
                                                           f'uniform_spherical_3pct.json')
                            for kind in ('fe', 'buckling'))
            assert buckling['solver']['strength_degradation'] == rule
            assert buckling['failure'] == fe['failure']
            load[rule] = buckling['buckling']['load_factors']
        assert load['empirical'] == pytest.approx(load['stiffness'], rel=1e-9)

    def test_usage_errors(self, small_material, tmp_path, capsys):
        for argv, message in (
                (['--strength-degradation', 'empirical'],
                 '--strength-degradation needs --fe, --fe-uq, --delamination, '
                 '--material-cards, --envelope or --progressive.'),
                (['--strength-degradation', 'empirical', '--buckling', 'compression'],
                 '--strength-degradation needs --fe, --fe-uq, --delamination, '
                 '--material-cards, --envelope or --progressive.'),
                (['--fe', 'tension', '--strength-degradation', 'sqrt'],
                 "invalid choice: 'sqrt'")):
            with pytest.raises(SystemExit) as exc:
                porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                           '--output-dir', str(tmp_path), *argv])
            assert exc.value.code == 2
            assert message in capsys.readouterr().err


class TestFECriterionOption:
    """``--fe-criterion``: the FE failure criterion."""

    def _doc(self, small_material, out_dir, *extra):
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(out_dir),
            '--fe', 'compression', *extra]) == 0
        return _strict_json(out_dir / 'porosity_fe_compression_uniform_spherical_3pct.json')

    def test_reaches_the_fe_solve(self, small_material, tmp_path, capsys):
        import jsonschema
        default = self._doc(small_material, tmp_path / 'default')
        assert 'criterion' not in capsys.readouterr().out
        larc = self._doc(small_material, tmp_path / 'larc', '--fe-criterion', 'larc04',
                         '--strength-degradation', 'empirical')
        assert ', criterion larc04, max failure index' in capsys.readouterr().out
        jsonschema.validate(instance=larc, schema=_results_schema())
        assert default['failure']['criterion'] == 'tsai_wu'
        assert larc['failure']['criterion'] == 'larc04'
        assert larc['stress_global'] == default['stress_global']

    def test_reaches_the_uncertainty_study(self, small_material, tmp_path):
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--quiet', '--fe-uq', 'compression', '--fe-uq-samples', '2', '--porosity-cov',
            '0.4', '--correlation-length', '5', '--seed', '1',
            '--fe-criterion', 'hashin']) == 0
        doc = _strict_json(tmp_path / 'porosity_fe_uq_compression_uniform_spherical_3pct.json')
        assert doc['fe_uq']['failure_criterion'] == 'hashin'

    def test_usage_errors(self, small_material, tmp_path, capsys):
        for argv, message in (
                (['--fe-criterion', 'larc04'], '--fe-criterion needs --fe or --fe-uq'),
                (['--fe', 'tension', '--fe-criterion', 'puck'], "invalid choice: 'puck'")):
            with pytest.raises(SystemExit) as exc:
                porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                           '--output-dir', str(tmp_path), *argv])
            assert exc.value.code == 2
            assert message in capsys.readouterr().err


class TestDeltaTOption:
    """``--delta-t``: the residual stress under an envelope or a load path."""

    def _run(self, tmp_path, *argv, material='AS4_3501_6_epoxy'):
        return porosity_fe_analysis.main([
            '--material', material, '--vp', '0.02', '--configs', 'uniform_spherical',
            '--layup', '[0/90]_s', '--output-dir', str(tmp_path), *argv])

    def test_envelope_and_load_path(self, tmp_path, capsys):
        import jsonschema
        assert self._run(tmp_path, '--envelope', 'Nx-Ny', '--envelope-directions', '8',
                         '--progressive', 'tension', '--delta-t', '-100', '--plots') == 0
        out = capsys.readouterr().out
        assert 'residual stress of -100 K, itself at a failure index of' in out
        assert '(max_stress, residual stress of -100 K)' in out
        for name, key in (('porosity_envelope_Nx_Ny', 'failure_envelope'),
                          ('porosity_progressive_tension', 'progressive_failure')):
            doc = _strict_json(tmp_path / f'{name}_uniform_spherical_2pct.json')
            jsonschema.validate(instance=doc, schema=_results_schema())
            assert doc[key]['delta_T_K'] == -100.0

    def test_needs_expansion_coefficients(self, tmp_path, capsys):
        assert self._run(tmp_path, '--progressive', 'tension', '--delta-t', '-100',
                         material='T800_epoxy') == 2
        assert 'thermal expansion coefficients' in capsys.readouterr().err

    @pytest.mark.parametrize('argv, message', [
        (['--delta-t', '-100'], '--delta-t needs --envelope or --progressive'),
        (['--progressive', 'tension', '--delta-t', 'nan'], 'must be a finite number')])
    def test_usage_errors(self, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            self._run(tmp_path, *argv)
        assert exc.value.code == 2 and message in capsys.readouterr().err


class TestProgressiveOption:
    """``--progressive``: the ultimate load of a laminate, or its envelope."""

    def _run(self, small_material, out_dir, *extra):
        return porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(out_dir),
            '--strength-degradation', 'empirical', '--layup', '[0/90]_s', *extra])

    def test_a_load_path(self, small_material, tmp_path, capsys):
        import jsonschema
        assert self._run(small_material, tmp_path, '--progressive', 'tension', '--plots') == 0
        out = capsys.readouterr().out
        assert 'tension, uniform_spherical: first ply fails at' in out
        assert 'of the void-free laminate (max_stress) ->' in out
        stem = tmp_path / 'porosity_progressive_tension_uniform_spherical_3pct'
        doc = _strict_json(stem.with_suffix('.json'))
        jsonschema.validate(instance=doc, schema=_results_schema())
        assert doc['format'] == 'porosity-fe.progressive-failure'
        path = doc['progressive_failure']
        assert path['ultimate_stress'] > 1.5 * path['first_ply_stress']
        assert path['discount'] == {'fiber': 0.001, 'matrix': 0.001}
        assert stem.with_suffix('.png').stat().st_size > 0

    def test_an_envelope(self, small_material, tmp_path, capsys):
        import jsonschema
        assert self._run(small_material, tmp_path, '--progressive', 'Nx-Ny', '--plots',
                         '--progressive-criterion', 'hashin',
                         '--progressive-matrix', '0.2') == 0
        assert 'times the first-ply-failure load; lowest retention' in capsys.readouterr().out
        stem = tmp_path / 'porosity_progressive_Nx_Ny_uniform_spherical_3pct'
        doc = _strict_json(stem.with_suffix('.json'))
        jsonschema.validate(instance=doc, schema=_results_schema())
        block = doc['ultimate_envelope']
        assert block['failure_criterion'] == 'hashin' and block['discount']['matrix'] == 0.2
        assert stem.with_suffix('.png').stat().st_size > 0

    def test_a_hybrid_stack(self, tmp_path, capsys):
        assert porosity_fe_analysis.main([
            '--vp', '0.02', '--output-dir', str(tmp_path), '--progressive', 'compression',
            '--plies', 'glass_epoxy@0.2,T700_epoxy*2@0.15,glass_epoxy@0.2',
            '--layup', '[0/90]_s', '--porosity-degradation', 'directional']) == 0
        assert 'compression, uniform_spherical: first ply fails at' in capsys.readouterr().out

    def test_crack_density(self, small_material, tmp_path, capsys):
        assert self._run(small_material, tmp_path, '--progressive', 'tension', '--plots',
                         '--progressive-cracking', 'density') == 0
        assert 'matrix cracks per mm' in capsys.readouterr().out
        doc = json.loads((tmp_path / 'porosity_progressive_tension_uniform_spherical_3pct.json'
                          ).read_text())
        path = doc['progressive_failure']
        assert path['matrix_cracking'] == 'density' and path['max_crack_density'] > 0

    @pytest.mark.parametrize('argv, message', [
        (['--progressive-matrix', '0.2'], '--progressive-matrix needs --progressive'),
        (['--progressive-criterion', 'hashin', '--progressive-matrix', '0.2'],
         'need --progressive'),
        (['--progressive', 'tension', '--progressive-matrix', '0.5'], 'must be in [1e-9, 0.5)'),
        (['--progressive-cracking', 'density'], '--progressive-cracking needs --progressive'),
        (['--progressive', 'tension', '--progressive-cracking', 'density',
          '--progressive-matrix', '0.2'], 'leave out --progressive-matrix'),
        (['--progressive', 'bending'], "invalid choice: 'bending'"),
        (['--progressive', 'tension', '--progressive-criterion', 'tsai_wu'],
         "invalid choice: 'tsai_wu'")])
    def test_usage_errors(self, small_material, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                       '--output-dir', str(tmp_path), *argv])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


class TestEnvelopeOption:
    """``--envelope``: the first-ply-failure envelope under combined
    in-plane loading."""

    def _main(self, small_material, out_dir, *extra):
        return porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(out_dir),
            *extra])

    def test_writes_the_envelope(self, small_material, tmp_path, capsys):
        import jsonschema
        assert self._main(small_material, tmp_path, '--envelope', 'Nx-Ny') == 0
        out = capsys.readouterr().out
        assert 'First-ply-failure envelope (Nx-Ny): Vp = 3.00%' in out
        assert 'Nx-Ny, uniform_spherical: first-ply failure (tsai_wu, interior elements)' in out
        assert '+Nx ' in out and '-Ny ' in out and 'of the void-free laminate' in out
        assert 'Stiffness retention Ex 0.96' in out
        doc = _strict_json(tmp_path / 'porosity_envelope_Nx_Ny_uniform_spherical_3pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        assert doc['format'] == 'porosity-fe.failure-envelope'
        block = doc['failure_envelope']
        assert block['plane'] == ['Nx', 'Ny'] and block['n_directions'] == 72
        assert block['criterion'] == 'tsai_wu' and block['region'] == 'interior'
        assert block['strength_degradation'] == 'empirical'
        assert set(block['axes']) == {'+Nx', '-Nx', '+Ny', '-Ny'}
        assert doc['in_plane']['plate_mm'] == [50.0, 20.0]
        assert not list(tmp_path.glob('porosity_envelope_*.png'))

    def test_options_reach_it(self, small_material, tmp_path, capsys):
        assert self._main(
            small_material, tmp_path, '--quiet', '--envelope', 'Nx-Nxy',
            '--envelope-directions', '12', '--envelope-criterion', 'hashin',
            '--strength-degradation', 'stiffness', '--layup', '[0/90/90/0]') == 0
        capsys.readouterr()
        block = _strict_json(
            tmp_path / 'porosity_envelope_Nx_Nxy_uniform_spherical_3pct.json')[
            'failure_envelope']
        assert block['plane'] == ['Nx', 'Nxy'] and block['n_directions'] == 12
        assert block['criterion'] == 'hashin'
        assert block['strength_degradation'] == 'stiffness'
        assert block['fixed'] == {'Ny': 0.0}
        assert block['governing_mode'][0] in ('fiber_t', 'matrix_t')
        assert all(0.9 < r < 1.1 for r in block['retention'])
        default = tmp_path / 'default'
        assert self._main(small_material, default, '--quiet', '--envelope', 'Nx-Nxy',
                          '--layup', '[0/90/90/0]') == 0
        other = _strict_json(
            default / 'porosity_envelope_Nx_Nxy_uniform_spherical_3pct.json')
        assert other['failure_envelope']['strength_degradation'] == 'empirical'
        assert all(0.5 < r < 0.95 for r in other['failure_envelope']['retention'])
        assert other['in_plane'] == _strict_json(
            tmp_path / 'porosity_envelope_Nx_Nxy_uniform_spherical_3pct.json')['in_plane']

    def test_porosity_degradation_and_a_hybrid_stack(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_penny': {'distribution': 'uniform', 'void_shape': 'penny'}})
        assert porosity_fe_analysis.main([
            '--vp', '0.03', '--output-dir', str(tmp_path), '--quiet',
            '--plies', 'glass_epoxy@0.2,T700_epoxy*2@0.15,glass_epoxy@0.2',
            '--layup', '[0/90/90/0]', '--envelope', 'Ny-Nxy',
            '--envelope-directions', '8', '--porosity-degradation', 'directional']) == 0
        capsys.readouterr()
        doc = _strict_json(tmp_path / 'porosity_envelope_Ny_Nxy_uniform_penny_3pct.json')
        assert doc['failure_envelope']['porosity_degradation'] == 'directional'
        assert doc['in_plane']['thickness_mm'] == pytest.approx(0.7)

    def test_plot_beside_the_json(self, tmp_path):
        """``--plots`` draws the envelope next to its JSON."""
        import dataclasses

        from porosity_fe import MATERIALS
        from porosity_fe.cli import _run_envelope
        mat = dataclasses.replace(MATERIALS['T800_epoxy'], n_plies=4)
        line = _run_envelope(
            {'plane': 'Nx-Ny', 'n_directions': 12, 'criterion': None}, mat,
            [0.0, 90.0, 90.0, 0.0], 'uniform', {'distribution': 'uniform'}, 0.02,
            tmp_path / 'e.json', porosity_degradation='isotropic',
            plot_path=tmp_path / 'e.png')
        assert (tmp_path / 'e.png').stat().st_size > 10_000
        assert 'Nx-Ny, uniform: first-ply failure' in line and 'Saved:' in line
        assert 'strength rule' not in line
        rule = _run_envelope(
            {'plane': 'Nx-Ny', 'n_directions': 12, 'criterion': 'max_stress'}, mat,
            [0.0, 90.0, 90.0, 0.0], 'uniform', {'distribution': 'uniform'}, 0.02,
            tmp_path / 'r.json', porosity_degradation='isotropic',
            strength_degradation='stiffness')
        assert '(max_stress, interior elements, strength rule stiffness)' in rule

    @pytest.mark.parametrize('exc, rc, message', [
        (ValueError('bad'), 2, 'envelope for Vp=0.03, uniform_spherical: bad'),
        (RuntimeError('boom'), 3, 'envelope for Vp=0.03, uniform_spherical failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, small_material, tmp_path,
                                                  monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_envelope', boom)
        assert self._main(small_material, tmp_path, '--quiet', '--envelope', 'Nx-Ny') == rc
        assert message in capsys.readouterr().err

    def test_usage_errors(self, small_material, tmp_path, capsys):
        for argv, message in (
                (['--envelope', 'Nx-Nz'], "invalid choice: 'Nx-Nz'"),
                (['--envelope-directions', '12'], '--envelope-directions needs --envelope.'),
                (['--envelope-criterion', 'hashin'], '--envelope-criterion needs --envelope.'),
                (['--envelope-directions', '12', '--envelope-criterion', 'hashin'],
                 '--envelope-directions and --envelope-criterion need --envelope.'),
                (['--envelope', 'Nx-Ny', '--envelope-directions', '6'],
                 '--envelope-directions must be at least 8, got 6.'),
                (['--envelope', 'Nx-Ny', '--envelope-criterion', 'puck'],
                 "invalid choice: 'puck'")):
            with pytest.raises(SystemExit) as exc:
                self._main(small_material, tmp_path, *argv)
            assert exc.value.code == 2
            assert message in capsys.readouterr().err

    def test_without_the_flag_no_envelope_is_written(self, small_material, tmp_path):
        assert self._main(small_material, tmp_path, '--quiet') == 0
        assert not list(tmp_path.glob('porosity_envelope_*'))


class TestAllowableOption:
    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), *argv])

    def test_writes_the_table_of_the_laminate(self, tmp_path, monkeypatch, capsys):
        import jsonschema
        from porosity_fe import MATERIALS, build_empirical_pipeline
        assert self._main(tmp_path, monkeypatch, '--required-knockdown', '0.9',
                          '--material', 'T700_epoxy') == 0
        out = capsys.readouterr().out
        assert 'Allowable porosity: 90% of pristine strength retained' in out
        assert ('Governing allowable void content: 1.05% (ilss / judd_wright at 90% '
                'of pristine strength retained).') in out
        assert 'tension              judd_wright 2.70%, power_law 5.69% (extrapolated)' in out
        assert 'Mesh generated' not in out.split('Allowable porosity:')[1]
        doc = load_results_from_json(tmp_path / 'porosity_allowable.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        assert doc['format'] == 'porosity-fe.allowable-porosity'
        assert doc['units']['allowable_Vp_percent'] == '%'
        preset = MATERIALS['T700_epoxy']
        assert doc['laminate']['material'] == 'T700_epoxy'
        assert doc['laminate']['n_plies'] == preset.n_plies
        assert doc['laminate']['t_ply_mm'] == preset.t_ply
        record = doc['allowable_porosity']
        assert record['measured_Vp_percent'] is None
        assert record['within_allowable'] is None
        solver = build_empirical_pipeline(preset, 0.0)[2]
        assert record['per_mode']['ilss']['linear']['allowable_Vp_percent'] == \
            pytest.approx(solver.allowable_porosity(0.9, 'ilss', 'linear').Vp * 100)

    def test_it_follows_the_layup(self, tmp_path, monkeypatch):
        tension = {}
        for name, argv in (('qi', []), ('pm45', ['--layup', '[45/-45]s'])):
            assert self._main(tmp_path / name, monkeypatch, '--quiet',
                              '--required-knockdown', '0.95', *argv) == 0
            doc = _strict_json(tmp_path / name / 'porosity_allowable.json')
            tension[name] = doc['allowable_porosity']['per_mode']['tension'][
                'judd_wright']['allowable_Vp_percent']
        assert tension['pm45'] < tension['qi']
        assert doc['laminate']['ply_angles'] == [45.0, -45.0, -45.0, 45.0]

    @pytest.mark.parametrize("value, hint", [
        ('0', ''), ('-0.5', ''), ('1.5', 'a percent? pass 0.015'),
        ('90', 'a percent? pass 0.9'), ('nan', '')])
    def test_a_bad_requirement_is_a_usage_error(self, tmp_path, monkeypatch, capsys,
                                                value, hint):
        with pytest.raises(SystemExit) as exc:
            self._main(tmp_path, monkeypatch, '--required-knockdown', value)
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert 'must be the fraction of the pristine strength to retain' in err
        assert hint in err
        assert not list(tmp_path.glob('*.json'))

    @pytest.mark.parametrize('exc, rc, message', [
        (OSError('disk'), 2, 'allowable porosity: disk'),
        (RuntimeError('boom'), 3, 'allowable porosity failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, tmp_path, monkeypatch, capsys,
                                                  exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_allowable', boom)
        assert self._main(tmp_path, monkeypatch, '--quiet',
                          '--required-knockdown', '0.9') == rc
        assert message in capsys.readouterr().err

    def test_without_the_flag_no_file_is_written(self, tmp_path, monkeypatch):
        assert self._main(tmp_path, monkeypatch, '--quiet') == 0
        assert not (tmp_path / 'porosity_allowable.json').exists()


class TestMaterialCardsOption:
    def _main(self, tmp_path, monkeypatch, *argv, configs=None):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS',
                            configs or _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '0.04', '--output-dir', str(tmp_path), *argv])

    def test_one_deck_per_configuration_and_level(self, tmp_path, monkeypatch, capsys):
        from porosity_fe import MATERIALS, material_cards
        configs = {
            'uniform_spherical': {'distribution': 'uniform', 'void_shape': 'spherical'},
            'clustered_midplane': {'distribution': 'clustered',
                                   'cluster_location': 'midplane'}}
        assert self._main(tmp_path, monkeypatch, '--material-cards', 'abaqus',
                          configs=configs) == 0
        out = capsys.readouterr().out
        assert 'Material cards (abaqus, shell elements): Vp = 2.00%' in out
        assert 'uniform_spherical: 1 material, ply void content 2.00 to 2.00 %' in out
        assert 'clustered_midplane: 12 materials, ply void content 0.' in out
        decks = sorted(p.name for p in tmp_path.glob('porosity_cards_*'))
        assert decks == ['porosity_cards_clustered_midplane_2pct.inp',
                         'porosity_cards_clustered_midplane_4pct.inp',
                         'porosity_cards_uniform_spherical_2pct.inp',
                         'porosity_cards_uniform_spherical_4pct.inp']
        text = (tmp_path / 'porosity_cards_uniform_spherical_4pct.inp').read_text()
        # The same materials and ply table as the library call; only the
        # header's description of the porosity differs.
        def data(deck):
            return [line for line in deck.splitlines() if not line.startswith('**')]
        assert data(text) == data(material_cards(
            MATERIALS['T800_epoxy'], 0.04, void_shape='spherical'))
        assert 'uniform profile, specimen average Vp = 0.04' in text

    def test_nastran_solid_with_the_layup_and_degradation(self, tmp_path, monkeypatch,
                                                         capsys):
        configs = {'uniform_penny': {'distribution': 'uniform', 'void_shape': 'penny'}}
        assert self._main(
            tmp_path, monkeypatch, '--material-cards', 'nastran',
            '--card-element', 'solid', '--layup', '[0/90]s', '--t-ply', '0.2',
            '--porosity-degradation', 'directional', configs=configs) == 0
        assert 'Material cards (nastran, solid elements)' in capsys.readouterr().out
        text = (tmp_path / 'porosity_cards_uniform_penny_2pct.bdf').read_text()
        assert 'MAT9*' in text and 'directional' in text and 'penny' in text
        table = [line for line in text.splitlines()
                 if line.startswith('$   ') and line[4].isdigit()]
        assert table == ['$   1, 1, 0.2, 0.', '$   2, 1, 0.2, 90.',
                         '$   3, 1, 0.2, 90.', '$   4, 1, 0.2, 0.']

    def test_usage_errors(self, tmp_path, monkeypatch, capsys):
        for argv, message in (
                (['--material-cards', 'ansys'], "invalid choice: 'ansys'"),
                (['--card-element', 'solid'], '--card-element needs --material-cards'),
                (['--material-cards', 'abaqus', '--card-element', 'beam'],
                 "invalid choice: 'beam'")):
            with pytest.raises(SystemExit) as exc:
                self._main(tmp_path, monkeypatch, *argv)
            assert exc.value.code == 2
            assert message in capsys.readouterr().err

    @pytest.mark.parametrize('exc, rc, message', [
        (OSError('disk'), 2, 'material cards for Vp=0.02, uniform_spherical: disk'),
        (RuntimeError('boom'), 3,
         'material cards for Vp=0.02, uniform_spherical failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, tmp_path, monkeypatch, capsys,
                                                  exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_material_cards', boom)
        assert self._main(tmp_path, monkeypatch, '--quiet',
                          '--material-cards', 'abaqus') == rc
        assert message in capsys.readouterr().err

    def test_without_the_flag_no_deck_is_written(self, tmp_path, monkeypatch):
        assert self._main(tmp_path, monkeypatch, '--quiet') == 0
        assert not list(tmp_path.glob('porosity_cards_*'))


class TestMaterialFileOption:
    @pytest.fixture
    def material_file(self, tmp_path):
        import dataclasses

        from porosity_fe import MATERIALS, save_material_to_json
        material = dataclasses.replace(MATERIALS['T800_epoxy'], sigma_1c=1200.0, n_plies=8)
        path = tmp_path / 'my_t800.json'
        save_material_to_json(material, path, name='T800 low Xc')
        return path, material

    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path / 'out'), *argv])

    def test_the_file_replaces_the_preset(self, tmp_path, monkeypatch, capsys,
                                          material_file):
        from porosity_fe import build_empirical_pipeline
        path, material = material_file
        assert self._main(tmp_path, monkeypatch, '--material-file', str(path)) == 0
        out = capsys.readouterr().out
        assert 'Material: T800 low Xc' in out
        assert 'Laminate: 8 plies of 0.183 mm, layup QI' in out
        doc = _strict_json(tmp_path / 'out' / 'porosity_analysis_results_2pct.json')
        entry = doc['uniform_spherical']
        expected = build_empirical_pipeline(material, 0.02)[2].get_failure_load(
            'compression', 'judd_wright')
        assert entry['empirical']['compression']['judd_wright']['failure_stress_MPa'] == \
            pytest.approx(expected.failure_stress, rel=1e-12)
        assert entry['laminate']['n_plies'] == 8

    def test_it_reaches_every_option(self, tmp_path, monkeypatch, material_file):
        """The UQ, the allowable porosity and the material cards use it too,
        with the laminate options on top."""
        path, material = material_file
        assert self._main(tmp_path, monkeypatch, '--quiet', '--material-file', str(path),
                          '--t-ply', '0.2', '--uq', '--uq-samples', '16',
                          '--required-knockdown', '0.9',
                          '--material-cards', 'abaqus') == 0
        out = tmp_path / 'out'
        allowable = _strict_json(out / 'porosity_allowable.json')
        assert allowable['laminate']['material'] == 'T800 low Xc'
        assert allowable['laminate']['t_ply_mm'] == 0.2
        cards = (out / 'porosity_cards_uniform_spherical_2pct.inp').read_text()
        assert 'E11 = 161000' in cards and '0.2, 3, POROUS_PLY, 0., PLY_1' in cards
        uq = _strict_json(out / 'porosity_uq_2pct.json')
        assert uq['format'] == 'porosity-fe.uq'

    def test_the_file_name_labels_a_file_without_one(self, tmp_path, monkeypatch, capsys):
        import json

        from porosity_fe import MATERIALS
        path = tmp_path / 'bare_t700.json'
        path.write_text(json.dumps(MATERIALS['T700_epoxy'].to_dict()))
        assert self._main(tmp_path, monkeypatch, '--material-file', str(path)) == 0
        assert 'Material: bare_t700' in capsys.readouterr().out

    def test_workers_take_the_material(self, tmp_path, monkeypatch, material_file):
        path, _ = material_file
        argv = ['--quiet', '--material-file', str(path), '--vp', '0.02', '0.04']
        assert self._main(tmp_path / 'a', monkeypatch, *argv) == 0
        assert self._main(tmp_path / 'b', monkeypatch, *argv, '--jobs', '2') == 0
        for name in ('porosity_analysis_results_2pct.json',
                     'porosity_analysis_results_4pct.json'):
            a = _strict_json(tmp_path / 'a' / 'out' / name)
            b = _strict_json(tmp_path / 'b' / 'out' / name)
            assert a['uniform_spherical'] == b['uniform_spherical']

    @pytest.mark.parametrize('argv, message', [
        (['--material', 'T700_epoxy'], '--material-file replaces --material'),
        (['--material-file', 'missing.json'], '--material-file: [Errno 2]'),
    ])
    def test_usage_errors(self, tmp_path, monkeypatch, capsys, material_file, argv,
                          message):
        path, _ = material_file
        if argv[0] == '--material':
            argv = ['--material-file', str(path), *argv]
        with pytest.raises(SystemExit) as exc:
            self._main(tmp_path, monkeypatch, *argv)
        assert exc.value.code == 2
        assert message in capsys.readouterr().err

    def test_a_bad_file_is_a_usage_error(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / 'bad.json'
        path.write_text('{"E11": 1}')
        with pytest.raises(SystemExit) as exc:
            self._main(tmp_path, monkeypatch, '--material-file', str(path))
        assert exc.value.code == 2
        assert 'bad.json: The material is missing E22' in capsys.readouterr().err

    def test_the_default_preset_is_unchanged(self, tmp_path, monkeypatch, capsys):
        assert self._main(tmp_path, monkeypatch) == 0
        assert 'Material: T800_epoxy' in capsys.readouterr().out


@pytest.mark.filterwarnings("ignore:Mesh has .* highly distorted")
class TestBucklingOption:
    def test_one_file_per_configuration_and_level(self, small_material, tmp_path,
                                                  monkeypatch, capsys):
        import jsonschema
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_spherical': {'distribution': 'uniform', 'void_shape': 'spherical'},
            'clustered_surface': {'distribution': 'clustered',
                                  'cluster_location': 'surface'}})
        calls = []
        from porosity_fe.fe import FESolver
        real = FESolver.buckling

        def spy(self, *args, **kwargs):
            calls.append(float(self.porosity_field.Vp))
            return real(self, *args, **kwargs)
        monkeypatch.setattr(FESolver, 'buckling', spy)
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.02', '0.04',
            '--output-dir', str(tmp_path), '--buckling', 'compression'])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'Linear buckling (compression): Vp = 2.00%' in out
        assert 'compression, uniform_spherical: buckling load factor' in out
        assert 'of the void-free laminate' in out
        # One void-free reference for the whole run.
        assert calls.count(0.0) == 1 and len(calls) == 5
        doc = _strict_json(tmp_path / 'porosity_buckling_compression_clustered_surface_4pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        block = doc['buckling']
        assert block['loading'] == 'compression' and 0.9 < block['knockdown'] < 1.0
        assert block['reference']['critical_strain'] > 0.0
        assert doc['stress_global']['n_elements'] == 30 * 10 * 4

    def test_shear_and_degradation(self, small_material, tmp_path, capsys):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--buckling', 'shear', '--porosity-degradation', 'directional'])
        assert rc == 0
        doc = _strict_json(tmp_path / 'porosity_buckling_shear_uniform_spherical_3pct.json')
        assert doc['buckling']['loading'] == 'shear'
        assert doc['solver']['porosity_degradation'] == 'directional'

    def test_usage_error(self, small_material, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                       '--output-dir', str(tmp_path), '--buckling', 'tension'])
        assert exc.value.code == 2
        assert "invalid choice: 'tension'" in capsys.readouterr().err

    @pytest.mark.parametrize('exc, rc, message', [
        (ValueError('no'), 2, 'buckling for Vp=0.03, uniform_spherical: no'),
        (RuntimeError('boom'), 3, 'buckling for Vp=0.03, uniform_spherical failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, small_material, tmp_path,
                                                  monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_buckling', boom)
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--quiet', '--buckling', 'compression']) == rc
        assert message in capsys.readouterr().err


class TestFEUncertaintyOption:
    def test_writes_the_study(self, small_material, tmp_path, capsys):
        import jsonschema
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--fe-uq', 'tension', '--fe-uq-samples', '3', '--porosity-cov', '0.6',
            '--correlation-length', '5', '--seed', '4'])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'FE uncertainty (tension, random porosity fields): Vp = 3.00%' in out
        assert 'tension, uniform_spherical: 3 draws; first-ply-failure load factor' in out
        doc = _strict_json(tmp_path / 'porosity_fe_uq_tension_uniform_spherical_3pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        block = doc['fe_uq']
        assert doc['format'] == 'porosity-fe.fe-uq' and doc['provenance']['seed'] == 4
        assert block['n_samples'] == 3 and block['random_field']['cov'] == 0.6
        assert block['mesh'] == [30, 10, 4]

    @pytest.mark.parametrize("argv, message", [
        (['--porosity-cov', '0.5'], '--porosity-cov need --fe-uq'),
        (['--fe-uq', 'tension', '--porosity-cov', '0.5'],
         '--fe-uq needs --correlation-length'),
        (['--fe-uq', 'tension'], '--fe-uq needs --porosity-cov and --correlation-length'),
        (['--fe-uq', 'tension', '--porosity-cov', '0.5', '--correlation-length', '5',
          '--fe-uq-samples', '1'], 'at least 2'),
        (['--fe-uq', 'tension', '--porosity-cov', '-0.5', '--correlation-length', '5'],
         '--porosity-cov must be'),
        (['--fe-uq', 'tension', '--porosity-cov', '0.5', '--correlation-length', '0'],
         '--correlation-length must be'),
        (['--fe-uq', 'ilss', '--porosity-cov', '0.5', '--correlation-length', '5'],
         "invalid choice: 'ilss'"),
    ])
    def test_usage_errors(self, small_material, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                       '--output-dir', str(tmp_path), *argv])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err

    @pytest.mark.parametrize('exc, rc, message', [
        (ValueError('no'), 2, 'FE uncertainty for Vp=0.03, uniform_spherical: no'),
        (RuntimeError('boom'), 3, 'FE uncertainty for Vp=0.03, uniform_spherical failed: boom')])
    def test_failures_keep_the_exit_code_contract(self, small_material, tmp_path,
                                                  monkeypatch, capsys, exc, rc, message):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr('porosity_fe.cli._run_fe_uq', boom)
        assert porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--quiet', '--fe-uq', 'compression', '--porosity-cov', '0.5',
            '--correlation-length', '5']) == rc
        assert message in capsys.readouterr().err

    def test_repeat_runs_agree_without_a_seed(self, small_material, tmp_path):
        """Without --seed the study is that of seed 0, as in the app, and says so."""
        docs = {}
        for name, seed in (('none', []), ('zero', ['--seed', '0']), ('one', ['--seed', '1'])):
            assert porosity_fe_analysis.main([
                '--material', small_material, '--vp', '0.03', '--output-dir',
                str(tmp_path / name), '--quiet', '--fe-uq', 'tension', '--fe-uq-samples', '2',
                '--porosity-cov', '0.6', '--correlation-length', '5', *seed]) == 0
            docs[name] = _strict_json(
                tmp_path / name / 'porosity_fe_uq_tension_uniform_spherical_3pct.json')
        assert docs['none']['fe_uq'] == docs['zero']['fe_uq'] != docs['one']['fe_uq']
        assert docs['none']['fe_uq']['seed'] == docs['none']['provenance']['seed'] == 0

    def test_the_file_names_its_rule_and_shape(self, small_material, tmp_path, monkeypatch):
        """Two studies with other options must not read alike (#280)."""
        import jsonschema
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', {
            'uniform_flat': {'distribution': 'uniform', 'void_shape': 'flat'},
            'clustered_midplane': {'distribution': 'clustered', 'cluster_location': 'midplane'}})
        blocks = []
        for name, extra in (('default', ['--configs', 'uniform_flat']),
                            ('other', ['--porosity-degradation', 'diluted', '--configs',
                                       'clustered_midplane', '--void-aspect', '5'])):
            assert porosity_fe_analysis.main([
                '--material', small_material, '--vp', '0.03', '--output-dir',
                str(tmp_path / name), '--quiet', '--fe-uq', 'tension', '--fe-uq-samples', '2',
                '--porosity-cov', '0.6', '--correlation-length', '5', *extra]) == 0
            path, = (tmp_path / name).glob('porosity_fe_uq_*.json')
            doc = _strict_json(path)
            jsonschema.validate(instance=doc, schema=_results_schema())
            blocks.append(doc['fe_uq'])
        assert blocks[0]['porosity_degradation'] == 'long_voids'
        assert blocks[0]['through_thickness'] == {'distribution': 'uniform'}
        assert blocks[1]['porosity_degradation'] == 'diluted'
        assert blocks[1]['void_shape_radii'] == [10.0, 5.0, 1.0]
        assert blocks[1]['through_thickness'] == {'distribution': 'clustered',
                                                  'cluster_location': 'midplane'}

    def test_unrankable_study_has_no_driver_line(self, monkeypatch):
        """With a single draw pattern that cannot be ranked the line leaves
        the driver out."""
        from porosity_fe import cli
        from porosity_fe import fe_uncertainty

        class Stub:
            n_samples = 2
            nominal = {'first_ply_failure_load_factor': None}

            def statistics(self, output):
                return {'mean': 0.99, 'percentiles': {'p5': None, 'p50': 1.0, 'p95': 1.2}}

            def ranking(self, output):
                raise ValueError('nothing varies')

        monkeypatch.setattr(fe_uncertainty, 'fe_porosity_uncertainty',
                            lambda *a, **k: Stub())
        monkeypatch.setattr(fe_uncertainty, 'save_fe_uncertainty_to_json',
                            lambda *a, **k: None)
        line = cli._run_fe_uq({'loading': 'tension', 'cov': 0.5, 'correlation_length': 5.0,
                               'n_samples': 2}, None, 'QI', 'x', {}, 0.03, Path('x.json'),
                              porosity_degradation='isotropic', seed=None)
        assert 'p5/p50/p95 = n/a / 1 / 1.2 (nominal n/a)' in line
        assert 'driven most' not in line

    def test_uq_line_names_the_driver(self, small_material, tmp_path, capsys):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--uq', '--uq-samples', '40'])
        assert rc == 0
        assert 'failure stress driven most by' in capsys.readouterr().out
        doc = _strict_json(tmp_path / 'porosity_uq_3pct.json')
        ranking = doc['uq']['compression']['sensitivity']['failure_stress']['ranking']
        assert {row['input'] for row in ranking} == {'sigma_1c', 'judd_wright_alpha', 'Vp'}


class TestOpenHoleOption:
    def test_fe_on_the_open_hole(self, small_material, tmp_path, capsys):
        import jsonschema
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--fe', 'tension', '--open-hole', '6', '--point-stress-distance', '1'])
        assert rc == 0
        out = capsys.readouterr().out
        assert 'open hole D = 6 mm, W = 36 mm: K_T' in out
        assert 'point-stress factor' in out and 'at 1 mm' in out
        doc = _strict_json(tmp_path / 'porosity_fe_tension_uniform_spherical_3pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        block = doc['open_hole']
        assert block['width_mm'] == 36.0 and block['length_mm'] == 108.0
        assert block['notch_criteria']['point_stress_distance_mm'] == 1.0
        assert 0.0 < block['notch_criteria']['point_stress_factor'] < 1.0

    def test_open_hole_strength(self, small_material, tmp_path, capsys, monkeypatch):
        # A coarser mesh than the option's own, for the time of the test.
        from porosity_fe import open_hole
        monkeypatch.setattr(open_hole, 'notched_strength_mesh', lambda *args, **kw:
                            open_hole.build_open_hole_mesh(
                                *args, n_circumferential=4, n_radial=3, band_width=1.0, **kw))
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--layup', '[0/90]_s', '--fe', 'tension', '--open-hole', '6',
            '--fiber-fracture-energy', '80'])
        assert rc == 0
        assert 'uniform_spherical: open-hole strength' in capsys.readouterr().out
        doc = _strict_json(
            tmp_path / 'porosity_open_hole_strength_tension_uniform_spherical_3pct.json')
        path = doc['progressive_failure']
        assert path['fiber_fracture_energy'] == 80.0 and 0.5 < path['retention'] < 1.0

    def test_fe_uq_on_the_open_hole(self, small_material, tmp_path, capsys):
        rc = porosity_fe_analysis.main([
            '--material', small_material, '--vp', '0.03', '--output-dir', str(tmp_path),
            '--fe-uq', 'compression', '--fe-uq-samples', '2', '--porosity-cov', '0.5',
            '--correlation-length', '4', '--open-hole', '6', '--open-hole-width', '30',
            '--quiet'])
        assert rc == 0
        doc = _strict_json(tmp_path / 'porosity_fe_uq_compression_uniform_spherical_3pct.json')
        block = doc['fe_uq']
        assert block['open_hole'] == {'hole_diameter_mm': 6.0, 'width_mm': 30.0,
                                      'length_mm': 90.0}
        assert 'stress_concentration' in block['statistics']

    @pytest.mark.parametrize("argv, message", [
        (['--open-hole', '6'], '--open-hole runs --fe or --fe-uq'),
        (['--fe', 'shear', '--open-hole', '6'], '--open-hole takes --fe compression'),
        (['--fe', 'tension', '--fe-uq', 'shear', '--porosity-cov', '0.5',
          '--correlation-length', '5', '--open-hole', '6'],
         '--open-hole takes --fe-uq compression'),
        (['--open-hole-width', '30'], '--open-hole-width need --open-hole'),
        (['--fe', 'tension', '--fiber-fracture-energy', '80'],
         '--fiber-fracture-energy need --open-hole'),
        (['--fe', 'tension', '--open-hole', '6', '--fiber-fracture-energy', '-1'],
         '--fiber-fracture-energy must be a positive energy'),
        (['--fe-uq', 'tension', '--porosity-cov', '0.5', '--correlation-length', '5',
          '--open-hole', '6', '--fiber-fracture-energy', '80'],
         'give --fe compression or tension'),
        (['--fe-uq', 'tension', '--porosity-cov', '0.5', '--correlation-length', '5',
          '--open-hole', '6', '--point-stress-distance', '1'],
         '--point-stress-distance adds the point-stress factor of the open-hole coupon to '
         '--fe: give --fe compression or tension.'),
        (['--fe', 'tension', '--open-hole', '-6'], '--open-hole must be a positive'),
        (['--fe', 'tension', '--open-hole', '6', '--point-stress-distance', '0'],
         '--point-stress-distance must be a positive'),
    ])
    def test_usage_errors(self, small_material, tmp_path, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            porosity_fe_analysis.main(['--material', small_material, '--vp', '0.03',
                                       '--output-dir', str(tmp_path), *argv])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


class TestPliesOption:
    """--plies: the FE solve of a hybrid laminate."""

    _SPEC = 'glass_epoxy@0.2,T700_epoxy*2@0.15,glass_epoxy@0.2'

    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), *argv])

    def test_fe_on_a_hybrid(self, tmp_path, monkeypatch, capsys):
        import jsonschema
        assert self._main(tmp_path, monkeypatch, '--plies', self._SPEC, '--layup',
                          '[0/90]s', '--fe', 'tension') == 0
        out = capsys.readouterr().out
        assert 'Ply stack: 4 plies, 0.7 mm: glass_epoxy@0.2, T700_epoxy*2@0.15, ' \
               'glass_epoxy@0.2 (layup [0/90]s)' in out
        assert 'Material:' not in out
        # FE only: no empirical sweep output.
        assert not list(tmp_path.glob('porosity_analysis_results_*.json'))
        doc = _strict_json(tmp_path / 'porosity_fe_tension_uniform_spherical_2pct.json')
        jsonschema.validate(instance=doc, schema=_results_schema())
        block = doc['ply_stack']
        assert block['material_index'] == [0, 1, 1, 0]
        assert block['thickness_mm'] == [0.2, 0.15, 0.15, 0.2]
        assert [m['name'] for m in block['materials']] == ['glass_epoxy', 'T700_epoxy']

    def test_fe_uq_on_a_hybrid(self, tmp_path, monkeypatch):
        assert self._main(tmp_path, monkeypatch, '--quiet', '--plies', self._SPEC,
                          '--fe-uq', 'compression', '--fe-uq-samples', '2',
                          '--porosity-cov', '0.5', '--correlation-length', '5') == 0
        doc = _strict_json(tmp_path / 'porosity_fe_uq_compression_uniform_spherical_2pct.json')
        assert doc['fe_uq']['material'].startswith('PlyStack(4 plies')

    def test_a_material_file_by_its_name(self, tmp_path, monkeypatch):
        import dataclasses

        from porosity_fe import MATERIALS, save_material_to_json
        path = tmp_path / 'mine.json'
        save_material_to_json(dataclasses.replace(MATERIALS['T700_epoxy'], E11=1.2e5),
                              path, name='my carbon')
        assert self._main(tmp_path / 'out', monkeypatch, '--quiet', '--material-file',
                          str(path), '--plies', 'glass_epoxy@0.2,my carbon*2,glass_epoxy@0.2',
                          '--fe', 'compression') == 0
        doc = _strict_json(tmp_path / 'out' /
                           'porosity_fe_compression_uniform_spherical_2pct.json')
        materials = doc['ply_stack']['materials']
        assert materials[1]['name'] is None and materials[1]['E11'] == 1.2e5

    def test_cards_of_plies_that_differ_in_thickness(self, tmp_path, monkeypatch):
        assert self._main(tmp_path, monkeypatch, '--quiet', '--plies',
                          'T700_epoxy*2@0.1,T700_epoxy@0.4', '--layup', '[0]',
                          '--material-cards', 'abaqus') == 0
        text = (tmp_path / 'porosity_cards_uniform_spherical_2pct.inp').read_text()
        assert [line.split(',')[0].split()[-1] for line in text.splitlines()
                if 'PLY_' in line and line.startswith('**   ')] == ['0.1', '0.1', '0.4']

    @pytest.mark.parametrize("argv, message", [
        (['--plies', _SPEC], '--plies runs the FE path: give --fe'),
        (['--plies', _SPEC, '--material-cards', 'abaqus'], 'the plies of one material'),
        (['--plies', _SPEC, '--fe', 'tension', '--material', 'T700_epoxy'],
         '--plies names its materials'),
        (['--plies', _SPEC, '--fe', 'tension', '--t-ply', '0.2'], 'does not take --t-ply'),
        (['--plies', _SPEC, '--fe', 'tension', '--uq', '--required-knockdown', '0.9'],
         'does not take --required-knockdown, --uq'),
        (['--plies', _SPEC, '--fe', 'tension', '--cycles', '1e6'],
         'the fatigue and environment options'),
        (['--plies', 'T700_epoxy*x', '--fe', 'tension'], '--plies: Cannot read the ply block'),
        (['--plies', 'kevlar*2', '--fe', 'tension'], "--plies: Unknown material 'kevlar'"),
    ])
    def test_usage_errors(self, tmp_path, monkeypatch, capsys, argv, message):
        with pytest.raises(SystemExit) as exc:
            self._main(tmp_path, monkeypatch, *argv)
        assert exc.value.code == 2
        assert message in capsys.readouterr().err

    def test_a_stack_that_merges_materials(self, tmp_path, monkeypatch, capsys):
        # 50 plies: the default nz caps at 48 layers, which would merge plies
        # of different materials; the solve refuses it as a bad input.
        spec = 'glass_epoxy*1@0.05,T700_epoxy*48@0.05,glass_epoxy*1@0.05'
        rc = self._main(tmp_path, monkeypatch, '--quiet', '--plies', spec, '--fe', 'tension')
        assert rc == 2
        assert 'different materials' in capsys.readouterr().err


class TestInSituOption:
    """--in-situ: the strengths of plies held between others."""

    def _main(self, tmp_path, monkeypatch, *argv):
        monkeypatch.setattr(porosity_fe_analysis, 'POROSITY_CONFIGS', _TINY_CONFIGS)
        return porosity_fe_analysis.main(
            ['--vp', '0.02', '--output-dir', str(tmp_path), '--material', 'IM7_8552_epoxy',
             '--layup', '[0/90]s', *argv])

    def test_strengths_reach_the_load_path(self, tmp_path, monkeypatch, capsys):
        import jsonschema
        first = {}
        for name, option in (('plain', []), ('held', ['--in-situ', '2.98e-8'])):
            assert self._main(tmp_path / name, monkeypatch, '--progressive', 'tension', *option) == 0
            doc = _strict_json(tmp_path / name /
                               'porosity_progressive_tension_uniform_spherical_2pct.json')
            jsonschema.validate(instance=doc, schema=_results_schema())
            first[name] = doc
        out = capsys.readouterr().out
        assert 'bottom ply first: Y_t 82, 102, 102, 82; S_12 95, 112, 112, 95' in out
        assert 'IM7_8552_epoxy' in out          # the empirical sweep still runs
        assert first['held'] != first['plain']

    def test_strengths_reach_the_material_cards(self, tmp_path, monkeypatch, capsys):
        """The cards were written with the ply's own strengths, without a word."""
        import dataclasses
        from porosity_fe import MATERIALS, PorosityField, in_situ_stack, material_cards
        assert self._main(tmp_path, monkeypatch, '--material-cards', 'abaqus',
                          '--in-situ', '2.98e-8') == 0
        assert '2 materials, ply void content 2.00 to 2.00 %, in-situ strengths' in \
            capsys.readouterr().out
        text = (tmp_path / 'porosity_cards_uniform_spherical_2pct.inp').read_text(encoding='utf-8')
        ply = dataclasses.replace(MATERIALS['IM7_8552_epoxy'], n_plies=4)
        assert text == material_cards(
            in_situ_stack(ply, [0, 90, 90, 0], shear_nonlinearity=2.98e-8),
            PorosityField(in_situ_stack(ply, [0, 90, 90, 0], shear_nonlinearity=2.98e-8), 0.02,
                          **_TINY_CONFIGS['uniform_spherical']),
            ply_angles=[0, 90, 90, 0])
        assert 'Void-free Yt = 101.5 MPa in situ (64.1 for the ply on its own)' in \
            ' '.join(text.replace('**', ' ').split())

    def test_strengths_reach_the_buckling_file(self, tmp_path, monkeypatch):
        """Its failure block is that of the solve beside it; the load is not touched."""
        docs = {}
        for name, option in (('plain', []), ('held', ['--in-situ'])):
            assert self._main(tmp_path / name, monkeypatch, '--fe', 'compression',
                              '--buckling', 'compression', *option) == 0
            docs[name] = [_strict_json(tmp_path / name / f'porosity_{kind}_compression_'
                                                         f'uniform_spherical_2pct.json')
                          for kind in ('fe', 'buckling')]
        for fe, buckling in docs.values():
            assert buckling['failure'] == fe['failure']
        assert docs['held'][1]['failure'] != docs['plain'][1]['failure']
        assert docs['held'][1]['buckling']['load_factors'] == pytest.approx(
            docs['plain'][1]['buckling']['load_factors'], rel=1e-9)

    @pytest.mark.parametrize('argv, message', [
        (['--in-situ'], '--in-situ acts on the FE path'),
        (['--in-situ', '--fe', 'tension', '--delamination', 'strip:1:0:5'],
         'does not combine with'),
        (['--in-situ', '--fe', 'tension', '--material', 'T800_epoxy'],
         '--in-situ: In-situ strengths need the toughness G_Ic of the material'),
        (['--in-situ', '-1', '--fe', 'tension'], 'shear_nonlinearity must be a positive')])
    def test_refusals(self, tmp_path, monkeypatch, capsys, argv, message):
        with pytest.raises(SystemExit):
            self._main(tmp_path, monkeypatch, *argv)
        assert message in ' '.join(capsys.readouterr().err.split())
