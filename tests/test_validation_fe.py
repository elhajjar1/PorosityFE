"""The FE path against the validation datasets.

``validation.validate_all.run_all_datasets_fe`` is the opt-in FE
counterpart of ``run_all_datasets``: one FE analysis per data point, reported
apart from the empirical headline. The coupon strengths are ultimate loads by
default, and first-ply-failure loads with ``ultimate=False``. The synthetic datasets here have four
plies so each solve takes a few hundredths of a second; the headline over
the bundled datasets takes about a minute and runs with
``POROSITY_FE_VALIDATION=1`` (CI sets it on one test cell).
"""

from __future__ import annotations

import json
import os
import pickle

import pytest

from validation.validate_all import (
    _FE_PROPERTY_LOADING,
    _MODULUS_PROPS,
    _run_one_dataset_fe,
    fe_failure_criterion,
    fe_strength_degradation,
    fe_ultimate,
    generate_master_report,
    load_dataset,
    predict_fe,
    predict_modulus,
    predict_strength,
    run_all_datasets,
    run_all_datasets_fe,
    summarize_fe_mae,
    summarize_mae,
)

DATASETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets')
VP = [0.5, 2.0, 4.0]


def _dataset(properties=None, **material):
    """A four-ply UD T700/epoxy dataset with ``properties`` (name -> values)."""
    properties = properties or {'ilss': [1.0, 0.9, 0.8]}
    mat = {"fiber": "T700", "matrix": "epoxy", "fiber_volume_fraction": 0.6,
           "n_plies": 4, "ply_angles": [0, 0, 0, 0]}
    mat.update(material)
    return {"reference": "Synthetic FE validation dataset (2026)",
            "material": mat,
            "baseline_porosity_pct": 0.5,
            "properties": {name: {"void_content_pct": list(VP),
                                  "normalized_values": list(values)}
                           for name, values in properties.items()}}


def _write(tmp_path, name, dataset):
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(dataset), encoding='utf-8')
    return str(path)


class TestPredictFe:
    @pytest.mark.parametrize("prop", sorted(_FE_PROPERTY_LOADING))
    def test_one_at_the_baseline_and_falling_with_porosity(self, prop):
        pred = predict_fe(_dataset(), prop, VP)
        assert pred[0] == 1.0
        assert 1.0 > pred[1] > pred[2] > 0.5

    @pytest.mark.parametrize("prop, tol", [
        ('tensile_modulus', 1e-4),
        ('transverse_tensile_modulus', 1e-4),
        ('shear_modulus', 1e-4),
        ('flexural_modulus', 5e-3),
    ])
    def test_a_modulus_follows_the_laminate_theory_prediction(self, prop, tol):
        """Both use the stiffness of the porous ply; a uniform field leaves the
        FE structure nothing else to add."""
        ds = _dataset()
        assert predict_fe(ds, prop, VP) == pytest.approx(
            predict_modulus(ds, prop, VP), abs=tol)

    def test_a_transverse_test_is_a_tension_test_of_the_turned_layup(self):
        turned = _dataset(ply_angles=[90, 90, 90, 90])
        for kind in ('modulus', 'strength'):
            assert predict_fe(_dataset(), f'transverse_tensile_{kind}', VP) == \
                predict_fe(turned, f'tensile_{kind}', VP)

    def test_the_fe_strength_falls_far_less_than_the_coupon_law(self):
        """Why the stiffness rule is no longer the default: the heuristic
        sqrt(stiffness retention) loses a few percent where the calibrated
        Judd-Wright law loses tens."""
        ds = _dataset()
        fe = predict_fe(ds, 'ilss', VP, 'stiffness')
        empirical, _ = predict_strength(ds, 'ilss', VP)
        assert 0.93 < fe[2] < 0.99
        assert empirical[2] < 0.75
        fe_ud = predict_fe(ds, 'tensile_strength', VP, 'stiffness')
        assert fe_ud[2] > 0.99          # the fiber direction barely notices

    def test_without_interior_elements_the_whole_model_factor_is_used(self, monkeypatch):
        """A coupon mesh too coarse to have interior elements falls back to
        the first-ply-failure factor of the whole model, close to it."""
        import validation.validate_all as va
        fine = predict_fe(_dataset(), 'compression_strength', VP, ultimate=False)
        monkeypatch.setitem(va._FE_VALIDATION_MESH, 'coupon', (6, 4))
        coarse = predict_fe(_dataset(), 'compression_strength', VP, ultimate=False)
        assert coarse != fine
        assert coarse == pytest.approx(fine, abs=5e-3)

    def test_a_property_without_an_fe_test_raises(self):
        with pytest.raises(ValueError, match="No FE validation test"):
            predict_fe(_dataset(), 'G_Ic', VP)

    def test_every_strength_and_modulus_property_has_a_loading(self):
        schema = json.load(open(os.path.join(
            os.path.dirname(DATASETS), 'schemas', 'validation_dataset_schema.json'),
            encoding='utf-8'))
        # The property names are the alternatives of the schema's patterns.
        names = {name
                 for pattern in schema['properties']['properties']['patternProperties']
                 for name in pattern.strip('^$()').split('|')} - {'G_Ic', 'G_IIc'}
        assert names == set(_FE_PROPERTY_LOADING)
        assert _MODULUS_PROPS < set(_FE_PROPERTY_LOADING)


class TestRunOneDatasetFe:
    def test_entry_of_a_property(self, tmp_path):
        ds = _dataset({'ilss': [1.0, 0.9, 0.8], 'shear_modulus': [1.0, 0.97, 0.93]})
        name, results = _run_one_dataset_fe(_write(tmp_path, 'syn', ds))
        assert name == 'syn'
        ilss = results['ilss']
        assert set(ilss) == {'vp_pcts', 'experimental', 'predicted', 'mae',
                             'n_points', 'n_baseline_points', 'baseline', 'loading',
                             'quantity', 'strength_degradation',
                             'failure_criterion'}
        assert ilss['failure_criterion'] == 'tsai_wu'
        assert ilss['strength_degradation'] == 'empirical'
        assert ilss['baseline'] == [True, False, False]
        assert ilss['loading'] == 'ilss' and ilss['quantity'] == 'first_ply_failure'
        assert ilss['predicted'] == predict_fe(ds, 'ilss', VP)
        assert ilss['n_points'] == 2 and ilss['n_baseline_points'] == 1
        scored = [abs(p - e) / e * 100 for p, e in
                  zip(ilss['predicted'][1:], [0.9, 0.8], strict=True)]
        assert ilss['mae'] == pytest.approx(sum(scored) / 2)
        assert results['shear_modulus']['loading'] == 'shear'
        assert results['shear_modulus']['quantity'] == 'stiffness'
        assert results['shear_modulus']['failure_criterion'] is None

    def test_what_each_strength_is(self, tmp_path):
        """A coupon breaks at its ultimate load; the short beam has none. Each entry
        records what it is and the criterion it used."""
        props = {name: [1.0, 0.9, 0.8] for name in (
            'ilss', 'tensile_strength', 'compression_strength', 'shear_strength',
            'transverse_tensile_strength')}
        path = _write(tmp_path, 'all', _dataset(props, ply_angles=[0, 90, 90, 0]))

        def recorded(**options):
            return {(e['quantity'], e['failure_criterion'], name == 'ilss')
                    for name, e in _run_one_dataset_fe(path, **options)[1].items()}

        assert recorded() == {('ultimate_load', 'max_stress', False),
                              ('first_ply_failure', 'tsai_wu', True)}
        assert recorded(failure_criterion='larc04') == {
            ('ultimate_load', 'larc04', False), ('first_ply_failure', 'larc04', True)}
        assert recorded(ultimate=False) == {
            ('first_ply_failure', 'tsai_wu', False), ('first_ply_failure', 'tsai_wu', True)}

    def test_tsai_wu_has_no_ultimate_load(self, tmp_path):
        for run in (lambda **kw: predict_fe(_dataset(), 'tensile_strength', VP, **kw),
                    lambda **kw: run_all_datasets_fe(str(tmp_path), **kw)):
            with pytest.raises(ValueError, match="does not say which mode fails"):
                run(failure_criterion='tsai_wu')
            run(failure_criterion='tsai_wu', ultimate=False)

    def test_toughness_properties_are_left_out(self, tmp_path):
        ds = _dataset()
        ds['properties']['G_Ic'] = {
            "void_content_pct": [0.5, 2.0], "normalized_values": [1.0, 0.9],
            "stage": "initiation", "precrack": "insert"}
        _, results = _run_one_dataset_fe(_write(tmp_path, 'mixed', ds))
        assert set(results) == {'ilss'}

    def test_a_bad_block_is_an_entry_error(self, tmp_path):
        ds = _dataset({'ilss': [1.0, 0.9, 0.8], 'tensile_modulus': [1.0, 0.99, 0.98]})
        ds['properties']['ilss']['normalized_values'] = [1.0]
        ds['properties']['tensile_modulus'] = {
            "void_content_pct": [0.5], "normalized_values": [1.0]}
        _, results = _run_one_dataset_fe(_write(tmp_path, 'bad', ds))
        assert results['ilss']['error'] == "3 void contents for 1 values."
        assert results['ilss']['error_type'] == 'ValueError'
        assert "only baseline points" in results['tensile_modulus']['error']

    def test_an_empty_block_is_an_entry_error(self, tmp_path, monkeypatch):
        """The schema refuses an empty block; the runner still checks, since
        an empty one would give a NaN MAE."""
        import validation.validate_all as va
        ds = _dataset()
        ds['properties']['ilss'] = {"void_content_pct": [], "normalized_values": []}
        monkeypatch.setattr(va, 'load_dataset', lambda path: ds)
        _, results = _run_one_dataset_fe(str(tmp_path / 'empty.json'))
        assert results['ilss']['error'] == "no data points."

    def test_an_unreadable_dataset_is_a_load_error(self, tmp_path):
        path = tmp_path / 'truncated.json'
        path.write_text('{"reference": "trunc', encoding='utf-8')
        name, results = _run_one_dataset_fe(str(path))
        assert name == 'truncated'
        assert results['error_type'] == 'ValidationError'

    def test_the_worker_is_picklable(self):
        assert pickle.loads(pickle.dumps(_run_one_dataset_fe)) is _run_one_dataset_fe


@pytest.fixture(scope="module")
def synthetic_runs(tmp_path_factory):
    """Empirical and FE results of two synthetic datasets, and their folder."""
    folder = tmp_path_factory.mktemp('fe_datasets')
    _write(folder, 'alpha', _dataset({'ilss': [1.0, 0.9, 0.8],
                                      'shear_modulus': [1.0, 0.97, 0.93]}))
    _write(folder, 'beta', _dataset({'compression_strength': [1.0, 0.88, 0.75]},
                                    ply_angles=[0, 90, 90, 0]))
    return str(folder), run_all_datasets(str(folder)), run_all_datasets_fe(str(folder))


class TestRunAllDatasetsFe:
    def test_shape_follows_the_empirical_run(self, synthetic_runs):
        _, results, fe_results = synthetic_runs
        assert list(fe_results) == list(results) == ['alpha', 'beta']
        assert set(fe_results['alpha']) == {'ilss', 'shear_modulus'}
        assert set(fe_results['beta']) == {'compression_strength'}
        for ds in fe_results.values():
            for entry in ds.values():
                assert entry['mae'] >= 0.0 and entry['n_points'] == 2

    def test_parallel_matches_serial(self, synthetic_runs):
        folder, _, fe_results = synthetic_runs
        assert run_all_datasets_fe(folder, n_jobs=2) == fe_results

    def test_summarize_mae_reads_it(self, synthetic_runs):
        _, _, fe_results = synthetic_runs
        summary = summarize_mae(fe_results)
        assert summary['n_entries'] == 3 and summary['n_points'] == 6

    def test_category_summary_beside_the_empirical_pipeline(self, synthetic_runs):
        _, results, fe_results = synthetic_runs
        summary = summarize_fe_mae(fe_results, results)
        assert summary['overall'] == summarize_mae(fe_results)
        modulus, strength = summary['modulus'], summary['strength']
        assert (modulus['n_entries'], modulus['n_points']) == (1, 2)
        assert (strength['n_entries'], strength['n_points']) == (2, 4)
        assert modulus['fe_mae'] == fe_results['alpha']['shear_modulus']['mae']
        assert modulus['reference_mae'] == results['alpha']['shear_modulus']['mae']
        assert strength['fe_mae'] == pytest.approx(
            (fe_results['alpha']['ilss']['mae']
             + fe_results['beta']['compression_strength']['mae']) / 2)
        assert strength['reference_mae'] == pytest.approx(
            (results['alpha']['ilss']['mae']
             + results['beta']['compression_strength']['mae']) / 2)

    def test_summary_of_nothing(self):
        summary = summarize_fe_mae({'only_toughness': {}}, {})
        assert summary['overall']['n_entries'] == 0
        assert summary['modulus']['n_entries'] == 0
        assert summary['strength']['n_entries'] == 0

    def test_summary_skips_failed_datasets_and_entries(self):
        fe_results = {
            'broken': {'error': 'x', 'error_type': 'ValidationError'},
            'partial': {'ilss': {'error': 'boom', 'error_type': 'ValueError'},
                        'shear_strength': {'mae': 10.0, 'n_points': 3,
                                           'loading': 'shear'}},
        }
        summary = summarize_fe_mae(fe_results, {})
        assert summary['strength']['n_entries'] == 1
        assert summary['strength']['fe_mae'] == 10.0
        # No empirical entry to compare with.
        assert summary['strength']['reference_mae'] != summary['strength']['reference_mae']


class TestReport:
    def test_the_fe_section_follows_the_others(self, synthetic_runs, tmp_path):
        _, results, fe_results = synthetic_runs
        _, md_path = generate_master_report(
            results, output_dir=str(tmp_path), fe_results=fe_results)
        text = open(md_path, encoding='utf-8').read()
        head, marker, tail = text.partition(
            '## FE path (stiffness and ultimate load)')
        assert marker
        assert '## Overall MAE' in head and '## FE path' not in head
        summary = summarize_fe_mae(fe_results, results)
        assert (f"- Property-weighted: **"
                f"{summary['overall']['property_weighted_mae']:.2f}%** "
                f"(n=3 paper-property entries)") in tail
        assert (f"- Moduli: **{summary['modulus']['fe_mae']:.2f}%** "
                f"property-weighted over 1 entries (CLT: "
                f"{summary['modulus']['reference_mae']:.2f}%)") in tail
        assert "- Strengths: **" in tail and "(empirical Judd-Wright: " in tail
        assert "solver's default strength rule" in tail
        assert "Not in the overall MAE above." in tail
        assert "is the ultimate load, as in the test" in tail and "maximum stress" in tail
        assert "short beam (Tsai-Wu, interior elements)" in tail
        fe, emp = fe_results['alpha']['ilss'], results['alpha']['ilss']
        assert (f"| alpha | ilss | ilss | 2 | {fe['mae']:.2f} | "
                f"{emp['mae']:.2f} |") in tail
        assert "| beta | compression_strength | compression | 2 |" in tail

    def test_the_report_is_unchanged_without_fe_results(self, synthetic_runs, tmp_path):
        _, results, fe_results = synthetic_runs
        plain_dir, fe_dir = tmp_path / 'plain', tmp_path / 'fe'
        plain_dir.mkdir()
        fe_dir.mkdir()
        _, plain = generate_master_report(results, output_dir=str(plain_dir))
        _, with_fe = generate_master_report(
            results, output_dir=str(fe_dir), fe_results=fe_results)
        plain_text = open(plain, encoding='utf-8').read()
        assert 'FE path' not in plain_text
        assert open(with_fe, encoding='utf-8').read().startswith(plain_text)

    def test_error_rows(self, synthetic_runs, tmp_path):
        _, results, fe_results = synthetic_runs
        fe_results = dict(fe_results)
        fe_results['alpha'] = dict(fe_results['alpha'],
                                   ilss={'error': 'boom', 'error_type': 'ValueError'})
        fe_results['zeta'] = {'error': 'unreadable', 'error_type': 'ValidationError'}
        _, md_path = generate_master_report(
            results, output_dir=str(tmp_path), fe_results=fe_results)
        text = open(md_path, encoding='utf-8').read()
        assert "| alpha | ilss | - | - | ERROR | - |" in text
        assert "| zeta | LOAD ERROR | - | - | - | - |" in text

    def test_no_section_for_results_without_entries(self, synthetic_runs, tmp_path):
        _, results, _ = synthetic_runs
        _, md_path = generate_master_report(
            results, output_dir=str(tmp_path), fe_results={'alpha': {}})
        assert 'FE path' not in open(md_path, encoding='utf-8').read()


class TestCli:
    def test_fe_flag_adds_the_summary_and_the_section(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, results, fe_results = synthetic_runs
        assert main(['--datasets', folder, '--output-dir', str(tmp_path), '--fe']) == 0
        printed = capsys.readouterr().out
        summary = summarize_fe_mae(fe_results, results)
        assert "Running the FE solver against the datasets..." in printed
        assert "FE path (stiffness and ultimate load; not in the overall MAE):" in printed
        assert (f"FE MAE (property-weighted): "
                f"{summary['overall']['property_weighted_mae']:.2f}%  "
                f"(n=3 paper-property entries)") in printed
        assert "Moduli:    FE " in printed and "Strengths: FE " in printed
        text = (tmp_path / 'validation_detail_report.md').read_text(encoding='utf-8')
        assert '## FE path (stiffness and ultimate load)' in text

    def test_without_the_flag_nothing_changes(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, _, _ = synthetic_runs
        assert main(['--datasets', folder, '--output-dir', str(tmp_path)]) == 0
        assert "FE" not in capsys.readouterr().out
        text = (tmp_path / 'validation_detail_report.md').read_text(encoding='utf-8')
        assert 'FE path' not in text

    def test_fe_errors_are_printed_unless_quiet(self, tmp_path, capsys):
        from validate_porosity_cli import main
        ds = _dataset({'ilss': [1.0, 0.9, 0.8], 'shear_modulus': [1.0, 0.97, 0.93]})
        ds['properties']['ilss']['normalized_values'] = [1.0]
        folder = tmp_path / 'ds'
        folder.mkdir()
        _write(folder, 'bad', ds)
        assert main(['--datasets', str(folder), '--output-dir', str(tmp_path), '--fe']) == 0
        assert "[FE ERROR] bad / ilss: 3 void contents for 1 values." \
            in capsys.readouterr().out
        assert main(['--datasets', str(folder), '--output-dir', str(tmp_path),
                     '--fe', '--quiet']) == 0
        assert "[FE ERROR]" not in capsys.readouterr().out


class TestEmpiricalStrengthRule:
    """The two strength rules through the validation runner: the calibrated
    one (the default) against the stiffness heuristic
    (``validate_porosity --fe-strength``)."""

    @pytest.mark.parametrize("prop", sorted(set(_FE_PROPERTY_LOADING) - _MODULUS_PROPS))
    def test_a_strength_follows_the_calibrated_law(self, prop):
        """On a UD laminate with a uniform field the FE strength, whose first
        failure is its last, loses what the law of the governing ply strength loses: the
        coupon law itself where one stress component acts, and within 1.1 %
        of it in the short beam, whose shear comes with bending stresses.
        The heuristic is up to 36 % off."""
        ds = _dataset()
        heuristic = predict_fe(ds, prop, VP, 'stiffness')
        rule = predict_fe(ds, prop, VP)
        assert predict_fe(ds, prop, VP, 'empirical') == rule
        assert rule[0] == 1.0
        assert rule[1] < heuristic[1] and rule[2] < heuristic[2]
        coupon, _ = predict_strength(ds, prop, VP)
        assert rule == pytest.approx(coupon, rel=1.1e-2 if prop == 'ilss' else 1e-6)

    @pytest.mark.parametrize("prop", sorted(_MODULUS_PROPS))
    def test_a_modulus_does_not_depend_on_it(self, prop):
        ds = _dataset()
        assert predict_fe(ds, prop, VP, 'stiffness') == predict_fe(ds, prop, VP)

    def test_entries_record_the_rule(self, tmp_path):
        ds = _dataset({'ilss': [1.0, 0.9, 0.8], 'shear_modulus': [1.0, 0.97, 0.93]})
        path = _write(tmp_path, 'syn', ds)
        _, results = _run_one_dataset_fe(path)
        _, heuristic = _run_one_dataset_fe(path, 'stiffness')
        assert {e['strength_degradation'] for e in results.values()} == {'empirical'}
        assert {e['strength_degradation'] for e in heuristic.values()} == {'stiffness'}
        assert results['ilss']['predicted'] == predict_fe(ds, 'ilss', VP, 'empirical')
        assert results['ilss']['mae'] < heuristic['ilss']['mae']
        assert results['shear_modulus']['predicted'] == heuristic['shear_modulus']['predicted']

    def test_run_all_serial_and_parallel(self, synthetic_runs):
        folder, _, default = synthetic_runs
        rule = run_all_datasets_fe(folder, strength_degradation='stiffness')
        assert run_all_datasets_fe(folder, n_jobs=2, strength_degradation='stiffness') == rule
        assert run_all_datasets_fe(folder, strength_degradation='empirical') == default
        assert fe_strength_degradation(rule) == 'stiffness'
        assert fe_strength_degradation(default) == 'empirical'
        assert rule['alpha']['ilss']['mae'] > default['alpha']['ilss']['mae']
        assert rule['beta']['compression_strength']['mae'] > \
            default['beta']['compression_strength']['mae']
        with pytest.raises(ValueError, match="Unknown strength_degradation 'sqrt'"):
            run_all_datasets_fe(folder, strength_degradation='sqrt')

    def test_the_rule_of_results_without_it(self):
        """Results of a run before the option (or with nothing to read)
        used the stiffness rule, not today's default."""
        assert fe_strength_degradation({}) == 'stiffness'
        assert fe_strength_degradation({'a': {'error': 'x', 'error_type': 'E'}}) == 'stiffness'
        assert fe_strength_degradation({'a': {}, 'b': {'ilss': {'mae': 1.0}}}) == 'stiffness'
        assert fe_strength_degradation(
            {'a': {'error': 'x', 'error_type': 'E'},
             'b': {'ilss': {'strength_degradation': 'empirical'}}}) == 'empirical'

    def test_the_report_says_which_rule(self, synthetic_runs, tmp_path, monkeypatch):
        import validation.validate_all as va
        folder, results, rule = synthetic_runs
        heuristic = run_all_datasets_fe(folder, strength_degradation='stiffness')
        notes: dict = {}
        emit = va._emit_parity_png

        def spy(points, path, title, note, label):
            notes[os.path.basename(path)] = note
            return emit(points, path, title, note, label)

        monkeypatch.setattr(va, '_emit_parity_png', spy)
        _, md_path = generate_master_report(
            results, output_dir=str(tmp_path), fe_results=rule)
        tail = open(md_path, encoding='utf-8').read().partition(
            '## FE path (stiffness and ultimate load)')[2]
        assert "`strength_degradation='empirical'`" in tail
        assert "not an independent check" in tail
        assert "sqrt(stiffness retention)" not in tail
        # The FE parity figure carries the rule in its own header.
        assert "strength_degradation='empirical'" in notes[va.PARITY_PNG_FE]
        assert "heuristic" not in notes[va.PARITY_PNG_FE]
        generate_master_report(results, output_dir=str(tmp_path), fe_results=heuristic)
        assert "sqrt(stiffness retention) heuristic" in notes[va.PARITY_PNG_FE]
        assert "rows test that heuristic" in open(md_path, encoding='utf-8').read()
        summary = summarize_fe_mae(rule, results)
        assert f"- Strengths: **{summary['strength']['fe_mae']:.2f}%**" in tail
        assert summary['strength']['fe_mae'] < \
            summarize_fe_mae(heuristic, results)['strength']['fe_mae']
        assert summary['modulus'] == summarize_fe_mae(heuristic, results)['modulus']

    def test_cli_option(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, results, _ = synthetic_runs
        assert main(['--datasets', folder, '--output-dir', str(tmp_path), '--fe',
                     '--fe-strength', 'stiffness']) == 0
        printed = capsys.readouterr().out
        rule = run_all_datasets_fe(folder, strength_degradation='stiffness')
        summary = summarize_fe_mae(rule, results)
        assert ("FE path (stiffness and ultimate load; not in the overall MAE; "
                "ply strengths by the stiffness heuristic):") in printed
        assert f"Strengths: FE {summary['strength']['fe_mae']:.2f}%" in printed
        text = (tmp_path / 'validation_detail_report.md').read_text(encoding='utf-8')
        assert "`strength_degradation='stiffness'`" in text
        # Naming the default is the plain --fe run.
        assert main(['--datasets', folder, '--output-dir', str(tmp_path), '--fe',
                     '--fe-strength', 'empirical']) == 0
        assert "stiffness heuristic" not in capsys.readouterr().out

    def test_cli_option_needs_the_fe_run(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, _, _ = synthetic_runs
        with pytest.raises(SystemExit) as exc:
            main(['--datasets', folder, '--output-dir', str(tmp_path),
                  '--fe-strength', 'empirical'])
        assert exc.value.code == 2
        assert "--fe-strength sets the strength rule of the FE run: give --fe." \
            in capsys.readouterr().err
        with pytest.raises(SystemExit):
            main(['--datasets', folder, '--fe', '--fe-strength', 'sqrt'])

    @pytest.mark.skipif(
        os.environ.get("POROSITY_FE_VALIDATION") != "1",
        reason="set POROSITY_FE_VALIDATION=1 to run the FE solver over every "
               "bundled dataset (about a minute)")
    def test_headline_pinned(self):
        """The numbers the README and the validation docs quote: the FE strengths at
        the ultimate load, 12.40 % against 12.81 % for the empirical solver."""
        results = run_all_datasets(DATASETS)
        fe_results = run_all_datasets_fe(DATASETS)
        summary = summarize_fe_mae(fe_results, results)
        overall = summary['overall']
        assert (overall['n_entries'], overall['n_points']) == (59, 439)
        assert overall['property_weighted_mae'] == pytest.approx(10.428, abs=0.005)
        assert overall['point_weighted_mae'] == pytest.approx(13.399, abs=0.005)
        assert summary['modulus']['fe_mae'] == pytest.approx(6.577, abs=0.005)
        assert summary['strength']['fe_mae'] == pytest.approx(12.403, abs=0.005)
        assert not any('error' in entry for ds in fe_results.values()
                       for entry in ds.values())

    @pytest.mark.skipif(
        os.environ.get("POROSITY_FE_VALIDATION") != "1",
        reason="set POROSITY_FE_VALIDATION=1 to run the FE solver over every "
               "bundled dataset (about a minute)")
    def test_first_ply_headline_pinned(self):
        """The numbers the failure theory page and the Established page quote for the
        first ply failure: the FE strengths at 13.04 % against 21.16 % under the
        stiffness heuristic and 12.81 % for the empirical solver."""
        results = run_all_datasets(DATASETS)
        fe_results = run_all_datasets_fe(DATASETS, ultimate=False)
        summary = summarize_fe_mae(fe_results, results)
        overall = summary['overall']
        assert (overall['n_entries'], overall['n_points']) == (59, 439)
        assert overall['property_weighted_mae'] == pytest.approx(10.848, abs=0.005)
        assert overall['point_weighted_mae'] == pytest.approx(13.751, abs=0.005)
        assert summary['modulus']['fe_mae'] == pytest.approx(6.577, abs=0.005)
        assert summary['strength']['n_entries'] == 39
        assert summary['strength']['fe_mae'] == pytest.approx(13.038, abs=0.005)
        assert summary['strength']['reference_mae'] == pytest.approx(12.812, abs=0.005)
        per_property: dict = {}
        for entries in fe_results.values():
            for prop, entry in entries.items():
                per_property.setdefault(prop, []).append(entry['mae'])
        assert {prop: round(sum(v) / len(v), 1) for prop, v in per_property.items()
                if prop not in _MODULUS_PROPS} == {
            'compression_strength': 14.1, 'ilss': 15.2, 'shear_strength': 7.8,
            'tensile_strength': 12.5, 'transverse_tensile_strength': 9.1}
        assert not any('error' in entry for ds in fe_results.values()
                       for entry in ds.values())


class TestLarc04Criterion:
    """``failure_criterion='larc04'`` through the validation runner
    (``validate_porosity --fe-criterion``)."""

    def test_compression_is_a_prediction_from_the_shear_law(self, monkeypatch):
        """On a UD laminate the predicted compressive strength does not
        move with the coefficient fitted to compression data."""
        from porosity_fe import Calibration
        ds = _dataset()
        before = predict_fe(ds, 'compression_strength', VP, 'empirical', 'larc04')
        fitted = predict_fe(ds, 'compression_strength', VP, 'empirical')
        assert before[0] == 1.0 and 1.0 < before[2] / fitted[2] < 1.08
        monkeypatch.setitem(Calibration.JUDD_WRIGHT_ALPHA_QI, 'compression', 1.0)
        assert predict_fe(ds, 'compression_strength', VP, 'empirical', 'larc04') == \
            pytest.approx(before, rel=1e-9)
        assert predict_fe(ds, 'compression_strength', VP, 'empirical')[2] > 1.1 * fitted[2]

    def test_runner_records_it(self, synthetic_runs):
        folder, _, default = synthetic_runs
        run = run_all_datasets_fe(folder, strength_degradation='empirical',
                                  failure_criterion='larc04')
        assert fe_failure_criterion(run) == 'larc04'
        assert fe_strength_degradation(run) == 'empirical'
        assert fe_failure_criterion(default) == 'max_stress'
        assert fe_failure_criterion(run_all_datasets_fe(folder, ultimate=False)) == 'tsai_wu'
        assert fe_failure_criterion({}) == 'tsai_wu'
        assert run['alpha']['shear_modulus']['predicted'] == \
            default['alpha']['shear_modulus']['predicted']
        with pytest.raises(ValueError, match="Unknown failure_criterion 'puck'"):
            run_all_datasets_fe(folder, failure_criterion='puck')

    def test_report_and_cli(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, _, _ = synthetic_runs
        assert main(['--datasets', folder, '--output-dir', str(tmp_path), '--fe',
                     '--fe-strength', 'empirical', '--fe-criterion', 'larc04']) == 0
        assert "not in the overall MAE; criterion larc04):" in capsys.readouterr().out
        text = (tmp_path / 'validation_detail_report.md').read_text(encoding='utf-8')
        assert "(LaRC04, interior elements)" in text and "Tsai-Wu" not in text
        assert "no coefficient fitted to compression data enters it" in text
        assert main(['--datasets', folder, '--output-dir', str(tmp_path), '--fe',
                     '--fe-criterion', 'hashin']) == 0
        text = (tmp_path / 'validation_detail_report.md').read_text(encoding='utf-8')
        assert "(Hashin, interior elements)" in text and "kinking" not in text
        with pytest.raises(SystemExit) as exc:
            main(['--datasets', folder, '--fe-criterion', 'larc04'])
        assert exc.value.code == 2
        assert "--fe-criterion sets the failure criterion of the FE run: give --fe." \
            in capsys.readouterr().err

    @pytest.mark.skipif(
        os.environ.get("POROSITY_FE_VALIDATION") != "1",
        reason="set POROSITY_FE_VALIDATION=1 to run the FE solver over the "
               "bundled compression datasets")
    def test_compression_datasets_pinned(self):
        """The numbers the docs quote: 12.8 % over the four compression
        datasets with no coefficient fitted to compression data, where the
        compression one gives 14.1 % in the FE path (Tsai-Wu) and 14.1 % in the
        empirical solver."""
        def errors(ultimate):
            return {name: _run_one_dataset_fe(
                os.path.join(DATASETS, f'{name}.json'), 'empirical', 'larc04',
                ultimate)[1]['compression_strength']['mae']
                for name in ('cinquin_2007_qi', 'elhajjar_2025', 'nettles_2013', 'uhl_1988')}

        first, last = errors(False), errors(True)
        assert {k: round(v, 1) for k, v in first.items()} == {
            'cinquin_2007_qi': 16.1, 'elhajjar_2025': 11.4, 'nettles_2013': 19.3,
            'uhl_1988': 4.5}
        assert round(sum(first.values()) / 4, 1) == 12.8
        assert round(sum(last.values()) / 4, 1) == 12.9


class TestUltimateLoad:
    """The coupon strengths at the load the failures end at (the default), against
    those at the first ply failure (``validate_porosity --fe-first-ply``)."""

    def test_only_a_laminate_that_cracks_first_changes(self, monkeypatch):
        """The unidirectional laminate breaks at its first failure; in a
        cross-ply the fibres, not the 90 degree plies, set the retention. With
        the coefficients in use the two keep nearly the same share; a higher
        one across the fibres parts them, and leaves the ultimate load alone."""
        from porosity_fe import Calibration
        ds = _dataset()
        ud = [predict_fe(ds, 'tensile_strength', VP, 'empirical', 'max_stress', ult)
              for ult in (False, True)]
        assert ud[1] == pytest.approx(ud[0], rel=1e-3)
        n = len(ds['material']['ply_angles'])
        ds['material']['ply_angles'] = ([0, 90, 90, 0] * n)[:n]

        def both():
            return [predict_fe(ds, 'tensile_strength', VP, 'empirical', 'max_stress', ult)
                    for ult in (False, True)]

        first, last = both()
        assert last[2] > 1.005 * first[2] and last[2] == pytest.approx(ud[1][2], rel=0.02)
        monkeypatch.setitem(Calibration.JUDD_WRIGHT_ALPHA_QI, 'transverse_tension', 10.0)
        weaker, same = both()
        assert same == pytest.approx(last, rel=1e-3)
        assert same[2] > 1.05 * weaker[2]

    def test_runner_report_and_cli(self, synthetic_runs, tmp_path, capsys):
        from validate_porosity_cli import main
        folder, _, default = synthetic_runs
        assert run_all_datasets_fe(folder, ultimate=True) == default
        first = run_all_datasets_fe(folder, ultimate=False)
        assert fe_ultimate(default) and not fe_ultimate(first) and not fe_ultimate({})
        # The interlaminar shear strength and the moduli do not depend on it.
        assert first['alpha'] == default['alpha']
        report = tmp_path / 'validation_detail_report.md'
        run = ['--datasets', folder, '--output-dir', str(tmp_path), '--fe']
        printed = {}
        for option in ('--fe-first-ply', '--fe-ultimate'):
            assert main([*run, option]) == 0
            printed[option] = capsys.readouterr().out, report.read_text(encoding='utf-8')
        out, text = printed['--fe-first-ply']
        assert "FE path (stiffness and first-ply failure; not in the overall MAE):" in out
        assert '## FE path (stiffness and first-ply failure)' in text
        assert "A strength is the FE first-ply-failure load (Tsai-Wu, interior elements)" in text
        assert "ultimate load" not in text.partition('## FE path')[2]
        # Naming the default is the plain --fe run.
        assert main(run) == 0
        assert capsys.readouterr().out == printed['--fe-ultimate'][0]
        assert report.read_text(encoding='utf-8') == printed['--fe-ultimate'][1]

    @pytest.mark.parametrize('options, words', [
        (['--fe-ultimate'], "--fe-ultimate sets the strengths of the FE run: give --fe."),
        (['--fe-first-ply'], "--fe-first-ply sets the strengths of the FE run: give --fe."),
        (['--fe', '--fe-first-ply', '--fe-ultimate'], "not allowed with argument"),
        (['--fe', '--fe-criterion', 'tsai_wu'], "add --fe-first-ply")])
    def test_options_that_do_not_go_together(self, synthetic_runs, options, words, capsys):
        from validate_porosity_cli import main
        with pytest.raises(SystemExit) as exc:
            main(['--datasets', synthetic_runs[0], *options])
        assert exc.value.code == 2
        assert words in ' '.join(capsys.readouterr().err.split())

    @pytest.mark.skipif(
        os.environ.get("POROSITY_FE_VALIDATION") != "1",
        reason="set POROSITY_FE_VALIDATION=1 to run the FE solver over the "
               "bundled tension datasets")
    def test_tension_datasets_pinned(self):
        """The numbers the docs quote: 12.5 % at first-ply failure, 8.9 % at
        the ultimate load, from the three laminates that crack early."""
        errors = {}
        for name in ('elhajjar_2025', 'liu_2018', 'liu_2018_md', 'olivier_1995_r922',
                     'olivier_1995_t2h', 'rojek_2019', 'tang_1987'):
            _, entries = _run_one_dataset_fe(
                os.path.join(DATASETS, f'{name}.json'))
            errors[name] = round(entries['tensile_strength']['mae'], 1)
        assert errors == {'elhajjar_2025': 8.3, 'liu_2018': 7.4, 'liu_2018_md': 6.4,
                          'olivier_1995_r922': 8.7, 'olivier_1995_t2h': 16.1,
                          'rojek_2019': 11.6, 'tang_1987': 4.1}
        assert sum(errors.values()) / 7 == pytest.approx(8.95, abs=0.02)


class TestBundledDatasets:
    def test_liu_2018_pinned(self):
        """A bundled dataset end to end: UD tension and transverse tension,
        strength and modulus (16 FE solves)."""
        path = os.path.join(DATASETS, 'liu_2018.json')
        _, fe = _run_one_dataset_fe(path)
        assert {k: v['mae'] for k, v in fe.items()} == pytest.approx({
            'tensile_strength': 7.368, 'tensile_modulus': 3.722,
            'transverse_tensile_strength': 4.456,
            'transverse_tensile_modulus': 0.273}, abs=0.005)
        data = load_dataset(path)
        clt = predict_modulus(data, 'tensile_modulus',
                              data['properties']['tensile_modulus']['void_content_pct'])
        assert fe['tensile_modulus']['predicted'] == pytest.approx(clt, abs=1e-4)

    @pytest.mark.skipif(
        os.environ.get("POROSITY_FE_VALIDATION") != "1",
        reason="set POROSITY_FE_VALIDATION=1 to run the FE solver over every "
               "bundled dataset (about a minute)")
    def test_headline_pinned(self):
        """The numbers of the README and the validation docs for the
        stiffness heuristic (the default rule's are pinned above)."""
        results = run_all_datasets(DATASETS)
        fe_results = run_all_datasets_fe(DATASETS, strength_degradation='stiffness',
                                         ultimate=False)
        summary = summarize_fe_mae(fe_results, results)
        overall = summary['overall']
        assert (overall['n_entries'], overall['n_points']) == (59, 439)
        assert overall['property_weighted_mae'] == pytest.approx(16.218, abs=0.005)
        assert overall['point_weighted_mae'] == pytest.approx(23.980, abs=0.005)
        assert summary['modulus']['n_entries'] == 20
        assert summary['modulus']['fe_mae'] == pytest.approx(6.577, abs=0.005)
        assert summary['modulus']['reference_mae'] == pytest.approx(6.641, abs=0.005)
        assert summary['strength']['n_entries'] == 39
        assert summary['strength']['fe_mae'] == pytest.approx(21.162, abs=0.005)
        assert summary['strength']['reference_mae'] == pytest.approx(12.812, abs=0.005)
        # Toughness-only datasets have no FE entry and no error.
        assert fe_results['hakim_2017'] == {}
        assert not any('error' in entry for ds in fe_results.values()
                       for entry in ds.values())
