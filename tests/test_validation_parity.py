"""Parity plots of the validation report: predicted against measured."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import validation.validate_all as va

DATASETS = Path(va.__file__).resolve().parent / 'datasets'


def _entry(vp, measured, predicted, baseline=None, **extra):
    entry = {'vp_pcts': list(vp), 'experimental': list(measured),
             'predicted': list(predicted), 'mae': 1.0, 'n_points': len(vp), **extra}
    if baseline is not None:
        entry['baseline'] = list(baseline)
    return entry


@pytest.fixture
def results():
    return {
        'paper_b': {
            'ilss': _entry([0.0, 2.0, 4.0], [1.0, 0.90, 0.80], [1.0, 0.99, 0.60],
                           [True, False, False]),
            'tensile_strength': {'skipped': 'no model'},
            'G_Ic': _entry([0.0, 3.0], [1.0, 0.70], [1.0, 0.84], [True, False],
                           category='toughness'),
        },
        'paper_a': {
            'ilss': _entry([1.0, 5.0], [1.0, 0.50], [1.0, 0.55], [True, False]),
            # A measured point at the baseline that is not 1 is scored.
            'compression_strength': _entry([0.0, 0.0, 2.0], [1.0, 0.98, 0.90],
                                           [1.0, 1.0, 0.90], [True, False, False]),
            'odd_property': _entry([1.0], [0.9], [0.9], [False]),
            'flexural_modulus': {'error': 'boom', 'error_type': 'RuntimeError'},
        },
        'broken': {'error': 'bad schema', 'error_type': 'ValidationError'},
    }


class TestParityPoints:
    def test_scored_points_by_property_in_panel_order(self, results):
        points = va.parity_points(results)
        assert list(points) == ['compression_strength', 'ilss', 'G_Ic', 'odd_property']
        ilss = points['ilss']
        assert ilss == {'dataset': ['paper_a', 'paper_b', 'paper_b'],
                        'vp_pct': [5.0, 2.0, 4.0],
                        'measured': [0.50, 0.90, 0.80],
                        'predicted': [0.55, 0.99, 0.60]}
        assert points['compression_strength']['measured'] == [0.98, 0.90]

    def test_toughness_filter(self, results):
        assert list(va.parity_points(results, toughness=True)) == ['G_Ic']
        assert 'G_Ic' not in va.parity_points(results, toughness=False)

    def test_entries_without_the_mask_drop_the_exact_anchor(self):
        res = {'p': {'ilss': _entry([0.0, 2.0, 4.0], [1.0, 1.0, 0.8], [1.0, 0.97, 0.85])}}
        points = va.parity_points(res)['ilss']
        # (1, 1) is the anchor; a measured 1 predicted at 0.97 is a data point.
        assert points['measured'] == [1.0, 0.8] and points['vp_pct'] == [2.0, 4.0]

    def test_a_property_with_only_anchors_is_left_out(self):
        res = {'p': {'ilss': _entry([0.0], [1.0], [1.0], [True])}}
        assert va.parity_points(res) == {}


class TestParityStatistics:
    def test_values(self, results):
        stats = va.parity_statistics(va.parity_points(results)['ilss'])
        errors = [10.0, 10.0, 25.0]            # paper_a; paper_b: 0.99 / 0.9, 0.6 / 0.8
        assert stats['mae'] == pytest.approx(sum(errors) / 3)
        assert stats['mae'] == pytest.approx(
            va.compute_mae([0.55, 0.99, 0.60], [0.50, 0.90, 0.80]))
        assert stats['n_points'] == 3 and stats['n_datasets'] == 2
        assert stats['worst_dataset'] == 'paper_b'
        assert stats['worst_mae'] == pytest.approx(17.5)
        assert stats['dataset_mae'] == pytest.approx((10.0 + 17.5) / 2)
        # 10 % is on the edge of the band up to round-off; 25 % is outside.
        assert stats['within_band'] in (pytest.approx(1 / 3), pytest.approx(2 / 3))

    def test_within_band(self):
        points = {'dataset': ['a'] * 4, 'vp_pct': [1.0] * 4,
                  'measured': [1.0, 1.0, 1.0, 0.5], 'predicted': [1.05, 0.95, 1.2, 0.52]}
        stats = va.parity_statistics(points)
        assert stats['within_band'] == pytest.approx(0.75)
        assert stats['n_datasets'] == 1 and stats['worst_dataset'] == 'a'
        assert stats['dataset_mae'] == pytest.approx(stats['mae'])


class TestParityFigures:
    def test_files_written(self, results, tmp_path):
        written = va.generate_parity_plots(results, str(tmp_path))
        assert [Path(p).name for p in written] == [va.PARITY_PNG_EMPIRICAL,
                                                   va.PARITY_PNG_TOUGHNESS]
        for path in written:
            assert Path(path).stat().st_size > 10_000
        fe = {'paper_a': {'ilss': results['paper_a']['ilss']}}
        written = va.generate_parity_plots(results, str(tmp_path), fe_results=fe)
        assert [Path(p).name for p in written][-1] == va.PARITY_PNG_FE

    def test_nothing_to_plot(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        res = {'broken': {'error': 'bad schema', 'error_type': 'ValidationError'},
               'p': {'ilss': {'error': 'boom', 'error_type': 'RuntimeError'}}}
        assert va.generate_parity_plots(res) == []
        assert not list(tmp_path.glob('validation_parity_*.png'))

    def test_defaults_to_the_current_directory(self, results, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        written = va.generate_parity_plots({'p': {'ilss': results['paper_a']['ilss']}})
        assert [Path(p).parent for p in written] == [tmp_path]

    def test_panel_draws_the_line_the_band_and_the_points(self, results):
        import matplotlib
        import matplotlib.pyplot as plt
        points = va.parity_points(results)['ilss']
        fig, ax = plt.subplots()
        va._parity_panel(ax, points, 'Interlaminar shear strength',
                         matplotlib.colors.Normalize(0.0, 5.0))
        (line,) = ax.lines
        x, y = line.get_data()
        np.testing.assert_array_equal(x, y)                     # the 1:1 line
        assert ax.get_xlim() == ax.get_ylim()
        lo, hi = ax.get_xlim()
        assert lo < 0.5 and hi > 1.0                            # every point inside
        scatter = [c for c in ax.collections
                   if isinstance(c, matplotlib.collections.PathCollection)]
        offsets = scatter[0].get_offsets()
        assert sorted(map(tuple, offsets.tolist())) == sorted(
            zip(points['measured'], points['predicted'], strict=True))
        assert ax.get_title(loc='left') == 'Interlaminar shear strength'
        plt.close(fig)


class TestMasterReport:
    def test_report_writes_and_lists_the_figures(self, results, tmp_path):
        for entry in (results['paper_b']['G_Ic'],):
            entry.update(stage=['initiation'] * 2, precrack=['insert'] * 2)
        _plot, md = va.generate_master_report(results, output_dir=str(tmp_path))
        names = sorted(p.name for p in tmp_path.glob('validation_parity_*.png'))
        assert names == [va.PARITY_PNG_EMPIRICAL, va.PARITY_PNG_TOUGHNESS]
        text = Path(md).read_text(encoding='utf-8')
        assert '## Parity plots' in text
        for name in names:
            assert f'({name})' in text
        assert va.PARITY_PNG_FE not in text

    def test_opt_out(self, results, tmp_path):
        results['paper_b'].pop('G_Ic')
        _plot, md = va.generate_master_report(results, output_dir=str(tmp_path),
                                              emit_parity_pngs=False)
        assert not list(tmp_path.glob('validation_parity_*.png'))
        assert '## Parity plots' not in Path(md).read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def small_run(tmp_path_factory):
    """Two bundled datasets (strength and modulus; toughness) through both
    paths."""
    ds = tmp_path_factory.mktemp('parity_datasets')
    for name in ('stamopoulos_2016.json', 'olivier_2007.json'):
        shutil.copy(DATASETS / name, ds / name)
    return ds, va.run_all_datasets(str(ds)), va.run_all_datasets_fe(str(ds))


class TestOnDatasets:
    def test_the_mask_is_the_mae_s_own(self, small_run):
        _ds, results, fe_results = small_run
        for res in (results, fe_results):
            for ds_results in res.values():
                for entry in ds_results.values():
                    assert len(entry['baseline']) == len(entry['vp_pcts'])
                    assert sum(entry['baseline']) == entry['n_baseline_points']
                    scored = [i for i, a in enumerate(entry['baseline']) if not a]
                    assert entry['mae'] == pytest.approx(va.compute_mae(
                        [entry['predicted'][i] for i in scored],
                        [entry['experimental'][i] for i in scored]))

    def test_the_points_are_the_scored_points(self, small_run):
        _ds, results, fe_results = small_run
        strength = va.parity_points(results, toughness=False)
        summary = va.summarize_mae(results)
        measured = np.concatenate([v['measured'] for v in strength.values()])
        predicted = np.concatenate([v['predicted'] for v in strength.values()])
        assert measured.size == summary['n_points']
        assert va.compute_mae(predicted, measured) == pytest.approx(
            summary['point_weighted_mae'])
        tough = va.parity_points(results, toughness=True)
        assert sum(len(v['measured']) for v in tough.values()) == \
            va.summarize_toughness_mae(results)['n_points']
        fe = va.parity_points(fe_results)
        assert sum(len(v['measured']) for v in fe.values()) == \
            va.summarize_fe_mae(fe_results, results)['overall']['n_points']

    def test_cli_writes_the_figures(self, small_run, tmp_path, capsys):
        from validate_porosity_cli import main
        ds, _results, _fe = small_run
        out = tmp_path / 'out'
        assert main(['--datasets', str(ds), '--output-dir', str(out), '--fe',
                     '--quiet']) == 0
        names = sorted(p.name for p in out.glob('validation_parity_*.png'))
        assert names == sorted([va.PARITY_PNG_EMPIRICAL, va.PARITY_PNG_TOUGHNESS,
                                va.PARITY_PNG_FE])
        text = (out / 'validation_detail_report.md').read_text(encoding='utf-8')
        # The FE figure closes the FE section, after the empirical ones.
        assert text.index('## Parity plots') < text.index('## FE path') < \
            text.index('### Parity plot of the FE path') < \
            text.index(f'({va.PARITY_PNG_FE})')
        printed = capsys.readouterr().out
        for name in names:
            assert f"Parity: {out / name}" in printed

    def test_cli_can_skip_them(self, small_run, tmp_path):
        from validate_porosity_cli import main
        ds, _results, _fe = small_run
        out = tmp_path / 'out'
        assert main(['--datasets', str(ds), '--output-dir', str(out), '--quiet',
                     '--no-parity-plots']) == 0
        assert not list(out.glob('validation_parity_*.png'))
        assert (out / 'validation_master_report.png').exists()


def test_bundled_database_counts():
    """Every scored point of the bundled database is on a parity figure."""
    results = va.run_all_datasets(n_jobs=1)
    strength = va.parity_points(results, toughness=False)
    assert sum(len(v['measured']) for v in strength.values()) == \
        va.summarize_mae(results)['n_points']
    assert set(strength) == set(va._FE_PROPERTY_LOADING)
    tough = va.parity_points(results, toughness=True)
    assert list(tough) == ['G_Ic', 'G_IIc']
    # The JSON round trip the report's consumers rely on.
    json.dumps(strength)
