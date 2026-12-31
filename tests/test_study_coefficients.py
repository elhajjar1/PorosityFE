"""What each published study says about the empirical laws: the headline split at
the calibrated void content, the coefficient of every study, and the uncertainty
band that takes their scatter (``coef_cov='studies'``).
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm, qmc

from porosity_fe import Calibration, MATERIALS, fit_knockdown, propagate_uncertainty
from validation import validate_all as va

ROOT = Path(__file__).resolve().parents[1]
PROPERTY = {mode: prop for prop, mode in va._PROPERTY_TO_MODE.items()}


@pytest.fixture(scope='module')
def results():
    return va.run_all_datasets()


@pytest.fixture(scope='module')
def studies(results):
    return va.study_coefficients(results)


# ----------------------------------------------------------------------
# The headline within and beyond the calibrated void content
# ----------------------------------------------------------------------

class TestSplit:
    def test_by_hand(self):
        entry = {'vp_pcts': [0.0, 2.0, 5.0, 8.0], 'experimental': [1.0, 0.8, 0.5, 0.4],
                 'predicted': [1.0, 0.88, 0.5, 0.6], 'baseline': [True, False, False, False],
                 'mae': 20.0, 'n_points': 3}
        tough = dict(entry, mae=99.0)
        split = va.summarize_mae_by_range({
            'a': {'ilss': entry, 'G_Ic': tough}, 'b': {'error': 'unreadable'},
            'c': {'ilss': {'skipped': 'no model'}}})
        assert split['bound_pct'] == 5.0
        assert split['within']['property_weighted_mae'] == pytest.approx(5.0)
        assert split['beyond']['property_weighted_mae'] == pytest.approx(50.0)
        assert (split['within']['n_points'], split['beyond']['n_points']) == (2, 1)
        assert set(split['by_property']) == {'ilss'}
        assert split['by_property']['ilss']['beyond'] == {
            'mae': pytest.approx(50.0), 'n_entries': 1}

    def test_nothing_beyond(self):
        entry = {'vp_pcts': [0.0, 2.0], 'experimental': [1.0, 0.8], 'predicted': [1.0, 0.8],
                 'baseline': [True, False], 'mae': 0.0, 'n_points': 1}
        split = va.summarize_mae_by_range({'a': {'ilss': entry}})
        assert split['beyond']['n_entries'] == 0
        assert np.isnan(split['by_property']['ilss']['beyond']['mae'])
        assert va._range_report_lines({'a': {'ilss': entry}}) == []

    def test_database(self, results):
        """The README's two rows. Every scored point is on one side."""
        split = va.summarize_mae_by_range(results)
        sides = split['within'], split['beyond']
        assert [s['n_entries'] for s in sides] == [57, 40]
        assert [s['n_points'] for s in sides] == [275, 164]
        assert sum(s['n_points'] for s in sides) == va.summarize_mae(results)['n_points']
        assert [round(s['property_weighted_mae'], 1) for s in sides] == [7.5, 18.9]
        rows = re.findall(r'^\| (?:Up to 5 % voids|Beyond) \((\d+)\) \| \*\*([\d.]+)%\*\* \| (\d+)'
                          r' \| ([\d.]+)% \| ([\d.]+)% \| ([\d.]+)% \|',
                          (ROOT / 'README.md').read_text(encoding='utf-8'), re.M)
        for row, side, summary in zip(rows, ('within', 'beyond'), sides, strict=True):
            assert [float(x) for x in row] == pytest.approx(
                [summary['n_points'], summary['property_weighted_mae'], summary['n_entries']]
                + [split['by_property'][p][side]['mae'] for p in (
                    'ilss', 'compression_strength', 'transverse_tensile_strength')], abs=0.051)

    def test_checked_and_unchecked_files(self, results):
        """The README's table of the files read from the papers and of those that
        were not, and what it says of the strengths on the first."""
        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        passage = text.split('**Which files were checked against their papers.**', 1)[1]
        passage = passage.split('The two aggregations differ', 1)[0]
        named = {e['dataset'] for e in va.load_dataset_register()
                 if e['source'] in ('not checked', 'does not match')}
        assert named == set(re.findall(r'`(\w+_\d{4})`', passage))
        found = {True: {}, False: {}}
        for name, entries in results.items():
            for prop, e in entries.items():
                if prop in va._TOUGHNESS_PROPS:
                    continue
                kept = ~np.asarray(e['baseline'], dtype=bool)
                v, m, p = (np.asarray(e[k], dtype=float)[kept]
                           for k in ('vp_pcts', 'experimental', 'predicted'))
                low = v <= va.CALIBRATED_VP_PCT
                law, none = (100 * np.abs(x - m) / m for x in (p, np.ones_like(m)))
                found[name in named].setdefault(prop, []).append(
                    [law.mean()] + ([law[low].mean(), none[low].mean()] if low.any()
                                    else [np.nan, np.nan]))
        rows = re.findall(r'^\| (?:Read from the papers|H and W) \| (\d+) \| ([\d.]+)% \| '
                          r'([\d.]+)% \| ([\d.]+)% \|', passage, re.M)
        for row, side in zip(rows, (False, True), strict=True):
            values = np.array([x for entries in found[side].values() for x in entries])
            assert [float(x) for x in row] == pytest.approx(
                [len(values), *np.nanmean(values, axis=0)], abs=0.051)
        for words, prop in (('in compression', 'compression_strength'),
                            ('interlaminar shear', 'ilss'), ('in tension', 'tensile_strength'),
                            ('in-plane shear', 'shear_strength'),
                            ('transverse tension', 'transverse_tensile_strength')):
            quoted = re.search(words + r' \(([\d.]+) against ([\d.]+) %\)', passage)
            assert [float(x) for x in quoted.groups()] == pytest.approx(
                np.nanmean(np.array(found[False][prop])[:, 1:], axis=0), abs=0.051), prop

    def test_points_above_the_law(self, results):
        """'129 of the 143 measured strengths are above the law', and how far the
        others are below it."""
        above, below = 0, []
        for name, entries in results.items():
            for prop in set(entries) & set(va._PROPERTY_TO_MODE):
                e = entries[prop]
                for v, m, p in zip(e['vp_pcts'], e['experimental'], e['predicted'], strict=True):
                    if v > va.CALIBRATED_VP_PCT:
                        above += m > p
                        if m <= p:
                            below.append((round(p - m, 2), name))
        assert (above, len(below)) == (129, 14)
        assert max(below) == (0.15, 'goodwin_1997_5h')
        others = [b for b in below if b[1] != 'goodwin_1997_5h']
        assert max(others)[0] == 0.05

    def test_report(self, results):
        lines = '\n'.join(va._range_report_lines(results))
        assert '- Up to 5 % voids: **7.50%** (n=57 entries, 275 points)' in lines
        assert '| ilss | 9.12% (17) | 25.33% (16) |' in lines


# ----------------------------------------------------------------------
# The coefficient each study supports
# ----------------------------------------------------------------------

class TestCoefficients:
    @pytest.mark.parametrize('model, law', [
        ('judd_wright', lambda v: np.exp(-9.0 * v)), ('power_law', lambda v: (1 - v) ** 9.0),
        ('linear', lambda v: 1 - 9.0 * v)])
    def test_recovers_the_law(self, model, law):
        """Two points and four, with points beyond the bound that must not count."""
        for vp in ([1.0, 4.0, 9.0], [0.0, 1.0, 3.0, 5.0, 8.0]):
            y = 0.9 * law(np.array(vp) / 100)
            y[-1] = 1.0
            entry = {'vp_pcts': vp, 'experimental': y.tolist()}
            m = va.study_coefficients({'x': {'ilss': entry}, 'bad': {'error': 'no'}}, model)['ilss']
            study = m['studies']['x']
            assert study['coefficient'] == pytest.approx(9.0, rel=1e-9)
            assert study['n_points'] == len(vp) - 1 and study['max_vp_pct'] == vp[-2]
            assert (study['standard_error'] is None) == (len(vp) == 3)
            assert m['cov'] == pytest.approx(abs(9.0 / m['calibrated'] - 1.0))
            assert np.isnan(m['std'])

    def test_a_study_without_two_void_contents_is_left_out(self):
        entry = {'vp_pcts': [0.0, 7.0, 8.0], 'experimental': [1.0, 0.7, 0.6]}
        m = va.study_coefficients({'x': {'ilss': entry}})['ilss']
        assert m['studies'] == {} and np.isnan(m['mean']) and np.isnan(m['cov'])
        assert va._coefficient_report_lines({'x': {'ilss': entry}}) == []

    def test_unknown_model(self):
        with pytest.raises(ValueError, match='judd_wright'):
            va.study_coefficients({}, 'cubic')

    def test_is_the_fit_of_the_package(self, results, studies):
        e = results['bowles_1992']['ilss']
        vp, kept = np.array(e['vp_pcts']) / 100, np.array(e['experimental'])
        low = vp <= va.CALIBRATED_VP_PCT / 100
        assert not low.all()
        fit = fit_knockdown(vp[low], kept[low])
        assert studies['ilss']['studies']['bowles_1992']['coefficient'] == fit.coefficient

    def test_shipped_scatter_is_the_database_s(self, studies):
        """``Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV``. A new dataset moves it:
        update the table (it changes no knockdown) and the documentation."""
        assert Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV == {
            mode: pytest.approx(m['cov'], abs=0.0051) for mode, m in studies.items()}
        assert {mode: m['calibrated'] for mode, m in studies.items()} == \
            Calibration.JUDD_WRIGHT_ALPHA_QI

    def test_two_modes_take_the_highest_study(self, studies):
        """The owner's decision of 2026-12-30: in-plane shear and transverse
        tension are the highest coefficient that a study read from its paper
        supports, in both laws. If this fails a dataset has moved one of them: the
        coefficients are not refitted to new data without the owner's word."""
        register = {e['dataset']: e['source'] for e in va.load_dataset_register()}
        for mode, alpha, beta in (('shear', 6.0, 5.3), ('transverse_tension', 6.6, 5.7)):
            fitted = studies[mode]['studies']
            assert {register[name] for name in fitted}.isdisjoint(
                {'not checked', 'does not match'})
            name = max(fitted, key=lambda k: fitted[k]['coefficient'])
            assert name == 'stamopoulos_2016'
            assert alpha == Calibration.JUDD_WRIGHT_ALPHA_QI[mode] == \
                round(fitted[name]['coefficient'], 1)
            assert beta == Calibration.LINEAR_BETA_QI[mode]
        assert Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION == 10.0

    def test_linear_law_of_the_two(self, results):
        linear = va.study_coefficients(results, 'linear')
        for mode in ('shear', 'transverse_tension'):
            assert round(linear[mode]['studies']['stamopoulos_2016']['coefficient'], 1) == \
                Calibration.LINEAR_BETA_QI[mode]

    def test_documented_table(self, studies):
        """The table of the empirical theory page."""
        page = (ROOT / 'docs' / 'theory' / 'empirical.md').read_text(encoding='utf-8')
        page = page.split('## What each study supports', 1)[1]
        rows = re.findall(r'^\| `(\w+)` \| ([\d.]+) \| (\d+) \| (-?[\d.]+) to ([\d.]+) \| '
                          r'([\d.]+) ± ([\d.]+) \| ([\d.]+) \|', page, re.M)
        assert {r[0] for r in rows} == set(studies)
        for mode, *numbers in rows:
            m = studies[mode]
            fitted = [s['coefficient'] for s in m['studies'].values()]
            assert [float(x) for x in numbers] == pytest.approx(
                [m['calibrated'], len(fitted), min(fitted), max(fitted), m['mean'], m['std'],
                 m['cov']], abs=0.051), mode

    def test_by_how_the_voids_were_made(self, results, studies, tmp_path):
        """The second table of the empirical theory page: every entry once, over
        the coefficient in use."""
        groups = va.coefficients_by_void_origin(results)
        entries = {k: v for g in groups.values() for k, v in g['studies'].items()}
        assert entries == {(name, mode): pytest.approx(s['coefficient'] / m['calibrated'])
                           for mode, m in studies.items() for name, s in m['studies'].items()}
        assert list(groups)[-1] == 'not stated'
        page = (ROOT / 'docs' / 'theory' / 'empirical.md').read_text(encoding='utf-8')
        page = page.split('### By how the voids were made', 1)[1]
        rows = re.findall(r'^\| ([a-z ]+) \| (\d+) \| (-?[\d.]+) to ([\d.]+) \| ([\d.]+) ± ([\d.]+) \|',
                          page, re.M | re.I)
        assert [r[0].lower() for r in rows] == list(groups)
        for name, *numbers in rows:
            g = groups[name.lower()]
            v = list(g['studies'].values())
            assert [float(x) for x in numbers] == pytest.approx(
                [len(v), min(v), max(v), g['mean'], g['std']], abs=0.0051), name
        # A folder of the user's own, and a file without the block.
        assert va.coefficients_by_void_origin({'mine': results['liu_2018']}) == {}
        doc = va.load_dataset(str(ROOT / 'validation' / 'datasets' / 'liu_2018.json'))
        del doc['void_origin']
        (tmp_path / 'mine.json').write_text(json.dumps(doc), encoding='utf-8')
        assert list(va.coefficients_by_void_origin(
            {'mine': results['liu_2018']}, datasets_dir=str(tmp_path))) == ['not stated']

    def test_every_strength_dataset_says_how_its_voids_were_made(self, results):
        for name, entries in results.items():
            if set(entries) - va._TOUGHNESS_PROPS:
                origin = va.load_dataset(
                    str(ROOT / 'validation' / 'datasets' / f'{name}.json'))['void_origin']
                assert origin['method'] and origin['detail'], name

    def test_report(self, results):
        lines = '\n'.join(va._coefficient_report_lines(results))
        assert '| consolidation pressure | 22 | -0.13 to 1.52 | 0.55 | 0.39 |' in lines
        assert '| compression | 6.9 | 5.9 | 3.6 | elhajjar_2025 2.5 ± 0.8, uhl_1988 3.1 ± 0.1, ' in lines
        assert 'nettles_2013 8.8 (two points)' in lines


# ----------------------------------------------------------------------
# The band with the scatter between the studies
# ----------------------------------------------------------------------

class TestBand:
    def test_is_the_number_of_the_table(self):
        kw = dict(material='T800_epoxy', mode='shear', vp_cov=0.1, n_samples=60, method='lhs',
                  seed=3)
        a = propagate_uncertainty(0.03, coef_cov='studies', **kw)
        b = propagate_uncertainty(0.03, coef_cov=0.67, **kw)
        assert a['knockdown'] == b['knockdown'] and a['nominal'] == b['nominal']
        assert (a['coef_cov'], a['coef_cov_source']) == (0.67, 'studies')
        assert 'coef_cov_source' not in b

    @pytest.mark.parametrize('kw, words', [
        (dict(coef_cov='papers'), "or 'studies'"),
        (dict(coef_cov='studies', model='linear'), "known for the 'judd_wright' law"),
        (dict(coef_cov='studies', mode='mode_I_toughness'), "known for the 'judd_wright' law")])
    def test_refused(self, kw, words):
        with pytest.raises(ValueError, match=words):
            propagate_uncertainty(0.03, MATERIALS['T800_epoxy'], n_samples=5, **kw)

    def test_command_line(self, tmp_path):
        from porosity_fe.cli import main
        assert main(['--vp', '0.03', '--uq', '--uq-samples', '30', '--uq-coef-cov', 'studies',
                     '--configs', 'uniform_spherical', '--output-dir', str(tmp_path)]) == 0
        found = json.loads(next(tmp_path.glob('porosity_uq_*.json')).read_text())['uq']
        assert {m: u['coef_cov'] for m, u in found.items()} == \
            Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV
        with pytest.raises(SystemExit):
            main(['--uq', '--uq-coef-cov', 'wide'])

    @pytest.fixture(scope='class')
    @staticmethod
    def coverage(results, studies):
        """Share of the measured strengths up to 5 % voids inside the 5 to 95 %
        band, by mode: ``[points, default, default and strength scatter,
        'studies', 'studies' and strength scatter]``. The last two leave the
        study they are compared with out of the scatter."""
        z = norm.ppf(qmc.Sobol(3, seed=0).random(2 ** 13)).T
        s_vp, s_strength = (np.sqrt(np.log1p(c ** 2)) for c in (0.10, 0.05))

        def band(alpha, cov, vp, base, strength):
            a = alpha * np.exp(np.sqrt(np.log1p(cov ** 2)) * z[0])
            kept = np.exp(-a * (vp * np.exp(s_vp * z[1]) - base))
            return np.percentile(kept * np.exp(strength * s_strength * z[2]), [5, 95])

        table = {}
        for mode, m in studies.items():
            alpha, count = m['calibrated'], np.zeros(5)
            for name in m['studies']:
                others = np.array([s['coefficient'] for k, s in m['studies'].items() if k != name])
                left_out = np.sqrt(np.mean((others / alpha - 1.0) ** 2))
                e = results[name][PROPERTY[mode]]
                base = va.load_dataset(str(ROOT / 'validation' / 'datasets' / f'{name}.json')
                                       ).get('baseline_porosity_pct', 0.0) / 100
                for v, x, b in zip(e['vp_pcts'], e['experimental'], e['baseline'], strict=True):
                    if not b and v <= va.CALIBRATED_VP_PCT:
                        count[0] += 1
                        for i, (cov, strength) in enumerate(
                                [(0.1, 0), (0.1, 1), (left_out, 0), (left_out, 1)], start=1):
                            low, high = band(alpha, cov, v / 100, base, strength)
                            count[i] += low <= x <= high
            table[mode] = count
        return table

    def test_holds_the_studies_it_has_not_seen(self, coverage):
        total = np.sum(list(coverage.values()), axis=0)
        share = total[1:] / total[0]
        assert total[0] == 196
        assert share == pytest.approx([0.24, 0.63, 0.54, 0.75], abs=0.015)

    def test_documented_table(self, coverage):
        """The table of docs/research.md, to a point or so of sampling."""
        page = (ROOT / 'docs' / 'research.md').read_text(encoding='utf-8')
        names = {'Tension': 'tension', 'Compression': 'compression', 'In-plane shear': 'shear',
                 'Interlaminar shear': 'ilss', 'Transverse tension': 'transverse_tension'}
        rows = re.findall(r'^\| ([\w -]+) \| (\d+) \| (\d+) % \| (\d+) % \| (\d+) % \| (\d+) % \|',
                          page, re.M)
        rows = {r[0]: [float(x) for x in r[1:]] for r in rows if r[0] in names}
        assert set(rows) == set(names)
        for name, row in rows.items():
            count = coverage[names[name]]
            assert row[0] == count[0]
            assert np.array(row[1:]) / 100 == pytest.approx(
                count[1:] / count[0], abs=1.01 / count[0] + 0.005), name
