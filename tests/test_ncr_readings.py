"""Several void content readings across a panel, and the loads that set the
recommended path, in the NCR record."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema
import pytest

from porosity_fe import MATERIALS, Calibration, build_empirical_pipeline
from porosity_fe.reporting import (
    DispositionPolicy,
    _ncr_text_lines,
    build_ncr_record,
    disposition_loads,
    parse_readings,
    recommend_disposition,
    serialise_ncr_json,
    serialise_ncr_markdown,
    serialise_ncr_pdf,
)

UAI, EVAL, REPAIR, SCRAP = DispositionPolicy().paths
ALPHA = Calibration.JUDD_WRIGHT_ALPHA_QI
SCHEMA = json.loads((Path(__file__).resolve().parent.parent / 'validation' / 'schemas'
                     / 'porosity_results_schema.json').read_text())
KEPT = {'compression': 0.85, 'tension': 0.92, 'ilss': 0.75, 'shear': 0.78}


@pytest.fixture(scope='module')
def result():
    """What ``run_analysis`` returns, at 3 % voids, for one law."""
    material = MATERIALS['T800_epoxy']
    _, mesh, solver = build_empirical_pipeline(material, 0.03, ply_angles='QI')
    table = {mode: {'judd_wright': {'failure_stress': r['judd_wright']['failure_stress'],
                                    'knockdown': r['judd_wright']['knockdown']}}
             for mode, r in solver.get_all_failure_loads().items()}
    return {'config': {'material_name': 'T800_epoxy', 'n_plies': material.n_plies,
                       't_ply': material.t_ply, 'Vp': 3.0, 'distribution': 'uniform',
                       'void_shape': 'spherical', 'nx': 4, 'ny': 3, 'nz': 24, 'angles': 'QI'},
            'empirical': table, 'mesh': mesh, 'material': material}


class TestDispositionLoads:
    def test_names_the_loads_that_set_the_path(self):
        out = disposition_loads(KEPT, 3.0)
        assert [e['load'] for e in out['considered']] == ['ilss', 'shear', 'compression', 'tension']
        assert [e['governs'] for e in out['considered']] == [True, True, False, False]
        assert [e['path'] for e in out['considered']] == [SCRAP, SCRAP, REPAIR, REPAIR]
        assert out['set_by'] == 'strength' and out['governing_knockdown'] == 0.75
        assert out['statement'] == (
            'Interlaminar shear (75.0% retained) and in-plane shear (78.0% retained) set the '
            f'path. Without them the path would be: {REPAIR}.')

    def test_agrees_with_the_path_of_the_lowest_strength(self):
        for vp in (0.5, 1.5, 3.0, 7.0):
            for loads in ('all', ['tension'], ['compression', 'tension']):
                out = disposition_loads(KEPT, vp, loads=loads)
                assert out['considered'][0]['path'] == \
                    recommend_disposition(vp, out['governing_knockdown'])['path']

    def test_the_void_content_can_set_the_path_on_its_own(self):
        out = disposition_loads({'tension': 0.99}, 3.0)
        assert out['set_by'] == 'void content' and not out['considered'][0]['governs']
        assert out['statement'].startswith('The void content of 3.00% sets the path')

    def test_the_first_band_has_nothing_that_sets_it(self):
        assert disposition_loads({'tension': 0.99, 'ilss': 0.96}, 0.5)['statement'] == (
            'Every load considered stays in the first band; the lowest is '
            'interlaminar shear (96.0% retained).')

    def test_a_load_left_out_does_not_count_and_is_named(self):
        out = disposition_loads(KEPT, 3.0, loads=['compression', 'tension'])
        assert out['governing_knockdown'] == 0.85
        assert [e['load'] for e in out['left_out']] == ['ilss', 'shear']
        assert 'stated not to carry them: interlaminar shear (75.0% retained)' in out['statement']

    def test_reads_the_lowest_of_the_models_and_the_given_policy(self):
        strict = DispositionPolicy(knockdown_bounds=(0.99, 0.98, 0.97), source='house rules')
        out = disposition_loads({'tension': {'a': 0.96, 'b': 0.98}}, 0.5, policy=strict)
        assert out['considered'][0]['model'] == 'a'
        assert out['considered'][0]['path'] == SCRAP

    @pytest.mark.parametrize('loads', [[], 'tension', ['tension', 'bending']])
    def test_unknown_loads_are_refused(self, loads):
        with pytest.raises(ValueError, match="loads must be 'all' or one or more of"):
            disposition_loads(KEPT, 3.0, loads=loads)

    @pytest.mark.parametrize('vp', [-1.0, 101.0, math.nan])
    def test_an_impossible_void_content_is_refused(self, vp):
        with pytest.raises(ValueError, match='void content in percent'):
            disposition_loads(KEPT, vp)


class TestParseReadings:
    def test_numbers_and_places(self):
        assert parse_readings('2.1, 2.4%;\n corner A: 3.6 %\n,') == [
            2.1, 2.4, {'location': 'corner A', 'Vp_percent': 3.6}]
        assert parse_readings('  \n') == []

    @pytest.mark.parametrize('text, message', [
        ('2.1, high', "Cannot read 'high'"), ('corner:', "Cannot read 'corner:'"),
        ('2.1, 300', r'in \[0, 100\]; got 300'), ('nan', r'in \[0, 100\]; got nan')])
    def test_anything_else_is_refused(self, text, message):
        with pytest.raises(ValueError, match=message):
            parse_readings(text)


class TestReadings:
    READINGS = (1.2, 0.8, {'location': 'corner', 'Vp_percent': 3.6})

    def test_the_highest_reading_sets_the_path(self, result):
        ncr = build_ncr_record(result, {'readings': self.READINGS})
        block, path = ncr['nonconformance']['readings'], ncr['recommended_disposition']
        assert block['governing_location'] == 'corner'
        assert path['path'] == SCRAP == block['entries'][2]['path']
        # Judd-Wright by hand, at the reading and not at the analysis's 3 %.
        kept = [math.exp(-max(ALPHA['ilss'], ALPHA['transverse_tension']) * v / 100)
                for v in (1.2, 0.8, 3.6)]
        assert [e['governing_knockdown'] for e in block['entries']] == pytest.approx(kept)
        assert path['rationale'].startswith('Void content (3.60%)')
        assert 'the highest of 3 readings (corner; mean 1.87%)' in path['rationale']
        assert any('cover the panel' in a for a in path['required_mrb_actions'])
        assert 'loads' not in path

    def test_the_numbers_of_the_panel(self, result):
        block = build_ncr_record(result, {'readings': self.READINGS})['nonconformance']['readings']
        assert (block['n'], block['lowest_Vp_percent'], block['highest_Vp_percent']) == (3, 0.8, 3.6)
        assert block['mean_Vp_percent'] == pytest.approx(5.6 / 3)
        assert block['std_Vp_percent'] == pytest.approx(
            math.sqrt(sum((v - 5.6 / 3) ** 2 for v in (1.2, 0.8, 3.6)) / 2))
        assert [e['location'] for e in block['entries']] == ['reading 1', 'reading 2', 'corner']
        assert "The table of strengths is the analysis's, at 3.00% voids." in block['statement']

    def test_one_reading_at_the_analysis_gives_the_plain_record(self, result):
        """The solver behind the readings is the analysis's own."""
        plain = build_ncr_record(result, {'date': '2026-01-01'})
        one = build_ncr_record(result, {'date': '2026-01-01', 'readings': [3.0]})
        block = one['nonconformance'].pop('readings')
        assert block['std_Vp_percent'] is None
        assert block['entries'][0]['governing_knockdown'] == pytest.approx(
            plain['engineering_analysis']['governing_knockdown'], rel=1e-12)
        assert one['recommended_disposition']['path'] == plain['recommended_disposition']['path']
        assert one['nonconformance'] == plain['nonconformance']
        assert one['engineering_analysis'] == plain['engineering_analysis']

    def test_a_dict_of_places_and_a_reading_beyond_the_calibration(self, result):
        block = build_ncr_record(result, {'readings': {'A1': 2.0, 'B4': 6.0}})[
            'nonconformance']['readings']
        assert [e['location'] for e in block['entries']] == ['A1', 'B4']
        assert 'calibrated up to 5% voids' in block['statement']

    def test_loads_and_readings_together(self, result):
        ncr = build_ncr_record(result, {'readings': self.READINGS, 'loads': ['tension']})
        path = ncr['recommended_disposition']
        kept = math.exp(-ALPHA['tension'] * 0.036)
        assert path['loads']['governing_knockdown'] == pytest.approx(kept)
        assert path['path'] == REPAIR
        assert any('does not carry' in a for a in path['required_mrb_actions'])
        # The analysis keeps the worst case over every mode.
        assert ncr['engineering_analysis']['governing_mode'] in ('ilss', 'transverse_tension')

    def test_without_them_the_record_is_the_old_one(self, result):
        ncr = build_ncr_record(result, {})
        worst = ncr['engineering_analysis']['governing_knockdown']
        assert ncr['recommended_disposition'] == recommend_disposition(3.0, worst, 'primary')
        assert 'readings' not in ncr['nonconformance']

    def test_the_reports_carry_them_and_the_json_is_valid(self, result):
        ncr = build_ncr_record(result, {'readings': self.READINGS, 'loads': 'all'})
        jsonschema.validate(json.loads(serialise_ncr_json(ncr)), SCHEMA)
        text = serialise_ncr_markdown(ncr)
        assert '| corner | 3.60 | interlaminar shear | 69.8 | Repair or Scrap |' in text
        assert 'set the path. Without them the path would be' in text
        assert serialise_ncr_pdf(ncr).startswith(b'%PDF')

    def test_the_longest_mode_keeps_its_column_in_the_pdf(self, result):
        lines = _ncr_text_lines(build_ncr_record(result, {}))
        row = next(line for line in lines if line.startswith('  transverse_tension'))
        assert row.split()[:2] == ['transverse_tension', 'judd_wright']

    @pytest.mark.parametrize('readings, message', [
        ([], 'no void content'), ([0.5, -1.0], r'in \[0, 100\]'), ([math.nan], r'in \[0, 100\]')])
    def test_impossible_readings_are_refused(self, result, readings, message):
        with pytest.raises(ValueError, match=message):
            build_ncr_record(result, {'readings': readings})

    def test_need_the_laminate_of_the_analysis(self, result):
        bare = {k: v for k, v in result.items() if k != 'material'}
        with pytest.raises(ValueError, match='readings needs the mesh, material and layup'):
            build_ncr_record(bare, {'readings': [1.0]})

    def test_a_delamination_alone_has_no_path_to_set(self, result):
        with pytest.raises(ValueError, match="loads and readings belong to the recommended path"):
            build_ncr_record(result, {'indication': 'delamination', 'loads': 'all',
                                      'readings': [1.0]})
