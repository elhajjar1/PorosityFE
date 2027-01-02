#!/usr/bin/env python3
"""Tests for validation dataset schema and loader."""

import json
import math
import os
import tempfile

import jsonschema
import numpy as np
import pytest


SCHEMA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'validation', 'schemas', 'validation_dataset_schema.json')


def test_schema_file_exists():
    assert os.path.exists(SCHEMA_PATH), f"Schema file missing at {SCHEMA_PATH}"


def test_schema_is_valid_jsonschema():
    with open(SCHEMA_PATH, encoding='utf-8') as f:
        schema = json.load(f)
    jsonschema.Draft7Validator.check_schema(schema)


def test_load_dataset_function_exists():
    from validation.validate_all import load_dataset
    assert callable(load_dataset)


def test_load_dataset_rejects_invalid_json():
    from validation.validate_all import load_dataset, ValidationError
    # Use mkstemp so the descriptor is closed before load_dataset reopens
    # the path — NamedTemporaryFile in text mode on Windows can hold a lock
    # that blocks the reopen even with delete=False.
    fd, tmppath = tempfile.mkstemp(suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump({"reference": "too short"}, f)
        with pytest.raises(ValidationError):
            load_dataset(tmppath)
    finally:
        os.unlink(tmppath)


def test_elhajjar_dataset_loads():
    from validation.validate_all import load_dataset
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets', 'elhajjar_2025.json')
    data = load_dataset(path)
    assert 'compression_strength' in data['properties']
    assert 'tensile_strength' in data['properties']
    assert data['material']['n_plies'] == 10


def test_liu_2006_dataset_loads():
    from validation.validate_all import load_dataset
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets', 'liu_2006.json')
    data = load_dataset(path)
    # The moduli only: the paper's figures contradict each other on the
    # interlaminar shear and tensile strengths.
    assert set(data['properties']) == {'flexural_modulus', 'tensile_modulus'}
    assert data['material']['layup_name'] == '[0/90]3s'


def test_ghiorse_1993_dataset_loads():
    from validation.validate_all import load_dataset
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets', 'ghiorse_1993.json')
    data = load_dataset(path)
    assert set(data['properties']) == {'ilss', 'flexural_modulus'}
    # Calculated from the rates the paper states, as shares of the void-free value, and
    # divided by the 0.5 % laminate. That one was set to 1 with the others left
    # relative to 0 % voids, so the first half per cent lost twice its share (#281).
    for name, rate in (('ilss', 0.097), ('flexural_modulus', 0.053)):
        prop = data['properties'][name]
        vp = prop['void_content_pct']
        assert vp[0] == data['baseline_porosity_pct'] == 0.5
        assert prop['normalized_values'] == pytest.approx(
            [(1 - rate * v) / (1 - rate * vp[0]) for v in vp], abs=6e-5)


@pytest.mark.parametrize('name, properties, points', [
    ('olivier_1995_t2h', {'tensile_strength', 'transverse_tensile_strength', 'ilss',
                          'tensile_modulus', 'transverse_tensile_modulus', 'flexural_modulus'}, 35),
    ('olivier_1995_r922', {'tensile_strength', 'transverse_tensile_strength', 'ilss',
                           'flexural_modulus'}, 20),
    ('jeong_1997_tape', {'ilss'}, 4),
    ('jeong_1997_fabric', {'ilss'}, 4),
    ('jeong_1997_pmr15', {'ilss'}, 5),
    ('bowles_1992', {'ilss'}, 24),
    ('bender_2020', {'ilss'}, 5),
    ('costa_2001_fabric', {'ilss'}, 8),
    ('costa_2001_tape', {'ilss'}, 7),
    ('koushyar_2011_rtd', {'ilss'}, 20),
    ('koushyar_2011_hw', {'ilss'}, 18),
    ('liu_2018', {'tensile_strength', 'tensile_modulus', 'transverse_tensile_strength',
                  'transverse_tensile_modulus'}, 16),
    ('liu_2018_md', {'tensile_strength', 'tensile_modulus'}, 6),
    ('stamopoulos_2016', {'transverse_tensile_strength', 'transverse_tensile_modulus',
                          'shear_strength', 'shear_modulus', 'flexural_modulus', 'ilss'}, 24)])
def test_datasets_read_again_from_their_papers(name, properties, points):
    """One file per material of the paper, one point per marker of its figures or
    row of its tables. They replace files whose void contents and values were not
    in the papers (``stamopoulos_2016`` held the losses of the paper's Table 1,
    which its own figures and text contradict). Four files were removed:
    the papers of ``almeida_1994``, ``wang_2022`` and ``wen_2023`` do not measure
    the properties against void content, and that of ``zhang_peek_2025``
    computes them."""
    from validation.validate_all import load_dataset
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'validation', 'datasets')
    data = load_dataset(os.path.join(folder, f'{name}.json'))
    assert set(data['properties']) == properties
    assert sum(len(p['void_content_pct']) for p in data['properties'].values()) == points
    for p in data['properties'].values():
        assert p['void_content_pct'][0] == data['baseline_porosity_pct']
        assert p['normalized_values'][0] == 1.0
        if 'absolute_values_MPa' in p:
            mpa = p['absolute_values_MPa']
            assert [v / mpa[0] for v in mpa] == pytest.approx(p['normalized_values'], abs=1.5e-3)
    for old in ('almeida_1994', 'jeong_1997', 'olivier_1995', 'wang_2022', 'wen_2023',
                'zhang_peek_2025'):
        assert not os.path.exists(os.path.join(folder, f'{old}.json'))


def test_tang_1987_dataset_loads():
    from validation.validate_all import load_dataset
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets', 'tang_1987.json')
    data = load_dataset(path)
    assert 'ilss' in data['properties']


def test_resolve_material_from_dataset():
    from validation.validate_all import resolve_material
    dataset = {
        'material': {
            'fiber': 'T700',
            'matrix': 'TDE85 epoxy',
            'fiber_volume_fraction': 0.60,
            'n_plies': 12
        }
    }
    mat = resolve_material(dataset)
    assert mat.n_plies == 12
    assert abs(mat.fiber_volume_fraction - 0.60) < 1e-6


def test_resolve_material_uses_im7_for_8551():
    from validation.validate_all import resolve_material
    dataset = {
        'material': {
            'fiber': 'IM7',
            'matrix': '8551-7 epoxy',
            'fiber_volume_fraction': 0.60,
            'n_plies': 24
        }
    }
    mat = resolve_material(dataset)
    assert 170000 <= mat.E11 <= 180000


def test_predict_strength_returns_normalized_values():
    from validation.validate_all import predict_strength
    dataset = {
        'material': {
            'fiber': 'T700', 'matrix': 'TDE85 epoxy',
            'fiber_volume_fraction': 0.60, 'n_plies': 12,
            'ply_angles': [0, 90, 0, 90, 0, 90, 90, 0, 90, 0, 90, 0]
        },
        'baseline_porosity_pct': 0.6,
    }
    vp_pcts = [0.6, 1.0, 2.0, 3.0]
    pred, band = predict_strength(dataset, 'tensile_strength', vp_pcts)
    assert len(pred) == 4
    assert len(band) == 4
    assert abs(pred[0] - 1.0) < 0.01  # baseline normalizes to ~1
    assert pred[3] < pred[0]  # strength decreases with porosity


def test_predict_modulus_returns_normalized():
    from validation.validate_all import predict_modulus
    dataset = {
        'material': {
            'fiber': 'T700', 'matrix': 'TDE85 epoxy',
            'fiber_volume_fraction': 0.60, 'n_plies': 12,
            'ply_angles': [0, 90, 0, 90, 0, 90, 90, 0, 90, 0, 90, 0]
        },
        'baseline_porosity_pct': 0.6,
    }
    pred = predict_modulus(dataset, 'tensile_modulus', [0.6, 1.0, 2.0, 3.0])
    assert len(pred) == 4
    assert pred[3] < pred[0]


def test_compute_mae():
    from validation.validate_all import compute_mae
    exp = [1.0, 0.9, 0.8]
    pred = [1.0, 0.85, 0.75]
    mae = compute_mae(pred, exp)
    expected = (0 + 5.56 + 6.25) / 3
    assert abs(mae - expected) < 0.5


def test_summarize_mae_returns_both_weightings():
    """Regression for #36: summary must distinguish property- vs. point-weighted."""
    from validation.validate_all import summarize_mae
    # Two papers: paper_A has 1 property with 10 points and MAE 10%;
    # paper_B has 1 property with 1 point and MAE 0%. Property-weighted
    # average is 5%; point-weighted average should be (10*10 + 1*0)/11 ≈ 9.09%.
    fake_results = {
        'paper_A': {'tensile_strength': {'mae': 10.0, 'n_points': 10}},
        'paper_B': {'tensile_strength': {'mae': 0.0, 'n_points': 1}},
    }
    s = summarize_mae(fake_results)
    assert abs(s['property_weighted_mae'] - 5.0) < 1e-9
    assert abs(s['point_weighted_mae'] - (10.0 * 10 + 0.0 * 1) / 11) < 1e-9
    assert s['n_entries'] == 2
    assert s['n_points'] == 11
    assert s['best_mae'] == 0.0
    assert s['worst_mae'] == 10.0

def test_summarize_mae_handles_empty():
    from validation.validate_all import summarize_mae
    s = summarize_mae({})
    assert s['n_entries'] == 0
    assert s['n_points'] == 0
    assert math.isnan(s['property_weighted_mae'])
    assert math.isnan(s['point_weighted_mae'])


def test_run_all_produces_per_dataset_mae():
    from validation.validate_all import run_all_datasets
    results = run_all_datasets()
    assert 'elhajjar_2025' in results
    assert 'liu_2006' in results
    liu = results['liu_2006']
    assert 'tensile_modulus' in liu
    assert 0 <= liu['tensile_modulus']['mae'] <= 100


def test_elhajjar_validation_matches_existing():
    """Regression: Elhajjar compression MAE is in expected range."""
    from validation.validate_all import run_all_datasets
    results = run_all_datasets()
    elh = results.get('elhajjar_2025', {})
    assert 'compression_strength' in elh
    # 1.53% until December 2026 against the 27 points of a file that were not
    # in the paper; 17.41% against the 22 coupons of its Fig. 5a, which lost
    # about half of what the law takes off.
    assert abs(elh['compression_strength']['mae'] - 17.41) < 0.5
    assert (elh['compression_strength']['n_points'], elh['tensile_strength']['n_points']) == (22, 29)


def test_liu_conference_papers_load():
    """The laminate of liu_2006, other specimens: read from vector graphics, so
    the paper's own statements about the points must hold."""
    from validation.validate_all import load_dataset
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'validation', 'datasets')
    data = {n: load_dataset(os.path.join(root, f'{n}.json'))
            for n in ('liu_2006', 'liu_2006_ilss', 'liu_2004')}
    assert len({json.dumps(d['material'], sort_keys=True) for d in data.values()}) == 1
    ilss = data['liu_2006_ilss']['properties']['ilss']
    vp, kept = (np.array(ilss[k]) for k in ('void_content_pct', 'normalized_values'))
    assert (len(vp), vp[0], kept[0], vp[-1]) == (19, 0.54, 1.0, 13.0)
    # "each 1% increase in porosity will cause an approximate 8% decrease", 0 to 5 %
    low = vp <= 4.2
    assert -np.polyfit(vp[low], 100 * kept[low], 1)[0] == pytest.approx(8.0, abs=0.7)
    flex = data['liu_2004']['properties']['flexural_modulus']
    vp, kept = (np.array(flex[k]) for k in ('void_content_pct', 'normalized_values'))
    assert (len(vp), vp[0], kept[0], vp[-1]) == (20, 0.54, 1.0, 8.0)
    # "a decrease of ... 22% in flexural modulus when the void content goes from
    # zero to 4%", 5.5 % per 1 %; and whole percents, as plotted
    low = vp <= 4.2
    assert -np.polyfit(vp[low], 100 * kept[low], 1)[0] == pytest.approx(5.5, abs=0.6)
    assert np.allclose(100 * kept, np.round(100 * kept), atol=0.051)


# ---------------------------------------------------------------------------
# Issue #34 — Unknown material mapping is a hard KeyError, not a silent
# fallback to T700_epoxy. The prior silent default masked at least three
# material mismatches (AS4/3501-6, HTA/EHkF420, generic Carbon/epoxy) in the
# shipped validation datasets and inflated the reported MAE.
# ---------------------------------------------------------------------------

def test_resolve_material_raises_on_unknown_fiber_matrix():
    """Unknown (fiber, matrix) must raise KeyError with the missing key, the
    dataset name, and the list of available presets — never silently fall
    back to a default preset."""
    from validation.validate_all import resolve_material

    dataset = {
        'reference': 'fake_unknown_2099',
        'material': {
            'fiber': 'UnknownFiberXYZ',
            'matrix': 'UnknownMatrixABC',
            'fiber_volume_fraction': 0.55,
            'n_plies': 8,
        }
    }

    with pytest.raises(KeyError) as exc_info:
        resolve_material(dataset)
    msg = str(exc_info.value)
    assert 'UnknownFiberXYZ' in msg, f"KeyError did not mention fiber: {msg}"
    assert 'UnknownMatrixABC' in msg, f"KeyError did not mention matrix: {msg}"
    assert 'fake_unknown_2099' in msg, f"KeyError did not mention dataset name: {msg}"
    # The error message should also point the caller at the fix.
    assert '_FIBER_MATRIX_TO_PRESET' in msg or 'MaterialProperties' in msg


def test_resolve_material_strict_kwarg_is_backward_compatible():
    """The ``strict`` kwarg is accepted but ignored (issue #34 made the loud
    KeyError unconditional), with a DeprecationWarning. Passing strict=False
    must still raise on an unknown (fiber, matrix) pair."""
    from validation.validate_all import resolve_material

    dataset = {
        'reference': 'strict_test_dataset',
        'material': {
            'fiber': 'UnknownFiberXYZ',
            'matrix': 'UnknownMatrixABC',
            'fiber_volume_fraction': 0.55,
            'n_plies': 8,
        }
    }
    for strict in (True, False):
        with pytest.warns(DeprecationWarning, match='strict'), \
                pytest.raises(KeyError, match='UnknownFiberXYZ'):
            resolve_material(dataset, strict=strict)


def test_resolve_material_no_warning_for_known_fiber_matrix():
    """Known (fiber, matrix) combinations must NOT emit any warning."""
    import warnings
    from validation.validate_all import resolve_material

    dataset = {
        'reference': 'known_material_test',
        'material': {
            'fiber': 'T700',
            'matrix': 'TDE85 epoxy',
            'fiber_volume_fraction': 0.60,
            'n_plies': 10,
        }
    }

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        resolve_material(dataset)
        user_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(user_warnings) == 0, (
            f"Unexpected UserWarning for known material: {[str(x.message) for x in user_warnings]}"
        )


def test_resolve_material_as4_3501_uses_dedicated_preset():
    """Ghiorse_1993 materials (AS4/3501-6) must now resolve to
    the dedicated AS4_3501_6_epoxy preset, not silently fall back to T700
    (issue #34). AS4 is an IM-class fibre with higher E11 than T700."""
    from validation.validate_all import resolve_material

    for fiber in ('AS4', 'AS4 fabric'):
        dataset = {
            'reference': f'{fiber.lower().replace(" ", "_")}_test',
            'material': {
                'fiber': fiber,
                'matrix': '3501-6 epoxy',
                'fiber_volume_fraction': 0.60,
                'n_plies': 32,
            }
        }
        mat = resolve_material(dataset)
        # AS4/3501-6 E11 is ~142 GPa (significantly above T700's 132 GPa).
        assert 138000 <= mat.E11 <= 148000, (
            f"AS4/3501-6 should map to AS4_3501_6_epoxy with E11≈142 GPa, "
            f"got {mat.E11}"
        )


def test_resolve_material_hta_uses_dedicated_preset():
    """Stamopoulos_2016 material (HTA 24k / EHkF 420) must now resolve to
    the dedicated HTA_EHkF420_epoxy preset, not silently fall back to T700
    (issue #34)."""
    from validation.validate_all import resolve_material

    dataset = {
        'reference': 'hta_test',
        'material': {
            'fiber': 'HTA 24k',
            'matrix': 'EHkF 420 epoxy',
            'fiber_volume_fraction': 0.60,
            'n_plies': 16,
        }
    }
    mat = resolve_material(dataset)
    # HTA/EHkF420 fibre modulus is ~238 GPa (Toho Tenax HTA datasheet),
    # distinct from T700 (~230 GPa) and AS4 (~235 GPa). Sanity-check via
    # the preset's named fiber_modulus rather than the lamina E11.
    assert 236000 <= mat.fiber_modulus <= 240000, (
        f"HTA/EHkF420 should map to HTA_EHkF420_epoxy with E_f≈238 GPa, "
        f"got {mat.fiber_modulus}"
    )


# ---------------------------------------------------------------------------
# Issue #35 — transverse_tensile_strength is routed to the matrix-dominated
# 'transverse_tension' mode (alpha = 6.6; 10.0 until December 2026), NOT the longitudinal 'tension'
# mode (alpha = 3.9, fiber-dominated, wrong physics).
# ---------------------------------------------------------------------------

def test_transverse_tensile_strength_is_routed_to_transverse_tension_mode():
    """The property -> mode map must send transverse_tensile_strength to the
    dedicated 'transverse_tension' mode rather than longitudinal 'tension'."""
    from validation.validate_all import _PROPERTY_TO_MODE
    assert _PROPERTY_TO_MODE['transverse_tensile_strength'] == 'transverse_tension'


def test_transverse_tensile_strength_predicts_in_run_all():
    """Datasets with transverse_tensile_strength must now produce a real MAE
    (no longer skipped — see issue #35), with the coefficient of its own mode."""
    from validation.validate_all import run_all_datasets
    results = run_all_datasets()

    # The matrix-dominated mode: its own coefficient (6.6), not that of
    # longitudinal tension (3.9). The error is no test of the routing.
    for ds_name in ('aratama_2019', 'liu_2018', 'olivier_1995_t2h', 'stamopoulos_2016'):
        entry = results[ds_name]['transverse_tensile_strength']
        assert 'skipped' not in entry and entry['mae'] > 0.0
        vp = [v / 100.0 for v in entry['vp_pcts']]
        base = vp[entry['baseline'].index(True)]
        assert entry['predicted'] == pytest.approx(
            [math.exp(-6.6 * (v - base)) for v in vp], rel=1e-9), ds_name


def test_predict_strength_runs_for_transverse_tensile():
    """predict_strength must succeed (no longer raises) for
    transverse_tensile_strength after issue #35."""
    from validation.validate_all import predict_strength

    dataset = {
        'reference': 'transverse_test',
        'material': {
            'fiber': 'T700',
            'matrix': 'TDE85 epoxy',
            'fiber_volume_fraction': 0.60,
            'n_plies': 12,
            'ply_angles': [0, 90, 0, 90, 0, 90, 90, 0, 90, 0, 90, 0],
        },
        'baseline_porosity_pct': 0.0,
    }

    preds, _band = predict_strength(dataset, 'transverse_tensile_strength', [1.0, 2.0, 3.0])
    assert len(preds) == 3
    # All knockdowns must be in (0, 1] and monotonically decreasing with Vp
    assert all(0.0 < p <= 1.0 for p in preds)
    assert preds[0] > preds[1] > preds[2]


# ---------------------------------------------------------------------------
# Issue #48 (item 3) — regression-pin per-dataset/property MAE
#
# The pipeline is RNG-free and deterministic (#55), so these baselines are
# stable. Tolerance is rel=10% OR abs=0.5 (whichever is larger) so tiny-MAE
# entries don't go flaky while real model drift on any dataset fails CI.
# Regenerate with: python -c "from validation.validate_all import
# run_all_datasets as r; ..." (see PR for the one-liner) only on an
# intentional model change, and call it out in the PR.
#
# Last re-pinned for IMPROVEMENT_PLAN 2.7 (layup scaling R1, #139 / #140):
# 20 strength entries moved (17 better; olivier_1995:ilss,
# stamopoulos_2016:ilss and stamopoulos_2016:transverse_tensile_strength
# worse), the 15 modulus / cross-ply entries are bit-identical. The entries of
# Jeong 1997, Liu 2006, Olivier 1995, Bowles 1992, Liu 2018 and Stamopoulos
# 2016 are those of the data read again from the papers (2026-12-30): new data,
# the same model. Those of Ghiorse 1993 are of its rates read as shares of the
# void-free value (#281).
# ---------------------------------------------------------------------------

_MAE_BASELINES = {
    ('aratama_2019', 'transverse_tensile_modulus'): 0.734,
    ('aratama_2019', 'transverse_tensile_strength'): 8.499,
    ('bender_2020', 'ilss'): 31.735,
    ('bowles_1992', 'ilss'): 24.341,
    ('cinquin_2007_qi', 'compression_modulus'): 2.646,
    ('cinquin_2007_qi', 'compression_strength'): 21.261,
    ('cinquin_2007_shear', 'shear_modulus'): 4.614,
    ('cinquin_2007_shear', 'shear_strength'): 14.120,
    ('costa_2001_fabric', 'ilss'): 6.418,
    ('costa_2001_tape', 'ilss'): 17.549,
    ('elhajjar_2025', 'compression_strength'): 17.412,
    ('elhajjar_2025', 'tensile_strength'): 8.340,
    ('gagauz_2017_8552', 'ilss'): 22.2,
    ('gagauz_2017_m21', 'ilss'): 35.129,
    ('ghiorse_1993', 'flexural_modulus'): 13.491,
    ('ghiorse_1993', 'ilss'): 6.744,
    ('goodwin_1997_5h', 'ilss'): 14.462,
    ('goodwin_1997_plain', 'ilss'): 21.622,
    ('jeong_1997_fabric', 'ilss'): 9.148,
    ('jeong_1997_pmr15', 'ilss'): 26.842,
    ('jeong_1997_tape', 'ilss'): 2.441,
    ('koushyar_2011_hw', 'ilss'): 13.816,
    ('koushyar_2011_rtd', 'ilss'): 9.679,
    ('liu_2004', 'flexural_modulus'): 22.229,
    ('liu_2006', 'flexural_modulus'): 16.917,
    ('liu_2006_ilss', 'ilss'): 12.325,
    ('liu_2006', 'tensile_modulus'): 2.202,
    ('liu_2018', 'tensile_modulus'): 3.719,
    ('liu_2018', 'tensile_strength'): 7.368,
    ('liu_2018', 'transverse_tensile_modulus'): 0.273,
    ('liu_2018', 'transverse_tensile_strength'): 4.456,
    ('liu_2018_md', 'tensile_modulus'): 2.067,
    ('liu_2018_md', 'tensile_strength'): 6.426,
    ('nettles_2013', 'compression_strength'): 8.927,
    ('olivier_1995_r922', 'flexural_modulus'): 11.691,
    ('olivier_1995_r922', 'ilss'): 9.606,
    ('olivier_1995_r922', 'tensile_strength'): 8.699,
    ('olivier_1995_r922', 'transverse_tensile_strength'): 10.360,
    ('olivier_1995_t2h', 'flexural_modulus'): 1.242,
    ('olivier_1995_t2h', 'ilss'): 24.532,
    ('olivier_1995_t2h', 'tensile_modulus'): 2.873,
    ('olivier_1995_t2h', 'tensile_strength'): 16.052,
    ('olivier_1995_t2h', 'transverse_tensile_modulus'): 4.089,
    ('olivier_1995_t2h', 'transverse_tensile_strength'): 21.510,
    ('olivier_2007_shear', 'shear_strength'): 8.395,
    ('rojek_2019', 'tensile_modulus'): 0.743,
    ('rojek_2019', 'tensile_strength'): 11.618,
    ('saenz_castillo_2019', 'shear_modulus'): 3.535,
    ('saenz_castillo_2019', 'shear_strength'): 7.042,
    ('stamopoulos_2016', 'flexural_modulus'): 7.702,
    ('stamopoulos_2016', 'ilss'): 5.698,
    ('stamopoulos_2016', 'shear_modulus'): 20.215,
    ('stamopoulos_2016', 'shear_strength'): 1.448,
    ('stamopoulos_2016', 'transverse_tensile_modulus'): 1.730,
    ('stamopoulos_2016', 'transverse_tensile_strength'): 0.440,
    ('tang_1987', 'flexural_modulus'): 7.021,
    ('tang_1987', 'ilss'): 4.78,
    ('tang_1987', 'tensile_strength'): 4.136,
    ('uhl_1988', 'compression_strength'): 8.655,
}


@pytest.fixture(scope="module")
def _all_results():
    """run_all_datasets is expensive (~30s); compute once for all cases."""
    import warnings
    from validation.validate_all import run_all_datasets
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_all_datasets()


@pytest.mark.parametrize("key", sorted(_MAE_BASELINES),
                         ids=lambda k: f"{k[0]}:{k[1]}")
def test_per_dataset_mae_regression_pinned(key, _all_results):
    dataset, prop = key
    baseline = _MAE_BASELINES[key]
    assert dataset in _all_results, f"dataset {dataset!r} missing from results"
    ds = _all_results[dataset]
    assert 'error' not in ds, f"{dataset} errored: {ds.get('error')}"
    assert prop in ds, f"{dataset!r} missing property {prop!r}"
    mae = ds[prop]['mae']
    assert mae == pytest.approx(baseline, rel=0.10, abs=0.5), (
        f"{dataset}/{prop} MAE drifted: {mae:.3f} vs baseline {baseline:.3f}"
    )


# ---------------------------------------------------------------------------
# Issue #56 — parallel per-dataset walk must be identical to the serial path
# ---------------------------------------------------------------------------

# Run the (slow) full serial walk exactly once and share it across the
# parallelism tests so we don't duplicate the expensive computation.
@pytest.fixture(scope="module")
def serial_results():
    from validation.validate_all import run_all_datasets
    return run_all_datasets(n_jobs=1)


def test_n_jobs_default_is_serial_path(serial_results):
    """n_jobs=1 (default) must equal an explicit serial run — back-compat."""
    from validation.validate_all import run_all_datasets
    assert run_all_datasets() == serial_results


def test_run_all_datasets_parallel_matches_serial(serial_results):
    """run_all_datasets(n_jobs=2) must return a result *equal* to the serial
    path: same keys, same order, same values (issue #56)."""
    from validation.validate_all import run_all_datasets
    parallel_results = run_all_datasets(n_jobs=2)
    # Identical keys in identical (sorted) order.
    assert list(parallel_results.keys()) == list(serial_results.keys())
    # Deep-equal values (MAE floats, predicted lists, error dicts, skips).
    assert parallel_results == serial_results


def test_run_all_datasets_n_jobs_all_cores_matches_serial(serial_results):
    """n_jobs=-1 (all cores) must also be identical to the serial path."""
    from validation.validate_all import run_all_datasets
    assert run_all_datasets(n_jobs=-1) == serial_results


def test_resolve_n_jobs_contract():
    """-1 and 0 map to os.cpu_count(); positive values pass through."""
    import os
    from validation.validate_all import _resolve_n_jobs
    expected_all = os.cpu_count() or 1
    assert _resolve_n_jobs(-1) == expected_all
    assert _resolve_n_jobs(0) == expected_all
    assert _resolve_n_jobs(1) == 1
    assert _resolve_n_jobs(4) == 4


def test_run_one_dataset_is_picklable():
    """The ProcessPool worker must be a top-level (picklable) function."""
    import pickle
    from validation.validate_all import _run_one_dataset
    assert pickle.loads(pickle.dumps(_run_one_dataset)) is _run_one_dataset


# ---------------------------------------------------------------------------
# IMPROVEMENT_PLAN 6.6 — golden pin on the headline validation metric
#
# The per-entry pins above tolerate 10% drift each; this catches a small
# drift spread across many entries, and a dataset or property silently
# appearing or disappearing. Re-pin (and update README "Overall MAE") only
# on an intentional model or dataset change.
# ---------------------------------------------------------------------------

def test_headline_mae_pinned(_all_results):
    from validation.validate_all import summarize_mae
    s = summarize_mae(_all_results)
    assert s['n_entries'] == 59
    assert s['n_points'] == 439
    assert {(d, p) for d, r in _all_results.items() for p in r
            if p not in ('G_Ic', 'G_IIc')} == set(_MAE_BASELINES)
    # Baseline points (normalized to 1, predicted exactly) are left out of
    # the MAE and the count: 5.273 / 4.714 over 270 points with them.
    # Earlier, with them: 7.050 / 6.531 before the IMPROVEMENT_PLAN 2.7
    # layup re-scaling; 4.495 / 3.891 before the cinquin_2007 datasets
    # (#221), 5.044 / 4.501 before uhl_1988, 5.081 / 4.532 before
    # olivier_2007_shear. Without them: 6.214 / 5.270 over 39 entries and
    # 227 points before olivier_2007_shear; 6.442 / 5.486 before the voids
    # were taken to thicken the plies (porosity_degradation='diluted');
    # 5.961 / 5.103 over 40 entries and 232 points before the eight datasets
    # and the compression modulus of 2026-12 (#221), most of whose points lie
    # beyond the 5 % voids the laws are calibrated to; 7.554 / 9.843 over 52
    # entries and 356 points before the data of Jeong 1997, Liu 2006 and
    # Olivier 1995 were read again from the papers and almeida_1994 removed;
    # 9.524 / 11.271 over 58 and 370 before the same was done for Bowles 1992,
    # Liu 2018 and Stamopoulos 2016 and three more files were removed;
    # 11.072 / 13.238 over 52 and 352 before Bender 2020, Costa 2001 and
    # Koushyar 2011; 11.491 / 13.224 over 57 and 405 before the coupons of
    # Elhajjar 2025 were digitized and the two conference papers of Liu et al.;
    # 12.067 / 14.894 before the coefficients of in-plane shear and transverse
    # tension were lowered from 8.0 and 10.0 to 6.0 and 6.6; 11.082 / 14.358 before
    # the voids were taken as long and flat (porosity_degradation='long_voids').
    assert s['property_weighted_mae'] == pytest.approx(10.576, abs=0.05)
    assert s['point_weighted_mae'] == pytest.approx(14.032, abs=0.05)


# ---------------------------------------------------------------------------
# Delamination plan phase 4.4 — interlaminar toughness datasets (G_Ic,
# G_IIc), predicted by the porosity-toughness law and reported apart from
# the strength / modulus headline above.
# ---------------------------------------------------------------------------

_DATASETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'validation', 'datasets')

_TOUGHNESS_MATERIAL = {"fiber": "T700", "matrix": "EPON 828 epoxy (EPIKURE 3223)"}


def _toughness_dataset(**block):
    base = {"void_content_pct": [0.5, 2.0], "normalized_values": [1.0, 0.9],
            "stage": "initiation", "precrack": "insert"}
    base.update(block)
    return {"reference": "Synthetic toughness dataset (2026)",
            "material": dict(_TOUGHNESS_MATERIAL),
            "baseline_porosity_pct": 0.5,
            "properties": {"G_Ic": base}}


def _schema():
    with open(SCHEMA_PATH, encoding='utf-8') as f:
        return json.load(f)


def test_hakim_2017_dataset_loads():
    from validation.validate_all import load_dataset
    data = load_dataset(os.path.join(_DATASETS_DIR, 'hakim_2017.json'))
    block = data['properties']['G_Ic']
    assert block['void_content_pct'] == [1.49, 1.77, 3.43]
    assert block['absolute_values_N_per_mm'] == [0.52, 0.44, 0.45]
    assert data['baseline_porosity_pct'] == 1.49
    assert block['stage'] == 'unspecified' and block['precrack'] == 'unspecified'


def test_agius_fox_2015_dataset_loads():
    from validation.validate_all import load_dataset
    data = load_dataset(os.path.join(_DATASETS_DIR, 'agius_fox_2015.json'))
    block = data['properties']['G_IIc']
    assert block['void_content_pct'] == [0.3, 1.5]
    assert block['normalized_values'] == [1.0, pytest.approx(1 / 1.21, abs=1e-4)]


def test_olivier_2007_dataset_loads():
    """Fig. 8 R-curve means, propagation; the 15.3 % series is left out."""
    from validation.validate_all import load_dataset
    data = load_dataset(os.path.join(_DATASETS_DIR, 'olivier_2007.json'))
    block = data['properties']['G_Ic']
    assert block['void_content_pct'] == [0.1, 5.09]
    assert block['absolute_values_N_per_mm'] == [0.348, 0.266]
    assert block['normalized_values'] == [1.0, 0.765]
    assert data['baseline_porosity_pct'] == 0.1
    assert block['stage'] == 'propagation' and block['precrack'] == 'unspecified'
    # The text's "a void content of 5% induces a decrease by about 22%".
    assert 1.0 - block['normalized_values'][1] == pytest.approx(0.22, abs=0.02)


@pytest.mark.parametrize('name, key, stage, vp, absolute', [
    ('asp_brandt_1997', 'G_Ic', ['initiation', 'initiation', 'propagation', 'propagation'],
     [0.0, 0.9, 0.0, 0.9], [0.229, 0.2398, 0.2534, 0.4414]),
    ('asp_brandt_1997', 'G_IIc', 'initiation', [0.0, 0.9], [0.8831, 0.8113]),
    ('russell_street_1982', 'G_Ic', ['initiation', 'initiation', 'propagation', 'propagation'],
     [0.0, 2.1, 0.0, 2.1], [0.126, 0.132, 0.218, 0.218]),
    ('russell_street_1982', 'G_IIc', 'initiation', [0.0, 2.1], [0.452, 0.504]),
    ('vorobyev_2020', 'G_Ic', 'initiation', [0.41, 1.12, 5.23], [0.25, 0.13, 0.11]),
])
def test_tabulated_toughness_datasets(name, key, stage, vp, absolute):
    """The tabulated values of Asp & Brandt 1997 (Table 1), Russell & Street
    1982 (Tables I, II) and Vorobyev et al. 2020 (Tables 2, 3), each
    normalized to the baseline group of its own stage."""
    from validation.validate_all import load_dataset
    block = load_dataset(os.path.join(_DATASETS_DIR, f'{name}.json'))['properties'][key]
    assert block['stage'] == stage and block['precrack'] == 'insert'
    assert block['void_content_pct'] == vp
    assert block['absolute_values_N_per_mm'] == absolute
    stages = stage if isinstance(stage, list) else [stage] * len(vp)
    base = {s: a for s, a, v in zip(stages, absolute, vp, strict=True) if v == min(vp)}
    expected = [a / base[s] for s, a in zip(stages, absolute, strict=True)]
    np.testing.assert_allclose(block["normalized_values"], expected, atol=1e-3)


def test_cinquin_2007_datasets():
    """Figs. 25, 26 and 28 of one paper in two files: QI compression, and the
    lamina shear of the +/-45 test in the lamina axes. Expancel is left out."""
    from validation.validate_all import load_dataset
    qi = load_dataset(os.path.join(_DATASETS_DIR, 'cinquin_2007_qi.json'))
    sh = load_dataset(os.path.join(_DATASETS_DIR, 'cinquin_2007_shear.json'))
    assert qi['doi'] == sh['doi'] == '10.5281/zenodo.15413348'
    assert qi['material']['ply_angles'] == [45, 0, -45, 90, 45, 0, -45, 90,
                                            90, -45, 0, 45, 90, -45, 0, 45]
    assert sh['material']['ply_angles'] == [0] * 8
    comp = qi['properties']['compression_strength']
    assert comp['void_content_pct'] == [0.0, 0.89, 1.38, 2.1, 7.84, 9.22, 11.12]
    assert comp['absolute_values_MPa'][0] == 439.5
    for block in (comp, sh['properties']['shear_strength'], sh['properties']['shear_modulus']):
        ref = block['absolute_values_MPa'][0]
        np.testing.assert_allclose(block['normalized_values'],
                                   np.asarray(block['absolute_values_MPa']) / ref, atol=1.5e-3)
        assert len(block['void_content_pct']) == 7    # reference + DY5054 + AIBN


def test_uhl_1988_dataset():
    """Fig. 5 read from the scan; the read points follow the printed fit
    (A = 84893 psi, B = -0.0314 per %) within 0.3 %."""
    from validation.validate_all import load_dataset
    data = load_dataset(os.path.join(_DATASETS_DIR, 'uhl_1988.json'))
    block = data['properties']['compression_strength']
    assert block['void_content_pct'] == [0.34, 1.25, 2.81, 4.05]
    psi = np.asarray(block['absolute_values_MPa']) / 0.00689476
    fit = 84893.0 * np.exp(-0.0314 * np.asarray(block['void_content_pct']))
    np.testing.assert_allclose(psi, fit, rtol=4e-3)
    np.testing.assert_allclose(block['normalized_values'], psi / psi[0], atol=2e-4)
    assert math.isclose(data['baseline_porosity_pct'], 0.34)


def test_schema_toughness_blocks():
    schema = _schema()
    jsonschema.validate(_toughness_dataset(), schema)
    # Per-point tags, and values above 1 (toughness rising with voids).
    jsonschema.validate(_toughness_dataset(stage=["initiation", "propagation"],
                                           precrack=["insert", "precracked"],
                                           normalized_values=[1.0, 1.75]), schema)
    for bad in (dict(stage="onset"), dict(precrack="teflon"),
                dict(normalized_values=[1.0, 2.5])):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(_toughness_dataset(**bad), schema)
    for key in ("stage", "precrack"):
        ds = _toughness_dataset()
        del ds['properties']['G_Ic'][key]
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(ds, schema)


def test_schema_material_requirements_depend_on_the_properties():
    """A toughness-only dataset needs fiber and matrix; any strength or
    modulus block still needs the volume fraction, plies and layup."""
    schema = _schema()
    jsonschema.validate(_toughness_dataset(), schema)
    mixed = _toughness_dataset()
    mixed['properties']['ilss'] = {"void_content_pct": [0.5], "normalized_values": [1.0]}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(mixed, schema)
    mixed['material'].update(fiber_volume_fraction=0.6, n_plies=8, ply_angles=[0] * 8)
    jsonschema.validate(mixed, schema)
    strength = {"reference": "Synthetic strength dataset (2026)",
                "material": dict(_TOUGHNESS_MATERIAL),
                "properties": {"ilss": {"void_content_pct": [0.5], "normalized_values": [1.0]}}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(strength, schema)


def test_toughness_keys_are_mapped():
    """A toughness key no longer reaches the strength map (it raised
    KeyError there); it has its own mode map."""
    from validation.validate_all import _PROPERTY_TO_MODE, _TOUGHNESS_PROPERTY_TO_MODE
    assert _TOUGHNESS_PROPERTY_TO_MODE == {'G_Ic': 'I', 'G_IIc': 'II'}
    assert not set(_TOUGHNESS_PROPERTY_TO_MODE) & set(_PROPERTY_TO_MODE)


def test_predict_toughness_follows_the_law():
    from validation.validate_all import predict_toughness
    ds = _toughness_dataset()
    pred, band = predict_toughness(ds, 'G_Ic', [0.5, 2.0, 4.0])
    assert pred[0] == 1.0
    assert pred[1] == pytest.approx(math.exp(-6.2 * 0.015), rel=1e-12)
    assert pred[2] == pytest.approx(math.exp(-6.2 * 0.035), rel=1e-12)
    for (lo, hi), p in zip(band, pred, strict=True):
        assert lo <= p <= hi
    pred_II, _ = predict_toughness(ds, 'G_IIc', [2.0])
    assert pred_II[0] == pytest.approx(math.exp(-14.0 * 0.015), rel=1e-12)
    flat, _ = predict_toughness(ds, 'G_Ic', [0.5, 2.0], toughness_knockdown=None)
    assert flat == [1.0, 1.0]


def test_run_all_includes_toughness_apart_from_the_headline(_all_results):
    from validation.validate_all import summarize_mae, summarize_toughness_mae
    hakim = _all_results['hakim_2017']['G_Ic']
    agius = _all_results['agius_fox_2015']['G_IIc']
    olivier = _all_results['olivier_2007']['G_Ic']
    for entry, mode, stage in ((hakim, 'I', 'unspecified'), (agius, 'II', 'unspecified'),
                               (olivier, 'I', 'propagation')):
        assert entry['category'] == 'toughness' and entry['mode'] == mode
        assert entry['uncalibrated'] is True and 'placeholder' in entry['law']
        # The tags and the band cover every point, the baseline included.
        assert entry['stage'] == [stage] * len(entry['vp_pcts'])
        assert len(entry['predicted_band']) == len(entry['vp_pcts'])
        assert entry['n_points'] == len(entry['vp_pcts']) - entry['n_baseline_points']
    # Pinned: exp(-6.2 dVp) and exp(-14 dVp) against the normalized data.
    # Baseline points left out: each entry's MAE is over its other points.
    assert hakim['mae'] == pytest.approx(9.300, abs=0.01)
    assert agius['mae'] == pytest.approx(2.294, abs=0.01)
    assert olivier['mae'] == pytest.approx(4.065, abs=0.01)
    tough = summarize_toughness_mae(_all_results)
    assert tough['n_entries'] == 10 and tough['n_points'] == 16
    # Without the baseline points (21.381 / 24.879 over 8 entries and 12
    # points before carraro_2015_0deg and carraro_2015_45deg; 3.126 / 3.565
    # over 3 entries before asp_brandt_1997, russell_street_1982 and
    # vorobyev_2020, #222).
    assert tough['property_weighted_mae'] == pytest.approx(22.495, abs=0.01)
    assert tough['point_weighted_mae'] == pytest.approx(25.397, abs=0.01)
    # The strength / modulus headline does not see them.
    s = summarize_mae(_all_results)
    assert (s['n_entries'], s['n_points']) == (59, 439)


def test_summaries_split_by_property_key():
    from validation.validate_all import summarize_mae, summarize_toughness_mae
    fake = {'paper': {'ilss': {'mae': 2.0, 'n_points': 4},
                      'G_Ic': {'mae': 10.0, 'n_points': 3}},
            'other': {'G_IIc': {'mae': 4.0, 'n_points': 1}}}
    assert summarize_mae(fake)['property_weighted_mae'] == 2.0
    t = summarize_toughness_mae(fake)
    assert t['property_weighted_mae'] == 7.0 and t['n_points'] == 4
    assert summarize_toughness_mae({})['n_entries'] == 0


def test_toughness_tag_length_mismatch_is_an_entry_error(tmp_path):
    from validation.validate_all import _run_one_dataset
    ds = _toughness_dataset(stage=["initiation"])          # 1 tag for 2 points
    path = tmp_path / 'bad_tags.json'
    path.write_text(json.dumps(ds), encoding='utf-8')
    _, results = _run_one_dataset(str(path))
    assert results['G_Ic']['error_type'] == 'ValueError'
    assert 'stage' in results['G_Ic']['error']


def _strength_dataset(**block):
    ilss = {"void_content_pct": [0.5, 2.0, 3.0], "normalized_values": [1.0, 0.9, 0.85]}
    ilss.update(block)
    return {"reference": "Synthetic strength dataset (2026)",
            "material": {"fiber": "T700", "matrix": "epoxy", "fiber_volume_fraction": 0.6,
                         "n_plies": 8, "ply_angles": [0] * 8},
            "baseline_porosity_pct": 0.5,
            "properties": {"ilss": ilss}}


def test_schema_rejects_unknown_property_names_and_empty_blocks():
    """A misspelled property used to pass the schema and drop out of the
    headline as an entry error; an empty block gave a NaN headline."""
    schema = _schema()
    jsonschema.validate(_strength_dataset(), schema)
    typo = _strength_dataset()
    typo['properties'] = {'compressive_strength': typo['properties']['ilss']}
    for bad in (typo,
                _strength_dataset(void_content_pct=[], normalized_values=[]),
                {**_strength_dataset(), 'properties': {}},
                _toughness_dataset(void_content_pct=[], normalized_values=[])):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)


def test_strength_length_mismatch_is_an_entry_error(tmp_path):
    """numpy broadcast one value against every prediction (a silently wrong
    MAE in the headline); every property now checks the lengths."""
    from validation.validate_all import _run_one_dataset, summarize_mae
    path = tmp_path / 'mismatch.json'
    path.write_text(json.dumps(_strength_dataset(normalized_values=[1.0])),
                    encoding='utf-8')
    name, results = _run_one_dataset(str(path))
    assert results['ilss']['error'] == '3 void contents for 1 values.'
    assert summarize_mae({name: results})['n_entries'] == 0


def test_baseline_points_are_left_out_of_the_mae(tmp_path):
    """A point at the baseline void content normalized to exactly 1 is
    predicted exactly by construction: it is left out of the MAE and the
    count. A measured point at the baseline that is not 1 still counts, and
    a block of baseline points only is an entry error."""
    from validation.validate_all import _baseline_anchors, _run_one_dataset, compute_mae
    assert _baseline_anchors([0.5, 0.5, 2.0], [1.0, 1.02, 0.9], 0.5) == [True, False, False]
    path = tmp_path / 'ds.json'
    path.write_text(json.dumps(_strength_dataset()), encoding='utf-8')
    _, results = _run_one_dataset(str(path))
    e = results['ilss']
    assert (e['n_points'], e['n_baseline_points']) == (2, 1)
    assert e['predicted'][0] == pytest.approx(1.0)
    assert e['mae'] == pytest.approx(compute_mae(e['predicted'][1:], e['experimental'][1:]))
    path.write_text(json.dumps(_strength_dataset(void_content_pct=[0.5],
                                                 normalized_values=[1.0])), encoding='utf-8')
    _, results = _run_one_dataset(str(path))
    assert results['ilss']['error'] == 'only baseline points; nothing to validate.'


def test_unreadable_dataset_is_a_load_error_not_a_crash(tmp_path):
    from validation.validate_all import ValidationError, load_dataset, run_all_datasets
    (tmp_path / 'good.json').write_text(json.dumps(_strength_dataset()), encoding='utf-8')
    (tmp_path / 'truncated.json').write_text('{"reference": "trunc', encoding='utf-8')
    with pytest.raises(ValidationError, match='could not be read'):
        load_dataset(str(tmp_path / 'truncated.json'))
    results = run_all_datasets(str(tmp_path))
    assert 'could not be read' in results['truncated']['error']
    assert 'mae' in results['good']['ilss']


def test_report_has_a_separate_toughness_section(_all_results, tmp_path):
    from validation.validate_all import generate_master_report
    _, md_path = generate_master_report(_all_results, output_dir=str(tmp_path))
    with open(md_path, encoding='utf-8') as f:
        text = f.read()
    head, _, tail = text.partition('## Interlaminar toughness')
    assert tail, 'toughness section missing'
    assert 'G_Ic' not in head and 'G_IIc' not in head
    assert '| hakim_2017 | G_Ic | unspecified | unspecified | 2 | 9.30 |' in tail
    assert '| agius_fox_2015 | G_IIc | unspecified | unspecified | 1 | 2.29 |' in tail
    assert '| olivier_2007 | G_Ic | propagation | unspecified | 1 | 4.07 |' in tail
    assert '| asp_brandt_1997 | G_Ic | mixed | insert | 2 | 27.70 |' in tail
    assert '| asp_brandt_1997 | G_IIc | initiation | insert | 1 | 4.04 |' in tail
    assert '| russell_street_1982 | G_Ic | mixed | insert | 2 | 14.20 |' in tail
    assert '| russell_street_1982 | G_IIc | initiation | insert | 1 | 33.16 |' in tail
    assert '| vorobyev_2020 | G_Ic | initiation | insert | 2 | 76.29 |' in tail
    assert 'Property-weighted: **10.58%**' in head
    assert 'not an independent validation' in tail
