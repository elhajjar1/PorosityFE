"""The letters of the validation datasets (``validation/dataset_register.json``)."""

import json
import re
from pathlib import Path

from validation import validate_all as va

ROOT = Path(__file__).resolve().parent.parent
REGISTER = va.load_dataset_register()
SOURCES = {'checked', 'not checked', 'does not match', 'removed', 'held back'}
OUTSIDE = ('removed', 'held back')


def _letter(i):
    return (chr(65 + i // 26 - 1) if i >= 26 else '') + chr(65 + i % 26)


def test_letters_run_in_order_and_every_dataset_has_one():
    assert [e['letter'] for e in REGISTER] == [_letter(i) for i in range(len(REGISTER))]
    names = [e['dataset'] for e in REGISTER]
    assert len(set(names)) == len(names)
    assert {e['source'] for e in REGISTER} <= SOURCES
    files = {p.stem for p in (ROOT / 'validation' / 'datasets').glob('*.json')}
    assert files == {e['dataset'] for e in REGISTER if e['source'] not in OUTSIDE}


def test_a_letter_does_not_move():
    """The first ones registered, on 2026-12-30. A change here gives a letter
    that was used in a report to another dataset."""
    assert {e['letter']: e['dataset'] for e in REGISTER[:47]} == {
        'A': 'aratama_2019',
        'B': 'bowles_1992',
        'C': 'cinquin_2007_qi',
        'D': 'cinquin_2007_shear',
        'E': 'elhajjar_2025',
        'F': 'gagauz_2017_8552',
        'G': 'gagauz_2017_m21',
        'H': 'ghiorse_1993',
        'I': 'goodwin_1997_5h',
        'J': 'goodwin_1997_plain',
        'K': 'jeong_1997_fabric',
        'L': 'jeong_1997_pmr15',
        'M': 'jeong_1997_tape',
        'N': 'liu_2006',
        'O': 'liu_2018',
        'P': 'nettles_2013',
        'Q': 'olivier_1995_r922',
        'R': 'olivier_1995_t2h',
        'S': 'olivier_2007_shear',
        'T': 'rojek_2019',
        'U': 'saenz_castillo_2019',
        'V': 'stamopoulos_2016',
        'W': 'tang_1987',
        'X': 'uhl_1988',
        'Y': 'wang_2022',
        'Z': 'wen_2023',
        'AA': 'zhang_peek_2025',
        'AB': 'agius_fox_2015',
        'AC': 'asp_brandt_1997',
        'AD': 'carraro_2015_0deg',
        'AE': 'carraro_2015_45deg',
        'AF': 'hakim_2017',
        'AG': 'olivier_2007',
        'AH': 'russell_street_1982',
        'AI': 'vorobyev_2020',
        'AJ': 'hao_2025',
        'AK': 'liu_2018_md',
        'AL': 'bender_2020',
        'AM': 'costa_2001_fabric',
        'AN': 'costa_2001_tape',
        'AO': 'koushyar_2011_rtd',
        'AP': 'koushyar_2011_hw',
        'AQ': 'zhu_2026',
        'AR': 'zhang_2026',
        'AS': 'liu_2006_ilss',
        'AT': 'liu_2004',
        'AU': 'patlolla_2012',
    }


def test_the_list_is_the_register():
    rows = re.findall(r'^\| ([A-Z]+) \| `(\w+)` \| .+ \| .+ \| ([\w ]+) \|$',
                      (ROOT / 'validation' / 'DATASETS.md').read_text(encoding='utf-8'), re.M)
    assert [dict(zip(('letter', 'dataset', 'source'), r, strict=True)) for r in rows] == REGISTER


def test_the_readme_names_the_files_that_were_not_checked():
    text = (ROOT / 'README.md').read_text(encoding='utf-8')
    passage = text.split('**Which files were checked against their papers.**', 1)[1]
    passage = passage.split('| Files |', 1)[0]
    named = set(re.findall(r'([A-Z]+) `(\w+)`', passage))
    assert named == {(e['letter'], e['dataset']) for e in REGISTER
                     if e['source'] in ('not checked', 'does not match')}


def test_report(tmp_path):
    folder = ROOT / 'validation' / 'datasets'
    results = va.run_all_datasets(str(folder))
    _, path = va.generate_master_report(results, str(tmp_path), emit_parity_pngs=False)
    text = Path(path).read_text(encoding='utf-8')
    for e in REGISTER:
        assert (f"| {e['letter']} | {e['dataset']} | {e['source']} |" in text) == \
            (e['source'] not in OUTSIDE)
    # A folder of the user's own has no letters and no empty table.
    assert va._register_report_lines({'mine_2027': {}}) == []


def test_is_packaged():
    assert '"dataset_register.json"' in (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'dataset_register.json' in (ROOT / 'ValidatePorosity.spec').read_text(encoding='utf-8')
    assert json.loads((ROOT / 'validation' / 'dataset_register.json').read_text(encoding='utf-8'))
