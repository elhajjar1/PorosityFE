"""The numbers the documentation quotes (``scripts/doc_numbers.py``, #286).

The quick cases run everywhere; ``POROSITY_FE_DOC_NUMBERS=1`` adds the slow ones.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'doc_numbers.py'


def _load():
    if 'doc_numbers' not in sys.modules:
        spec = importlib.util.spec_from_file_location('doc_numbers', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules['doc_numbers'] = module
        spec.loader.exec_module(module)
    return sys.modules['doc_numbers']


doc_numbers = _load()
Quote = doc_numbers.Quote
CASES = doc_numbers.load_cases()


@pytest.mark.parametrize('name', [n for n, c in CASES.items() if not c.slow])
def test_quick_numbers(name):
    assert doc_numbers.run(name)[2] == []


@pytest.mark.skipif(os.environ.get('POROSITY_FE_DOC_NUMBERS') != '1',
                    reason='minutes of FE solves: set POROSITY_FE_DOC_NUMBERS=1')
@pytest.mark.parametrize('name', [n for n, c in CASES.items() if c.slow])
def test_slow_numbers(name):
    assert doc_numbers.run(name)[2] == []


class TestComparison:
    @pytest.fixture()
    def page(self, tmp_path, monkeypatch):
        (tmp_path / 'page.md').write_text(
            '# One\n\nAt 3 % voids the plate keeps 0.812 of its\nstrength, 1,250 MPa.\n\n'
            '| 1 | 0.50 |\n\n## Two\n\n| 1 | 0.75 |\n', encoding='utf-8')
        (tmp_path / 'module.py').write_text(
            'TEXT = ("It is 15.2 % off on "\n        "19 sets.")\n'
            '# The peak is\n# 3.5 there.\n', encoding='utf-8')
        monkeypatch.setattr(doc_numbers, 'REPO', tmp_path)
        doc_numbers._raw.cache_clear()
        yield 'page.md'
        doc_numbers._raw.cache_clear()

    def test_rounded_values_agree_across_lines(self, page):
        words = 'keeps {} of its strength, {} MPa'
        assert doc_numbers.problems(Quote(page, words, (0.8124, 1250.4))) == []
        wrong, = doc_numbers.problems(Quote(page, words, (0.8126, 1250.4)))
        assert wrong == ("page.md: 0.812 is 0.8126, in 'keeps 0.812 of its strength, "
                         "1,250 MPa'")
        assert doc_numbers.problems(Quote(page, words, (None, 1250.4))) == []

    def test_a_missing_sentence_is_reported(self, page):
        wrong, = doc_numbers.problems(Quote(page, 'the beam keeps {}', (1.0,)))
        assert 'not on the page any more' in wrong
        assert doc_numbers.problems(Quote(page, '{}', (1.0,), section='## Three')) == [
            "page.md: no section '## Three'"]

    def test_section_ends_at_the_next_heading(self, page):
        assert doc_numbers.problems(Quote(page, '| 1 | {} |', (0.5,), section='# One')) == []
        assert doc_numbers.problems(Quote(page, '| 1 | {} |', (0.75,), section='## Two')) == []
        assert len(doc_numbers.problems(Quote(page, '| 1 | {} |', (0.5,)))) == 1   # both are read

    def test_strings_and_comments_of_a_module(self, page):
        assert doc_numbers.problems(Quote('module.py', '{} % off on {} sets', (15.18, 19))) == []
        assert doc_numbers.problems(Quote('module.py', 'The peak is {} there', (3.46,))) == []

    def test_not_a_number_never_agrees(self, page):
        assert doc_numbers.problems(Quote(page, 'keeps {} of', (float('nan'),)))

    def test_one_value_per_place(self):
        with pytest.raises(ValueError, match='1 places for 2 values'):
            Quote('page.md', 'keeps {}', (1.0, 2.0))


def test_a_case_that_fails_is_reported_and_the_others_run(monkeypatch):
    def broken():
        raise RuntimeError('no such mesh')

    cases = {'a.broken': doc_numbers.Case('a.broken', broken, False),
             'a.empty': doc_numbers.Case('a.empty', lambda: [], False)}
    monkeypatch.setattr(doc_numbers, 'load_cases', lambda: cases)
    assert doc_numbers.run('a.broken')[1:3] == (0, ['the case failed: RuntimeError: no such mesh'])
    assert doc_numbers.run('a.empty')[1:3] == (0, ['the case quotes nothing'])


def test_command_line(capsys):
    assert doc_numbers.main(['--list']) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(CASES) and all(': ' in line for line in listed)
    with pytest.raises(SystemExit):
        doc_numbers.main(['no.such_case'])
