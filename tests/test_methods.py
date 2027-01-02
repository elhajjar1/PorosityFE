"""The established and the research methods (:mod:`porosity_fe.methods`): one
list, which the documentation, the README and the command line follow."""

import importlib
import re
import warnings
from functools import reduce
from pathlib import Path

import numpy as np
import pytest

import porosity_fe
from porosity_fe.cli import _build_arg_parser, main
from porosity_fe.methods import METHODS, SECTION_MEANING, method

ROOT = Path(__file__).resolve().parent.parent


def _page(path):
    """A page without its code blocks."""
    return re.sub(r'```.*?```', '', (ROOT / path).read_text(encoding='utf-8'), flags=re.S)


class TestList:
    def test_keys_and_sections(self):
        assert len({m.key for m in METHODS}) == len({m.title for m in METHODS}) == len(METHODS)
        assert list(SECTION_MEANING) == ['established', 'research']
        order = [list(SECTION_MEANING).index(m.section) for m in METHODS]
        assert order == sorted(order) and set(order) == {0, 1}

    @pytest.mark.parametrize('entry', METHODS, ids=lambda m: m.key)
    def test_every_field_is_filled(self, entry):
        for name in ('summary', 'evidence', 'limits'):
            text = getattr(entry, name)
            assert len(text) > 20 and 'TODO' not in text and text.endswith('.'), name
            assert not re.search(r'[`*]|\s\s|\n', text), name
        assert entry.entry_points and entry.docs

    @pytest.mark.parametrize('entry', METHODS, ids=lambda m: m.key)
    def test_names_options_and_pages_exist(self, entry):
        for name in entry.entry_points:
            if name.split('.')[0].islower() and '.' in name:    # in a module of its own
                importlib.import_module('porosity_fe.' + name.split('.')[0])
            reduce(getattr, name.split('.'), porosity_fe)
        options = {o for a in _build_arg_parser()._actions for o in a.option_strings}
        assert set(entry.options) <= options
        page, _, anchor = entry.docs.partition('#')
        headings = re.findall(r'^#+ (.+)$', (ROOT / f'docs/{page}.md').read_text(
            encoding='utf-8'), flags=re.M)
        slugs = [re.sub(r'[^\w\- ]', '', h.lower()).strip().replace(' ', '-') for h in headings]
        assert not anchor or anchor in slugs

    def test_lookup(self):
        assert method(METHODS[0].key) is METHODS[0]
        with pytest.raises(KeyError, match="No method 'magic'"):
            method('magic')


class TestEverythingFollowsTheList:
    @pytest.mark.parametrize('section', list(SECTION_MEANING))
    def test_documentation_page(self, section):
        found = re.findall(r'^## (.+)$', _page(f'docs/{section}.md'), flags=re.M)
        titles = [m.title for m in METHODS if m.section == section]
        assert found[:len(titles)] == titles
        others = {m.title for m in METHODS if m.section != section}
        assert not others & set(found)

    @pytest.mark.parametrize('section', list(SECTION_MEANING))
    def test_readme(self, section):
        text = _page('README.md').split(f'\n### {section.capitalize()}\n', 1)[1]
        text = re.split(r'\n#{1,3} ', text)[0]
        found = re.findall(r'^- \*\*(.+?)\*\*', text, flags=re.M)
        assert found == [m.title for m in METHODS if m.section == section]

    def test_command_line_lists_them(self, capsys):
        assert main(['--list-methods']) == 0
        out = capsys.readouterr().out
        established, research = out.split('\nRESEARCH\n')
        for m in METHODS:
            assert ('\n' + m.title + '\n' in established) == (m.section == 'established')
            assert ('\n' + m.title + '\n' in research) == (m.section == 'research')

    def test_option_groups_are_marked(self):
        groups = {g.title: {o for a in g._group_actions for o in a.option_strings}
                  for g in _build_arg_parser()._action_groups}
        marked = set().union(*(v for k, v in groups.items() if k.endswith('[research]')))
        assert {'--progressive', '--delam-growth', '--envelope'} <= marked
        assert not marked & {'--fe', '--material-cards', '--vp'}

    def test_packaged(self):
        import tomllib
        packages = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))[
            'tool']['setuptools']['packages']
        for init in (ROOT / 'porosity_fe').rglob('__init__.py'):
            assert '.'.join(init.parent.relative_to(ROOT).parts) in packages

    def test_every_option_belongs_to_a_method(self):
        """Every option of an opt-in group is on the list."""
        claimed = {o for m in METHODS for o in m.options}
        for group in _build_arg_parser()._action_groups[2:]:
            for action in group._group_actions:
                assert claimed & set(action.option_strings), action.option_strings

    @pytest.mark.parametrize('section', list(SECTION_MEANING))
    def test_the_snippets_run(self, section, tmp_path, monkeypatch, capsys):
        """The Python blocks of a page, in order, in an empty directory."""
        monkeypatch.chdir(tmp_path)
        text = (ROOT / f'docs/{section}.md').read_text(encoding='utf-8')
        blocks = re.findall(r'```python\n(.*?)```', text, flags=re.S)
        assert len(blocks) > 8
        namespace: dict = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for block in blocks:
                exec(compile(block, f'docs/{section}.md', 'exec'), namespace)


class TestTheRule:
    @pytest.fixture(scope='class')
    @staticmethod
    def errors():
        """By property, over the datasets, in percent: the mean error of the model
        and of assuming no effect of the voids, and the mean loss of the model
        and of the tests."""
        from validation.validate_all import run_all_datasets
        found: dict[str, list] = {}
        for dataset in run_all_datasets().values():
            for name, entry in dataset.items():
                kept = ~np.asarray(entry['baseline'], dtype=bool)
                measured = np.asarray(entry['experimental'], dtype=float)[kept]
                predicted = np.asarray(entry['predicted'], dtype=float)[kept]
                found.setdefault(name, []).append(
                    [100 * np.mean(np.abs(p - measured) / measured) for p in (predicted, 1.0)]
                    + [100 * np.mean(1.0 - x) for x in (predicted, measured)])
        return {name: np.mean(v, axis=0) for name, v in found.items()}

    def test_established_beats_assuming_no_effect(self, errors):
        """The strengths by more than the in-plane moduli; the README has the
        numbers. The exceptions are the strength in tension
        (:meth:`test_in_tension_the_law_is_no_closer`) and the shear modulus
        (:meth:`test_the_shear_modulus_misses_most_of_the_loss`)."""
        table = _page('README.md').split('Assuming no effect of voids |\n', 1)[1]
        rows = [[float(x) for x in re.findall(r'([\d.]+)%', line)]
                for line in table.splitlines()[1:11]]
        names = ['ilss', 'tensile_strength', 'tensile_modulus', 'compression_modulus',
                 'transverse_tensile_modulus', 'transverse_tensile_strength',
                 'flexural_modulus', 'compression_strength', 'shear_strength', 'shear_modulus']
        for name, row in zip(names, rows, strict=True):
            assert errors[name][:2] == pytest.approx(row, abs=0.051), name
            if name != 'tensile_strength':
                assert errors[name][0] < errors[name][1], name
            if name not in ('flexural_modulus', 'shear_modulus'):
                assert errors[name][2] > 0.5 * errors[name][3], name
        assert {name: errors[name][0] / errors[name][1] for name in names
                if name.endswith('strength') or name == 'ilss'} == pytest.approx({
            'ilss': 0.440, 'tensile_strength': 1.000, 'compression_strength': 0.635,
            'shear_strength': 0.480, 'transverse_tensile_strength': 0.572}, abs=0.005)

    def test_the_transverse_modulus_does(self, errors):
        """It did not while the voids were taken to sit in the resin."""
        assert errors['transverse_tensile_modulus'][:2] == pytest.approx([1.7, 4.2], abs=0.051)
        assert errors['transverse_tensile_modulus'][2:] == pytest.approx([5.35, 3.86], abs=0.01)

    def test_the_shear_modulus_misses_most_of_the_loss(self, errors):
        """Closer than assuming no effect, but far less than half of the mean loss, so the
        rule does not hold for it, and the method that gives it says so. If this fails
        the model or the data have changed: rewrite what the method and the page say."""
        assert errors['shear_modulus'] == pytest.approx([9.45, 11.34, 2.56, 9.58], abs=0.01)
        assert 'The shear modulus does not meet the rule of this section' in \
            method('stiffness').limits
        page = ' '.join(_page('docs/established.md').split())
        assert 'For the shear modulus without your own data. It does not meet the rule' in page
        assert page.count('does not meet the rule') == 2

    def test_in_tension_the_law_is_no_closer(self, errors):
        """With the coupons of Elhajjar 2025 as measured the law in tension ties with
        assuming no effect. If this fails the coefficient or the data have changed:
        rewrite what the method, the page and the README say."""
        assert errors['tensile_strength'][:2] == pytest.approx([8.9, 8.9], abs=0.051)
        assert 'law in tension does not meet the rule of this section: it is no closer than ' \
            'assuming no effect' in method('empirical_knockdown').limits
        assert 'Tension does not meet the rule of this page' in ' '.join(
            _page('docs/established.md').split())

    def test_the_flexural_modulus_misses_most_of_the_loss(self, errors):
        """Why it is a research method. If this fails the model has improved."""
        assert errors['flexural_modulus'][2:] == pytest.approx([2.54, 11.77], abs=0.05)
        assert method('flexure').section == 'research'
