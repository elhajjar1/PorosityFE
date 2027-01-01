"""The examples in the docstrings of ``porosity_fe`` run and give what they say."""

import doctest
import importlib
import pkgutil

import pytest

import porosity_fe

#: Arrays and long lines may be printed with other blanks.
_FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS


def _examples() -> dict[str, list[doctest.DocTest]]:
    """The docstrings with examples of every module of the package."""
    finder = doctest.DocTestFinder(exclude_empty=True)
    found = {}
    for info in pkgutil.walk_packages(porosity_fe.__path__, 'porosity_fe.'):
        module = importlib.import_module(info.name)
        tests = [test for test in finder.find(module, info.name) if test.examples]
        if tests:
            found[info.name] = tests
    return found


EXAMPLES = _examples()


@pytest.mark.parametrize('name', EXAMPLES)
def test_docstring_examples(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)             # an example that writes a file
    runner = doctest.DocTestRunner(optionflags=_FLAGS, verbose=False)
    report: list[str] = []
    for test in EXAMPLES[name]:
        runner.run(test, out=report.append)
    assert runner.summarize(verbose=False).failed == 0, ''.join(report)


def test_the_examples_are_found():
    """The numbers these two give went out of date unnoticed (#283)."""
    names = {test.name for tests in EXAMPLES.values() for test in tests}
    assert {'porosity_fe.material_cards.degraded_ply',
            'porosity_fe.fe.solver.FESolver.progressive_failure'} <= names
