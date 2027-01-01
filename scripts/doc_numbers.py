#!/usr/bin/env python3
"""Recompute the numbers the documentation quotes and list those that moved.

Changing a default leaves numbers behind that nobody recomputes. Each case in
``scripts/doc_number_cases/`` computes some of them again and says where they
stand: a :class:`Quote` is the sentence or table row as the page has it, with
``{}`` for each number.

    python scripts/doc_numbers.py                    # every case
    python scripts/doc_numbers.py --quick            # without the slow ones
    python scripts/doc_numbers.py --page fe.md       # the cases of one page
    python scripts/doc_numbers.py --list
    python scripts/doc_numbers.py --jobs 4

A number agrees when it is the computed value rounded to the digits the page
gives. The exit code is 1 when one does not, or when a sentence is no longer on
its page. Do not only replace a number that moved: read the sentences around it,
which may draw a conclusion from it.

``tests/test_doc_numbers.py`` runs the quick cases, and the slow ones with
``POROSITY_FE_DOC_NUMBERS=1``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import logging
import re
import sys
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CASES_DIR = Path(__file__).resolve().parent / 'doc_number_cases'

#: A number on a page: a sign, thousands with commas, decimals, an exponent.
_NUMBER = r'([-+−–]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?)'
#: Share of the last digit's half unit a value may miss it by: two platforms may
#: round a value that lies on the edge to either side.
_EDGE = 1.005


@dataclass(frozen=True)
class Quote:
    """Numbers of one sentence or table row of a page, and what they should be.

    Attributes
    ----------
    page : str
        Path of the file from the repository's root: a documentation page, or a
        module whose docstrings or texts quote numbers.
    text : str
        The words on the page, ``{}`` for each number to check; line breaks and
        runs of blanks do not count. Numbers written out are part of the words.
    values : tuple of float or None
        The computed values, in the page's units, one per ``{}``; ``None`` for a
        number that another case checks.
    section : str, optional
        Text that comes before the quote, such as the heading it stands under,
        when the same words are also elsewhere: the search starts there and ends
        at the next heading.
    """

    page: str
    text: str
    values: tuple[float | None, ...]
    section: str = ''

    def __post_init__(self) -> None:
        object.__setattr__(self, 'values', tuple(
            None if v is None else float(v) for v in self.values))
        if self.text.count('{}') != len(self.values):
            raise ValueError(f"{self.page}: {self.text.count('{}')} places for "
                             f"{len(self.values)} values in {self.text!r}.")


@dataclass(frozen=True)
class Case:
    """A function that computes some documented numbers (see :func:`case`)."""

    name: str
    function: Callable[[], Iterable[Quote]]
    slow: bool

    @property
    def description(self) -> str:
        return (self.function.__doc__ or '').strip().split('\n')[0]


_CASES: dict[str, Case] = {}


def case(function: Callable[[], Iterable[Quote]] | None = None, *, slow: bool = False):
    """Register ``function``, which returns or yields :class:`Quote` objects.

    ``slow=True`` for one that takes more than a few seconds.
    """
    def register(f: Callable[[], Iterable[Quote]]) -> Callable[[], Iterable[Quote]]:
        name = f"{f.__module__.rsplit('.', 1)[-1]}.{f.__name__}"
        if name in _CASES:
            raise ValueError(f"Two cases are named {name!r}.")
        _CASES[name] = Case(name, f, slow)
        return f

    return register if function is None else register(function)


def load_cases() -> dict[str, Case]:
    """Every case of ``scripts/doc_number_cases/``, by name."""
    # The case modules import ``case`` and ``Quote`` from this one.
    sys.modules.setdefault('doc_numbers', sys.modules[__name__])
    if str(CASES_DIR) not in sys.path:
        sys.path.append(str(CASES_DIR))           # for their shared helpers
    for path in sorted(CASES_DIR.glob('[!_]*.py')):
        name = f'doc_number_cases.{path.stem}'
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    return dict(sorted(_CASES.items()))


# ----------------------------------------------------------------------
# Reading a page
# ----------------------------------------------------------------------
def _flat(text: str) -> str:
    return ' '.join(text.split())


@cache
def _raw(page: str) -> str:
    text = (REPO / page).read_text(encoding='utf-8')
    if page.endswith('.py'):
        # Strings continued on the next line, and comments over several lines.
        text = re.sub(r'"\s*\n\s*f?"', '', text)
        text = re.sub(r"'\s*\n\s*f?'", '', text)
        text = re.sub(r'\n\s*#:? ?', ' ', text)
    return text


def _searched(quote: Quote) -> str:
    """The part of the page ``quote`` is looked for in."""
    raw = _raw(quote.page)
    if not quote.section:
        return _flat(raw)
    start = raw.find(quote.section)
    if start < 0:
        raise LookupError(f"{quote.page}: no section {quote.section!r}")
    start += len(quote.section)
    end = re.compile(r'^#{1,6} |^[=~^-]{4,}\s*$', re.M).search(raw, start)
    return _flat(raw[start:end.start() if end else None])


def _tolerance(token: str) -> float:
    """Half a unit of the last digit ``token`` gives."""
    mantissa, _, exponent = token.lower().partition('e')
    decimals = len(mantissa.partition('.')[2])
    return 0.5 * 10.0 ** (int(exponent or 0) - decimals) * _EDGE


def problems(quote: Quote) -> list[str]:
    """What is wrong with ``quote``: empty when the page agrees."""
    try:
        text = _searched(quote)
    except LookupError as exc:
        return [str(exc)]
    parts = [re.escape(part) for part in _flat(quote.text).split('{}')]
    found = list(re.finditer(_NUMBER.join(parts), text))
    if not found:
        return [f"{quote.page}: not on the page any more: {_flat(quote.text)!r}"]
    out = []
    for match in found:
        shown = [(token, value) for token, value in
                 zip(match.groups(), quote.values, strict=True)
                 if value is not None
                 and not abs(_value(token) - value) <= _tolerance(token)]
        if shown:
            changes = ', '.join(f"{token} is {value:.6g}" for token, value in shown)
            out.append(f"{quote.page}: {changes}, in {match.group(0)!r}")
    return out


def _value(token: str) -> float:
    return float(token.replace(',', '').replace('−', '-').replace('–', '-'))


def run(name: str) -> tuple[str, int, list[str], float]:
    """``(name, numbers checked, problems, seconds)`` of one case."""
    start = time.perf_counter()
    logger = logging.getLogger('porosity_fe_analysis')
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            quotes = list(load_cases()[name].function())
    except Exception as exc:  # noqa: BLE001 - the other cases still run
        return (name, 0, [f"the case failed: {type(exc).__name__}: {exc}"],
                time.perf_counter() - start)
    finally:
        logger.setLevel(level)
    if not quotes:
        return name, 0, ["the case quotes nothing"], time.perf_counter() - start
    wrong = [line for quote in quotes for line in problems(quote)]
    checked = sum(value is not None for quote in quotes for value in quote.values)
    return name, checked, wrong, time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('names', nargs='*', help="cases to run (default all)")
    parser.add_argument('--quick', action='store_true', help="leave out the slow cases")
    parser.add_argument('--page', help="only cases whose module name contains this page's name")
    parser.add_argument('--list', action='store_true', help="list the cases and exit")
    parser.add_argument('--jobs', type=int, default=1, metavar='N', help="cases at a time")
    args = parser.parse_args(argv)
    cases = load_cases()
    unknown = [n for n in args.names if n not in cases]
    if unknown:
        parser.error(f"unknown case {', '.join(unknown)}; see --list")
    chosen = [c for c in cases.values() if (not args.names or c.name in args.names)
              and not (args.quick and c.slow)
              and (not args.page or Path(args.page).stem.lower() in c.name.split('.')[0])]
    if args.list:
        for c in chosen:
            print(f"{c.name}{' (slow)' if c.slow else ''}: {c.description}")
        return 0
    if not chosen:
        parser.error("no case matches")
    total = moved = 0
    names = [c.name for c in chosen]
    with concurrent.futures.ProcessPoolExecutor(max(1, args.jobs)) as pool:
        for name, numbers, wrong, seconds in pool.map(run, names):
            total, moved = total + numbers, moved + len(wrong)
            print(f"{'FAIL' if wrong else 'ok  '} {name}: {numbers} numbers, {seconds:.1f} s",
                  flush=True)
            for line in wrong:
                print(f"     {line}")
    print(f"{total} numbers in {len(names)} cases; "
          + (f"{moved} quotes to correct." if moved else "all agree."))
    return 1 if moved else 0


if __name__ == '__main__':
    sys.modules['doc_numbers'] = sys.modules[__name__]
    sys.exit(main())
