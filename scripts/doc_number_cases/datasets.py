"""Errors against the validation datasets, on every page that quotes them."""

import numpy as np
from _errors import empirical, errors, finite_element, headline, kinking, no_effect
from doc_numbers import Quote, case

README = 'README.md'
ESTABLISHED = 'docs/established.md'
RESEARCH = 'docs/research.md'
FAILURE = 'docs/theory/failure.md'
WHATSNEW = 'docs/whatsnew.md'
CLI = 'docs/cli.rst'
METHODS = 'porosity_fe/methods/established.py'
METHODS_RESEARCH = 'porosity_fe/methods/research.py'
DOCSTRINGS = 'porosity_fe/fe/failure.py'

#: The strengths as the pages name them, in the order of their tables.
STRENGTHS = {'Tension': 'tensile_strength', 'Compression': 'compression_strength',
             'In-plane shear': 'shear_strength', 'Transverse tension': 'transverse_tensile_strength',
             'Interlaminar shear': 'ilss'}
#: The rows of the README's table.
README_ROWS = {
    'ILSS (short-beam shear)': 'ilss', 'Tensile strength': 'tensile_strength',
    'Tensile modulus': 'tensile_modulus', 'Compression modulus': 'compression_modulus',
    'Transverse tensile modulus': 'transverse_tensile_modulus',
    'Transverse tensile strength': 'transverse_tensile_strength',
    'Flexural modulus (D-matrix CLT)': 'flexural_modulus',
    'Compression strength': 'compression_strength', 'Shear strength': 'shear_strength',
    'Shear modulus (A-matrix CLT)': 'shear_modulus'}


def _failure_table(column, fe, law=None):
    """The rows of the table of ``failure.md``, with the errors ``fe`` in ``column``
    and those of the empirical solver in the last one."""
    rows = {**STRENGTHS, 'All strengths': 'strengths'}
    for label, name in rows.items():
        values = [None] * 5
        values[column] = fe[name]
        values[4] = None if law is None else law[name]
        label = label.replace('Interlaminar shear', 'Interlaminar shear (first ply in both)')
        count = {'Tension': 7, 'Compression': 4, 'In-plane shear': 4, 'Transverse tension': 5,
                 'All strengths': 39}.get(label, 19)
        yield Quote(FAILURE, f'| {label} | {count} | ' + ' | '.join(['{} %'] * 5) + ' |', values)


def _count(results, name):
    return sum(name in entries for entries in results.values())


@case
def empirical_errors():
    """The empirical solver and lamination theory: by property, and up to 5 % voids."""
    results, law, nothing = empirical(), errors(empirical()), no_effect(empirical())
    for label, name in README_ROWS.items():
        yield Quote(README, f'| {label} | {{}} | {{}}% | {{}}% |',
                    (_count(results, name), law[name], nothing[name]))
    ranges = headline()['ranges']
    sides, every = ranges['by_property'], headline()['all']
    for label, name in STRENGTHS.items():
        within, beyond = (sides[name][side]['mae'] for side in ('within', 'beyond'))
        yield Quote(ESTABLISHED, f'| {label} | {{}} | {{}} % | {{}} % | {{}} % |',
                    (_count(results, name), law[name], within, beyond))
    yield Quote(ESTABLISHED, 'Assuming that voids do nothing is {} % off over the same 39 sets',
                (nothing['strengths'],))
    yield Quote(ESTABLISHED, 'the law and assuming no effect are both {} % off there',
                (law['tensile_strength'],))
    yield Quote(ESTABLISHED, 'the law is {} % off in tension and {} % in compression',
                [results['elhajjar_2025'][name]['mae']
                 for name in ('tensile_strength', 'compression_strength')])
    yield Quote(ESTABLISHED, 'assuming no effect is {} % off. Nine sets', (nothing['ilss'],))
    for side, label in (('within', 'Up to 5 % voids'), ('beyond', 'Beyond')):
        whole = ranges[side]
        yield Quote(README, f'| {label} ({{}}) | **{{}}%** | {{}} | {{}}% | {{}}% | {{}}% |',
                    (whole['n_points'], whole['property_weighted_mae'], whole['n_entries'],
                     *(sides[name][side]['mae'] for name in (
                         'ilss', 'compression_strength', 'transverse_tensile_strength'))))
    yield Quote(README, '- Property-weighted: **{}%** across {} (dataset, property) pairs',
                (every['property_weighted_mae'], every['n_entries']))
    yield Quote(README, '- Point-weighted: **{}%** across {} individual',
                (every['point_weighted_mae'], every['n_points']))
    yield Quote(WHATSNEW, 'to {} %: {} % up to the 5 % voids the laws are calibrated to and {} % '
                          'beyond',
                (every['property_weighted_mae'], ranges['within']['property_weighted_mae'],
                 ranges['beyond']['property_weighted_mae']))
    yield Quote(METHODS, 'default law (Judd-Wright) is {} % off on average, where assuming no '
                         'effect of voids is {} %: {} % in tension, {} % in compression, {} % in '
                         'in-plane shear, {} % in interlaminar shear and {} % in transverse tension',
                (law['strengths'], nothing['strengths'], law['tensile_strength'],
                 law['compression_strength'], law['shear_strength'], law['ilss'],
                 law['transverse_tensile_strength']))
    moduli = ('tensile_modulus', 'compression_modulus', 'transverse_tensile_modulus',
              'shear_modulus')
    yield Quote(METHODS, 'the tensile modulus is {} % off, the compressive one {} %, the '
                         'transverse modulus {} % and the shear modulus {} %; assuming no effect '
                         'of voids is {}, {}, {} and {} % off',
                (*(law[name] for name in moduli), *(nothing[name] for name in moduli)))
    yield Quote(RESEARCH, 'Seven sets of flexure tests: {} % off, where assuming that voids do '
                          'nothing is {} % off',
                (law['flexural_modulus'], nothing['flexural_modulus']))
    yield Quote(RESEARCH, 'the empirical path is {} % off and the finite-element path',
                (law['compression_strength'],))


@case(slow=True)
def finite_element_errors_at_the_ultimate_load():
    """``validate_porosity --fe``."""
    found = finite_element()
    fe, law = errors(found), errors(empirical())
    pairs = [entry['mae'] for entries in found.values() for entry in entries.values()]
    yield Quote(README, '| Moduli (structural stiffness) | {} | {}% | {}% (CLT) |',
                (sum(_count(found, name) for name in README_ROWS.values() if 'modulus' in name),
                 fe['moduli'], law['moduli']))
    yield Quote(README, '| Strengths (ultimate load; interlaminar shear: first-ply failure) | '
                        '39 | {}% | {}% (Judd-Wright) |', (fe['strengths'], law['strengths']))
    yield Quote(README, '| All | {} | {}% (', (len(pairs), np.mean(pairs)))
    names = ('compression_strength', 'tensile_strength', 'shear_strength', 'ilss',
             'transverse_tensile_strength')
    yield Quote(README, 'The FE strength error is {} % in compression, {} % in tension, {} % in '
                        'in-plane shear, {} % in interlaminar shear and {} % in transverse tension',
                [fe[name] for name in names])
    yield Quote(README, 'error falls from 12.5 % at first-ply failure to {} %, no closer',
                (fe['tensile_strength'],))
    yield Quote(ESTABLISHED, 'as far off as the empirical law and as assuming no effect, {} %',
                (fe['tensile_strength'],))
    yield Quote(RESEARCH, 'In tension only: {} % off over seven datasets', (fe['tensile_strength'],))
    yield Quote(METHODS_RESEARCH, 'the ultimate load is {} % off, where first-ply',
                (fe['tensile_strength'],))
    yield Quote(WHATSNEW, 'the FE error falls from 12.5 to {} %', (fe['tensile_strength'],))
    yield Quote(WHATSNEW, 'The FE moduli are off by {} % on average and the FE strengths, at the '
                          'ultimate load of each coupon, by {} %', (fe['moduli'], fe['strengths']))
    yield from _failure_table(0, fe, law)
    yield Quote(DOCSTRINGS, 'which are what the coupon tests measure, {} % and {} %, against {} % '
                            'for the empirical solver',
                (fe['strengths'], None, law['strengths']))
    yield Quote(CLI, 'the FE moduli are off by {} %, as laminate theory is, and the FE strengths '
                     "by {} %, about the empirical pipeline's {} %",
                (fe['moduli'], fe['strengths'], law['strengths']))


@case(slow=True)
def finite_element_errors_at_the_first_ply():
    """``validate_porosity --fe --fe-first-ply``."""
    found = finite_element(ultimate=False)
    fe = errors(found)
    beams = {name: entries['ilss']['mae'] for name, entries in found.items() if 'ilss' in entries}
    nine = ('bender_2020', 'bowles_1992', 'costa_2001_tape', 'gagauz_2017_8552',
            'gagauz_2017_m21', 'goodwin_1997_5h', 'goodwin_1997_plain', 'jeong_1997_pmr15',
            'olivier_1995_t2h')
    chosen = sorted(beams[name] for name in nine)
    rest = [mae for name, mae in beams.items() if name not in nine]
    for page, text in ((ESTABLISHED, 'are {} to {} % off and the other ten {} % on average'),
                       (METHODS, '{2} % on ten of them and {0} to {1} % on nine')):
        values = (chosen[0], chosen[-1], float(np.mean(rest)))
        if '{2}' in text:
            text, values = text.format('{}', '{}', '{}'), (values[2], *values[:2])
        yield Quote(page, text, values)
    yield Quote(ESTABLISHED, '**How far off it was.** {} % on {} sets of interlaminar shear tests',
                (fe['ilss'], len(beams)))
    yield Quote(ESTABLISHED, 'By strength the errors are {} % in tension, {} % in compression, '
                             '{} % in in-plane shear, {} % in interlaminar shear and {} % in '
                             'transverse tension',
                [fe[name] for name in ('tensile_strength', 'compression_strength',
                                       'shear_strength', 'ilss', 'transverse_tensile_strength')])
    yield from _failure_table(1, fe)
    yield Quote(DOCSTRINGS, 'absolute error of {} % with it and of {} %', (fe['strengths'], None))
    yield Quote(METHODS, 'it is {} % off on the moduli (20 sets of tests) and {} % on the strengths',
                (fe['moduli'], fe['strengths']))
    yield Quote(README, '(Tsai-Wu) instead: {} % over the strengths and {} % in tension',
                (fe['strengths'], fe['tensile_strength']))
    yield Quote(CLI, '8.9 % to {} % and all the strengths to {} %',
                (fe['tensile_strength'], fe['strengths']))


@case(slow=True)
def stiffness_heuristic_errors():
    """``validate_porosity --fe --fe-strength stiffness``."""
    fe = errors(finite_element(strength='stiffness'))
    yield from _failure_table(2, fe)
    yield Quote(README, 'is off by {} % on the strengths: it scales them', (fe['strengths'],))
    yield Quote(README, 'as close as the default only in tension ({} %)', (fe['tensile_strength'],))
    yield Quote(RESEARCH, 'the stiffness-based rule.** {} % off over the 39', (fe['strengths'],))
    yield Quote(METHODS_RESEARCH, 'The stiffness-based strengths are {} % off over 39 sets',
                (fe['strengths'],))
    yield Quote(WHATSNEW, 'strength rule is off by {} %', (fe['strengths'],))
    yield Quote(CLI, 'Its strengths are off by {} %', (fe['strengths'],))
    yield Quote(FAILURE, 'the FE strengths are off by {} % on average over the', (fe['strengths'],))


@case(slow=True)
def kinking_errors():
    """``failure_criterion='larc04'`` against the compression tests."""
    found = kinking()
    mean = float(np.mean(list(found.values())))
    yield Quote(RESEARCH, 'Compression, over four datasets: {} % off', (mean,))
    yield Quote(RESEARCH, 'By dataset: {} % (`nettles_2013`), {} % (`uhl_1988`), {} % '
                          '(`elhajjar_2025`) and {} % (`cinquin_2007_qi`)', list(found.values()))
    yield Quote(METHODS_RESEARCH, 'compression tests on porous laminates it is {} % off', (mean,))
    yield Quote(WHATSNEW, 'predicts the four compression datasets to {} %', (mean,))
