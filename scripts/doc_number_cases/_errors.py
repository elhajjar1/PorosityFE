"""Errors against the validation datasets, in per cent, for the cases in ``datasets.py``."""

from __future__ import annotations

import os
from functools import cache

import numpy as np

from validation.validate_all import (
    _MODULUS_PROPS,
    _run_one_dataset_fe,
    compute_mae,
    run_all_datasets,
    run_all_datasets_fe,
    summarize_mae,
    summarize_mae_by_range,
)


@cache
def empirical() -> dict:
    """The empirical solver on every dataset."""
    return run_all_datasets()


@cache
def finite_element(ultimate: bool = True, strength: str = 'empirical',
                   criterion: str | None = None) -> dict:
    """The FE solver on every strength and modulus dataset."""
    return run_all_datasets_fe(ultimate=ultimate, strength_degradation=strength,
                               failure_criterion=criterion)


def errors(results: dict) -> dict[str, float]:
    """Mean error per property, over the datasets that measured it, with
    ``'strengths'`` and ``'moduli'`` over all of either kind."""
    found: dict[str, list[float]] = {}
    for entries in results.values():
        for name, entry in entries.items():
            if name.startswith('G_'):
                continue
            kind = 'moduli' if name in _MODULUS_PROPS else 'strengths'
            for key in (name, kind):
                found.setdefault(key, []).append(entry['mae'])
    return {name: float(np.mean(values)) for name, values in found.items()}


def no_effect(results: dict) -> dict[str, float]:
    """The same errors of assuming that voids do nothing."""
    found: dict[str, list[float]] = {}
    for entries in results.values():
        for name, entry in entries.items():
            if name.startswith('G_'):
                continue
            measured = np.asarray(entry['experimental'], dtype=float)
            counted = ~np.asarray(entry['baseline'], dtype=bool)
            error = compute_mae(np.ones(counted.sum()), measured[counted])
            kind = 'moduli' if name in _MODULUS_PROPS else 'strengths'
            for key in (name, kind):
                found.setdefault(key, []).append(error)
    return {name: float(np.mean(values)) for name, values in found.items()}


def headline() -> dict:
    """The headline and its split at the 5 % voids the laws are calibrated to."""
    results = empirical()
    return {'all': summarize_mae(results), 'ranges': summarize_mae_by_range(results)}


#: The datasets that measured the compressive strength.
COMPRESSION = ('nettles_2013', 'uhl_1988', 'elhajjar_2025', 'cinquin_2007_qi')


def kinking() -> dict[str, float]:
    """The first-ply error of ``failure_criterion='larc04'`` on each of them."""
    from porosity_fe import io
    folder = os.path.join(os.path.dirname(os.path.dirname(io.__file__)), 'validation', 'datasets')
    return {name: _run_one_dataset_fe(os.path.join(folder, f'{name}.json'), 'empirical',
                                      'larc04', False)[1]['compression_strength']['mae']
            for name in COMPRESSION}
