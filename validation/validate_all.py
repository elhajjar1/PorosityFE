#!/usr/bin/env python3
"""Master validation runner: loads all datasets and runs model predictions."""

import dataclasses
import functools
import glob
import json
import logging
import os
import sys
import textwrap
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict

import jsonschema
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Append (not insert(0, ...)) so a file dropped next to this script can't
# shadow a stdlib / site-packages module of the same name on import (#29).
# pip-installing the package makes this unnecessary; it only matters for
# source-layout / direct `python validation/validate_all.py` runs.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from porosity_fe_analysis import (
    LABEL_MAE_PCT,
    MATERIALS,
    CompositeMesh,
    EmpiricalSolver,
    MaterialProperties,
    PorosityField,
    _configure_matplotlib_style,
    compute_degraded_clt_flexural_modulus,
    compute_degraded_clt_moduli,
)
from porosity_fe import (
    Calibration,
    FESolver,
    ToughnessKnockdown,
    fit_knockdown,
    toughness_knockdown_factor,
)
from porosity_fe._types import _DEFAULT_STRENGTH_DEGRADATION as _DEFAULT_FE_STRENGTH
from porosity_fe._types import _UNRECORDED_STRENGTH_DEGRADATION
from porosity_fe.empirical import _VP_CALIBRATION_MAX
from porosity_fe.homogenization import _DEFAULT_POROSITY_DEGRADATION, _check_porosity_degradation

# Share the project-wide rcParams (fonts, DPI, cividis colormap, etc.)
# with the static-PNG path in ``porosity_fe_analysis`` and the Streamlit
# app in ``app.py`` so all three cannot drift (#53).
_configure_matplotlib_style()


class ValidationError(Exception):
    """Raised when a dataset fails schema validation."""
    pass


_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'schemas', 'validation_dataset_schema.json')
_SCHEMA = None


def _get_schema() -> Dict[str, Any]:
    global _SCHEMA
    if _SCHEMA is None:
        try:
            with open(_SCHEMA_PATH, encoding='utf-8') as f:
                _SCHEMA = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.exception("Failed to load validation schema")
            raise ValueError(
                f"Failed to load validation schema from {_SCHEMA_PATH!r}: "
                f"{type(e).__name__}: {e}"
            ) from e
    return _SCHEMA


def load_dataset(path: str) -> Dict[str, Any]:
    """Load and validate a validation dataset JSON file.

    Raises ValidationError if the file cannot be read or parsed as JSON, or
    fails schema validation, so one bad file is a load error of that dataset
    and not of the whole run.
    """
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValidationError(
            f"Dataset {path} could not be read: {type(e).__name__}: {e}") from e
    try:
        jsonschema.validate(instance=data, schema=_get_schema())
    except jsonschema.ValidationError as e:
        raise ValidationError(f"Dataset {path} failed schema: {e.message}") from e
    return data


_REGISTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'dataset_register.json')


def load_dataset_register() -> list:
    """The bundled datasets by letter, in the order they were registered.

    Each entry has the ``letter`` (``'A'`` to ``'Z'``, then ``'AA'``...), the
    ``dataset`` (the file name without ``.json``) and ``source``, how the numbers
    of the file stand to the paper it cites: ``'checked'`` (read from its tables,
    figures or text), ``'not checked'`` or ``'does not match'``. A letter stays with
    its dataset: a new one takes the next letter at the end, and one that leaves
    the database keeps its entry with ``source`` ``'removed'``, so no letter is
    used twice. ``'held back'`` is a paper that was studied and
    not entered.
    """
    with open(_REGISTER_PATH, encoding='utf-8') as f:
        return json.load(f)


# Mapping from a dataset's (fiber, matrix) pair to a named preset in
# ``porosity_fe.MATERIALS``.  Every strength or modulus dataset shipped under
# ``validation/datasets/`` MUST have an entry here (the toughness ones need
# none); ``resolve_material`` raises ``KeyError`` on a missing key rather than
# silently defaulting to ``T700_epoxy`` (issue #34).  When adding a new dataset,
# map its pair to the closest preset by the modulus class of the fibre and the
# kind of matrix, or add a preset to ``MATERIALS`` first if none is close.
#
# Generic "Carbon / epoxy" labels (Jeong 1997, Olivier 1995) are mapped to
# ``T700_epoxy`` only because the source papers do not name the fibre or
# matrix system explicitly; this is the closest defensible generic carbon
# preset.  Mapping AS4/3501-6 to the dedicated ``AS4_3501_6_epoxy`` preset
# (rather than ``T700_epoxy``) corrects a systematic IM-class vs.
# standard-modulus mismatch flagged in issue #34.
_FIBER_MATRIX_TO_PRESET = {
    ('T700', 'TDE85 epoxy'): 'T700_epoxy',
    ('T700GC-12K-31E', '#2510 epoxy'): 'T700_epoxy',
    ('T700', 'epoxy'): 'T700_epoxy',
    ('HTA 24k', 'EHkF 420 epoxy'): 'HTA_EHkF420_epoxy',
    ('IM7', '8551-7 epoxy'): 'IM7_8551_epoxy',
    ('T300', '924 epoxy'): 'T300_934_epoxy',
    ('T300', '976 epoxy'): 'T300_934_epoxy',
    ('T300', '934 epoxy'): 'T300_934_epoxy',
    ('T300', '914 epoxy'): 'T300_934_epoxy',
    ('Carbon fiber (PEEK-CF60)', 'PEEK (thermoplastic)'): 'CF_PEEK',
    ('AS4', '3501-6 epoxy'): 'AS4_3501_6_epoxy',
    ('AS4 fabric', '3501-6 epoxy'): 'AS4_3501_6_epoxy',
    # Generic-carbon datasets where the source paper does not name the
    # fibre/matrix system. T700_epoxy is the closest defensible match
    # for a standard-modulus carbon/epoxy.
    ('Carbon', 'epoxy'): 'T700_epoxy',
    ('Carbon fiber', 'epoxy'): 'T700_epoxy',
    # An unnamed intermediate-modulus fibre with a 180 C-cure epoxy
    # (Cinquin et al. 2007): IM7/8552 is the closest preset of that class.
    ('Intermediate-modulus carbon', '180 C-cure epoxy'): 'IM7_8552_epoxy',
    ('IM7', '8552 epoxy'): 'IM7_8552_epoxy',
    ('AS4', 'PEEK (thermoplastic)'): 'CF_PEEK',
    # Named systems without a preset: the closest one by the modulus class of
    # the fibre and the kind of matrix.
    ('IMA', 'M21 epoxy'): 'IM7_8552_epoxy',
    ('T800', '5320 epoxy'): 'T800_epoxy',
    ('UTS50', '#135 epoxy'): 'T700_epoxy',
    ('HTS 12k', '6376C epoxy'): 'HTA_EHkF420_epoxy',
    ('AS4 fabric', 'Araldite F epoxy'): 'AS4_3501_6_epoxy',
    # Polyimide laminates (Jeong 1997, an unnamed fabric; Bowles 1992). No
    # preset has such a matrix; the interlaminar shear law does not read the
    # material.
    ('Carbon fabric', 'PMR-15 polyimide'): 'T700_epoxy',
    ('AS4', 'PMR-15 polyimide'): 'AS4_3501_6_epoxy',
    # Interlaminar shear only, whose law does not read the material.
    ('Carbon fabric', 'vinyl hybrid'): 'T700_epoxy',
    ('Carbon fabric', 'F584 epoxy'): 'T700_epoxy',
    ('IM7', '977-2 epoxy'): 'IM7_8552_epoxy',
}


def resolve_material(dataset: Dict[str, Any], strict: bool | None = None) -> MaterialProperties:
    """Build a MaterialProperties instance from a dataset's material block.

    Takes the preset of ``MATERIALS`` that ``_FIBER_MATRIX_TO_PRESET`` names for
    the fiber and the matrix, then overrides ``n_plies`` and
    ``fiber_volume_fraction`` from the dataset.

    Behaviour as of issue #34: a missing (fiber, matrix) entry in
    ``_FIBER_MATRIX_TO_PRESET`` is now always a hard ``KeyError`` — the prior
    silent fallback to ``'T700_epoxy'`` masked at least three material
    mismatches (AS4/3501-6, HTA/EHkF420, generic Carbon/epoxy) that
    systematically inflated the reported MAE on Ghiorse_1993 and similar
    datasets.  Callers wanting different physics should pass an explicit
    ``MaterialProperties`` instance, or add a preset+mapping entry.

    Parameters
    ----------
    dataset:
        A validated dataset dict containing a ``'material'`` block.
    strict:
        Deprecated and ignored. As of #34 the function raises ``KeyError``
        on an unknown ``(fiber, matrix)`` pair regardless; passing it emits
        a ``DeprecationWarning``.

    Raises
    ------
    KeyError
        When the ``(fiber, matrix)`` pair is not present in
        ``_FIBER_MATRIX_TO_PRESET``.  The message names the dataset, the
        missing key, and the available presets so the fix is mechanical:
        map the pair to the closest preset in ``_FIBER_MATRIX_TO_PRESET``
        (adding one to ``porosity_fe/materials.py`` if none is close).
    """
    if strict is not None:
        warnings.warn(
            "resolve_material(strict=...) is ignored and will be removed in "
            "2.0; an "
            "unknown (fiber, matrix) pair always raises KeyError.",
            DeprecationWarning, stacklevel=2)
    m = dataset['material']
    key = (m['fiber'], m['matrix'])
    if key not in _FIBER_MATRIX_TO_PRESET:
        dataset_name = dataset.get('reference', str(key))
        raise KeyError(
            f"No material preset for (fiber={key[0]!r}, matrix={key[1]!r}) "
            f"in dataset {dataset_name!r}. Add an entry to "
            f"validation.validate_all._FIBER_MATRIX_TO_PRESET, or supply a "
            f"custom MaterialProperties. Available presets: "
            f"{sorted(MATERIALS)}."
        )
    preset_name = _FIBER_MATRIX_TO_PRESET[key]
    base = MATERIALS[preset_name]
    return dataclasses.replace(
        base,
        n_plies=m['n_plies'],
        fiber_volume_fraction=m['fiber_volume_fraction'],
    )


_PROPERTY_TO_MODE = {
    'compression_strength': 'compression',
    'tensile_strength': 'tension',
    # 'transverse_tensile_strength' is matrix-dominated (failure controlled by
    # matrix/interface, not fibers), so it routes to the dedicated
    # 'transverse_tension' mode in EmpiricalSolver (alpha = 6.6) rather than the
    # fiber-dominated longitudinal tension (alpha = 3.9).  See GitHub issue #35.
    'transverse_tensile_strength': 'transverse_tension',
    'shear_strength': 'shear',
    'ilss': 'ilss',
}


#: Interlaminar toughness properties and their fracture mode. They are
#: predicted by the porosity-toughness law (``porosity_fe.toughness``), not
#: by the empirical strength pipeline, and are reported apart from the
#: strength / modulus headline MAE (``summarize_toughness_mae``).
_TOUGHNESS_PROPERTY_TO_MODE = {
    'G_Ic': 'I',
    'G_IIc': 'II',
}
_TOUGHNESS_PROPS = frozenset(_TOUGHNESS_PROPERTY_TO_MODE)


def _point_tags(prop_data: Dict[str, Any], key: str, n: int) -> list:
    """A toughness block's ``stage`` / ``precrack`` tag, one per point."""
    tag = prop_data[key]
    tags = [tag] * n if isinstance(tag, str) else list(tag)
    if len(tags) != n:
        raise ValueError(
            f"{key!r} has {len(tags)} entries for {n} points; give one string "
            "or one entry per point.")
    return tags


def _summary_tag(tags: list) -> str:
    """One tag for a block: the common value, else ``'mixed'``."""
    return tags[0] if len(set(tags)) == 1 else 'mixed'


def predict_toughness(dataset: Dict[str, Any], prop_key: str, vp_pcts,
                      sigma_Vp: float = 0.002,
                      toughness_knockdown: Any = 'exponential'):
    """Predict normalized interlaminar toughness at each porosity level.

    ``G_c(Vp) / G_c(Vp_baseline) = f(Vp) / f(Vp_baseline)`` with the
    porosity-toughness law ``f`` of :func:`porosity_fe.toughness_knockdown_factor`
    (default: the exponential law with its uncalibrated placeholders,
    ``b_I = 6.2``, ``b_II = 14`` per unit ``Vp``), for the mode of
    ``prop_key`` (``'G_Ic'`` mode I, ``'G_IIc'`` mode II). The material does
    not enter: the law is a ratio. The 1-sigma band re-evaluates the law at
    ``Vp -/+ sigma_Vp`` as :func:`predict_strength` does.

    Parameters
    ----------
    dataset:
        Validated dataset dict.
    prop_key:
        ``'G_Ic'`` or ``'G_IIc'``.
    vp_pcts:
        Iterable of porosity percentages at which to evaluate.
    sigma_Vp:
        One-sigma Vp measurement uncertainty as a fraction (0.002 = 0.2
        vol-%).
    toughness_knockdown:
        The law (a ``ToughnessKnockdown``, a law name, a callable or
        ``None``).

    Returns
    -------
    (predicted, predicted_band):
        Normalized toughness and ``(lower, upper)`` 1-sigma bounds.
    """
    mode = _TOUGHNESS_PROPERTY_TO_MODE[prop_key]
    baseline_vp = dataset.get('baseline_porosity_pct', 0.0) / 100.0

    def _f(vp_frac):
        vp_frac = float(min(max(vp_frac, 0.0), 1.0))
        return float(toughness_knockdown_factor(vp_frac, mode, toughness_knockdown))

    f_base = _f(baseline_vp) if baseline_vp > 1e-9 else 1.0
    predicted = []
    predicted_band = []
    for vp in vp_pcts:
        vp_frac = vp / 100.0
        predicted.append(_f(vp_frac) / f_base)
        lo, hi = sorted((_f(vp_frac - sigma_Vp) / f_base, _f(vp_frac + sigma_Vp) / f_base))
        predicted_band.append((float(lo), float(hi)))
    return predicted, predicted_band


def predict_strength(dataset: Dict[str, Any], prop_key: str,
                     vp_pcts,
                     sigma_Vp: float = 0.002):
    """Predict normalized strength at each porosity level via Judd-Wright.

    Renormalized to the dataset's baseline_porosity_pct.

    Issue #65: also propagates an assumed Vp measurement uncertainty
    (``sigma_Vp``, default 0.2 vol-% as a fraction — typical microscopy
    resolution) into a one-sigma confidence band on each predicted point.

    Issue #144: bands are now built by re-evaluating the knockdown model
    at ``Vp - sigma_Vp`` and ``Vp + sigma_Vp`` (a two-point finite-
    difference) instead of the linear delta-method
    ``KD +/- |dKD/dVp| * sigma_Vp``.  For nonlinear knockdowns such as
    Judd-Wright's power law, the linear approximation under-/over-shoots
    by 10-20% at high Vp; the FD bands are exact at the model's own
    ``Vp +/- sigma_Vp`` endpoints and naturally asymmetric.  The band is
    normalized by the same baseline knockdown as the central prediction
    so it lives in the same "normalized strength" coordinates as the
    experimental points.

    Parameters
    ----------
    dataset:
        Validated dataset dict.
    prop_key:
        Property key in the dataset (e.g. ``'compression_strength'``).
    vp_pcts:
        Iterable of porosity percentages at which to evaluate.
    sigma_Vp:
        One-sigma Vp measurement uncertainty, expressed as a *fraction*
        (so 0.002 = 0.2 vol-%).  Defaults to 0.002 — typical optical-
        microscopy resolution for void-area measurements.

    Returns
    -------
    (predicted, predicted_band):
        ``predicted`` is the central list of normalized knockdowns (as
        before).  ``predicted_band`` is a parallel list of
        ``(lower, upper)`` 1-sigma bounds, also in normalized units.
    """
    mat = resolve_material(dataset)
    ply_angles = dataset['material']['ply_angles']
    mode = _PROPERTY_TO_MODE[prop_key]
    baseline_vp = dataset.get('baseline_porosity_pct', 0.0) / 100.0

    def _kd(vp_frac):
        # Clamp into the PorosityField-supported domain [0, 1]. The lower
        # edge of the 1-sigma band can otherwise dip below 0 for very low
        # Vp, which is unphysical and would raise from PorosityField.
        vp_frac = float(min(max(vp_frac, 0.0), 1.0))
        pf = PorosityField(mat, vp_frac, distribution='uniform')
        mesh = CompositeMesh(pf, mat, nx=10, ny=5,
                             nz=mat.n_plies, ply_angles=ply_angles)
        emp = EmpiricalSolver(mesh, mat, ply_angles=ply_angles)
        kd = emp.get_failure_load(mode=mode, model='judd_wright')['knockdown']
        return float(kd)

    if baseline_vp > 1e-9:
        kd_base = _kd(baseline_vp)
    else:
        kd_base = 1.0

    predicted = []
    predicted_band = []
    for vp in vp_pcts:
        vp_frac = vp / 100.0
        kd = _kd(vp_frac)
        norm = kd / kd_base
        # Two-point finite-difference 1-sigma propagation (#144). Evaluate
        # the (nonlinear) knockdown at Vp +/- sigma_Vp instead of using the
        # local derivative, so the resulting band is exact at the endpoints
        # and naturally asymmetric for power-law knockdowns. Normalization
        # is a constant w.r.t. Vp, so it falls straight through onto the
        # band. Clamping of Vp - sigma_Vp into [0, 1] happens inside _kd.
        kd_lower = _kd(vp_frac - sigma_Vp)
        kd_upper = _kd(vp_frac + sigma_Vp)
        norm_lower = kd_lower / kd_base
        norm_upper = kd_upper / kd_base
        # Knockdown is monotone-decreasing in Vp, so kd_upper <= kd_lower.
        # Order the tuple as (low, high) regardless, so downstream code
        # that assumes band[0] <= band[1] keeps working.
        lo, hi = sorted((norm_lower, norm_upper))
        predicted.append(float(norm))
        predicted_band.append((float(lo), float(hi)))
    return predicted, predicted_band


def predict_modulus(dataset: Dict[str, Any], prop_key: str,
                    vp_pcts, method: str = 'mori_tanaka',
                    porosity_degradation: str = _DEFAULT_POROSITY_DEGRADATION) -> list:
    """Predict normalized modulus at each porosity level via CLT.

    For flexural_modulus, uses D-matrix (bending) formulation.
    Otherwise uses A-matrix (membrane). ``porosity_degradation`` is that of
    :func:`porosity_fe.compute_degraded_clt_moduli`.
    """
    mat = resolve_material(dataset)
    ply_angles = dataset['material']['ply_angles']
    baseline_vp = dataset.get('baseline_porosity_pct', 0.0) / 100.0

    if prop_key == 'flexural_modulus':
        def compute_fn(vp):
            return compute_degraded_clt_flexural_modulus(
                mat, ply_angles, vp, method=method,
                porosity_degradation=porosity_degradation)['Ef_x']
    elif prop_key in ('transverse_tensile_modulus', 'shear_modulus',
                      'tensile_modulus', 'compression_modulus'):
        key_map = {
            'tensile_modulus': 'Ex',
            'compression_modulus': 'Ex',      # linear elastic: one modulus
            'transverse_tensile_modulus': 'Ey',
            'shear_modulus': 'Gxy',
        }
        extract = key_map[prop_key]

        def compute_fn(vp):
            return compute_degraded_clt_moduli(
                mat, ply_angles, vp, method=method,
                porosity_degradation=porosity_degradation)[extract]
    else:
        raise ValueError(f"Unknown modulus property: {prop_key}")

    base_val = compute_fn(baseline_vp) if baseline_vp > 1e-9 else compute_fn(0.0)
    return [float(compute_fn(vp / 100.0) / base_val) for vp in vp_pcts]


#: FE validation (opt-in, :func:`run_all_datasets_fe`). Per property: the FE
#: loading that reproduces the test, and the rotation (degrees) of the
#: dataset layup that puts the test direction on the FE ``x`` axis (the FE
#: solver has no transverse loading, so a transverse test is a tension test
#: of the layup turned by 90 degrees).
_FE_PROPERTY_LOADING = {
    'compression_strength': ('compression', 0.0),
    'tensile_strength': ('tension', 0.0),
    'transverse_tensile_strength': ('tension', 90.0),
    'shear_strength': ('shear', 0.0),
    'ilss': ('ilss', 0.0),
    'compression_modulus': ('compression', 0.0),
    'tensile_modulus': ('tension', 0.0),
    'transverse_tensile_modulus': ('tension', 90.0),
    'shear_modulus': ('shear', 0.0),
    'flexural_modulus': ('flexure_3pt', 0.0),
}

#: In-plane elements ``(nx, ny)`` of the FE validation meshes; each has one
#: element layer per ply. The coupon is fine enough to have interior
#: elements, away from the grips, whose first-ply-failure factor does not
#: move with the mesh; the porosity is uniform, so the normalized
#: predictions need no finer one.
_FE_VALIDATION_MESH = {
    'coupon': (12, 8),
    'ilss': (12, 2),
    'flexure_3pt': (24, 2),
}


#: Direction ``(N_x, N_y, N_xy)`` of the ultimate load of each coupon test.
_ULTIMATE_DIRECTIONS = {'tension': (1.0, 0.0, 0.0), 'compression': (-1.0, 0.0, 0.0),
                        'shear': (0.0, 0.0, 1.0)}


def _strength_quantity(loading: str, failure_criterion: str | None,
                       ultimate: bool) -> tuple[str, str]:
    """What stands for the strength of a test, ``'ultimate_load'`` or
    ``'first_ply_failure'``, and its failure criterion.

    The short beam has no ultimate load (progressive failure takes the coupons
    only). Without a ``failure_criterion`` an ultimate load takes maximum stress and
    a first-ply failure Tsai-Wu, the solver's default, which does not say which mode
    fails and so cannot follow the failures; asking for the two together raises
    ``ValueError``.
    """
    if ultimate and failure_criterion == 'tsai_wu':
        raise ValueError(
            "failure_criterion='tsai_wu' does not say which mode fails, so it has no "
            "ultimate load. Use another criterion, or the first-ply-failure loads "
            "(ultimate=False).")
    if ultimate and loading in _ULTIMATE_DIRECTIONS:
        return 'ultimate_load', failure_criterion or 'max_stress'
    return 'first_ply_failure', failure_criterion or 'tsai_wu'


def _fe_value(mat: MaterialProperties, ply_angles, vp_frac: float,
              loading: str, strength: bool,
              strength_degradation: str = _DEFAULT_FE_STRENGTH,
              failure_criterion: str | None = None, ultimate: bool = True) -> float:
    """One FE analysis of a validation test: its stiffness, or its strength.

    The stiffness is the structural stiffness over the pristine one
    (``FieldResults.knockdown``). The strength of a coupon is its ultimate load, as
    in the test: the failures are followed after the first ply
    (:meth:`FESolver.progressive_failure` with gripped edges). The short beam, and
    with ``ultimate=False`` every test, takes the first-ply-failure
    load of the interior elements: the load factor itself for the
    force-controlled short-beam test, the factor times the effective
    modulus for the strain-controlled coupons, whose factor multiplies the
    applied strain. Only ratios of two values of one test are meaningful.
    The criterion is that of :func:`_strength_quantity`.
    """
    quantity, criterion = _strength_quantity(loading, failure_criterion, ultimate)
    pf = PorosityField(mat, vp_frac, distribution='uniform')
    nz = mat.n_plies
    if strength and quantity == 'ultimate_load':
        # Uniform porosity: one column of elements is exact.
        column = CompositeMesh(pf, mat, nx=1, ny=1, nz=nz, ply_angles=ply_angles)
        return FESolver(
            column, mat, pf, ply_angles=ply_angles,
            strength_degradation=strength_degradation).progressive_failure(
            resultants=_ULTIMATE_DIRECTIONS[loading], reference=False,
            failure_criterion=criterion).ultimate_stress
    if loading == 'ilss':
        nx, ny = _FE_VALIDATION_MESH['ilss']
        mesh = CompositeMesh.for_ilss(pf, mat, nx=nx, ny=ny, nz=nz,
                                      ply_angles=ply_angles)
    elif loading == 'flexure_3pt':
        nx, ny = _FE_VALIDATION_MESH['flexure_3pt']
        mesh = CompositeMesh.for_flexure(pf, mat, nx=nx, ny=ny, nz=nz,
                                         ply_angles=ply_angles)
    else:
        nx, ny = _FE_VALIDATION_MESH['coupon']
        mesh = CompositeMesh(pf, mat, nx=nx, ny=ny, nz=nz,
                             ply_angles=ply_angles)
    with warnings.catch_warnings():
        # Thin plies on a coarse in-plane mesh: the aspect-ratio warning of
        # every solve says nothing about a ratio of two of them.
        warnings.simplefilter('ignore', UserWarning)
        fe = FESolver(mesh, mat, pf, ply_angles=ply_angles,
                      strength_degradation=strength_degradation).solve(
            loading, failure_criterion=criterion)  # type: ignore[arg-type]
    if not strength:
        return float(fe.knockdown)
    factor = fe.interior_first_ply_failure_load_factor
    if factor is None:
        factor = fe.first_ply_failure_load_factor
    if loading == 'ilss':
        return float(factor)
    return float(factor) * float(fe.effective_modulus)


def predict_fe(dataset: Dict[str, Any], prop_key: str, vp_pcts,
               strength_degradation: str = _DEFAULT_FE_STRENGTH,
               failure_criterion: str | None = None, ultimate: bool = True) -> list:
    """Predict a normalized property at each porosity level with the FE solver.

    Each level is one :class:`~porosity_fe.FESolver` analysis of the test the
    property comes from (:data:`_FE_PROPERTY_LOADING`) on a uniform
    porosity field, normalized like every prediction by the same
    solve at the dataset's ``baseline_porosity_pct``.

    - A modulus is the FE structural stiffness (the porous ply's
      stiffness at the local porosity).
    - A tensile, compressive or in-plane shear strength is the ultimate load of
      :meth:`FESolver.progressive_failure`, which follows the ply failures until the
      laminate collapses, as the test does. The interlaminar shear strength is the
      first-ply-failure load of the short beam (interior elements), and with
      ``ultimate=False`` so is every strength.
    - ``strength_degradation`` is the solver's: by default each
      ply strength follows the calibrated Judd-Wright law of its mode,
      the law the empirical path is compared with on the same data, so the
      comparison shows how well the FE path reproduces that law and is not an
      independent check. ``'stiffness'`` runs the
      heuristic ``sqrt(stiffness retention)`` instead, which is not fitted
      to coupon data; the moduli do not depend on the rule.
    - ``failure_criterion`` is the solver's: by default maximum stress for the
      ultimate loads and Tsai-Wu, which has none, for the first-ply failures. With
      ``'larc04'`` a compressive strength follows from the porous ply's
      shear strength and stiffness (fibre kinking), so no coefficient
      fitted to compression data enters it.

    Raises
    ------
    ValueError
        For a property with no FE test (the toughness properties: the FE
        fracture path is verified against the NASA benchmarks instead), and for
        the ultimate load by Tsai-Wu.
    """
    if prop_key not in _FE_PROPERTY_LOADING:
        raise ValueError(f"No FE validation test for property {prop_key!r}.")
    loading, rotation = _FE_PROPERTY_LOADING[prop_key]
    mat = resolve_material(dataset)
    ply_angles = [float(a) + rotation for a in dataset['material']['ply_angles']]
    strength = prop_key not in _MODULUS_PROPS
    baseline_vp = dataset.get('baseline_porosity_pct', 0.0) / 100.0

    base = _fe_value(mat, ply_angles, baseline_vp, loading, strength,
                     strength_degradation, failure_criterion, ultimate)
    return [float(_fe_value(mat, ply_angles, vp / 100.0, loading, strength,
                            strength_degradation, failure_criterion, ultimate) / base)
            for vp in vp_pcts]


def _baseline_anchors(vp_pcts, experimental, baseline_pct: float) -> list:
    """Per point, whether it is a normalization anchor: at the dataset's
    baseline void content with a normalized value of exactly 1. Its
    prediction is 1 by construction (every prediction is normalized to the
    baseline), so it carries no information and is left out of the MAE and
    the point count. A measured point at the baseline that is not 1 counts."""
    return [abs(float(v) - baseline_pct) <= 1e-9 and abs(float(e) - 1.0) <= 1e-12
            for v, e in zip(vp_pcts, experimental, strict=True)]


def compute_mae(predicted, experimental) -> float:
    """Mean absolute error in percent between predicted and experimental."""
    predicted = np.asarray(predicted, dtype=float)
    experimental = np.asarray(experimental, dtype=float)
    errs = np.abs(predicted - experimental) / np.maximum(np.abs(experimental), 1e-12) * 100.0
    return float(np.mean(errs))


def _aggregate_mae(results: Dict[str, Any], toughness: bool) -> Dict[str, float]:
    """MAE summary over the strength / modulus entries (``toughness=False``)
    or the interlaminar toughness entries (``toughness=True``)."""
    per_entry_mae = []
    per_entry_npts = []
    for ds_results in results.values():
        if 'error' in ds_results:
            continue
        for prop, r in ds_results.items():
            if (prop in _TOUGHNESS_PROPS) != toughness:
                continue
            if 'mae' in r and 'n_points' in r:
                per_entry_mae.append(r['mae'])
                per_entry_npts.append(r['n_points'])
    if not per_entry_mae:
        return {
            'property_weighted_mae': float('nan'),
            'point_weighted_mae': float('nan'),
            'n_entries': 0,
            'n_points': 0,
            'best_mae': float('nan'),
            'worst_mae': float('nan'),
        }
    mae_arr = np.asarray(per_entry_mae, dtype=float)
    npts_arr = np.asarray(per_entry_npts, dtype=float)
    return {
        'property_weighted_mae': float(np.mean(mae_arr)),
        'point_weighted_mae': float(np.average(mae_arr, weights=npts_arr)),
        'n_entries': int(mae_arr.size),
        'n_points': int(npts_arr.sum()),
        'best_mae': float(mae_arr.min()),
        'worst_mae': float(mae_arr.max()),
    }


def summarize_mae(results: Dict[str, Any]) -> Dict[str, float]:
    """Aggregate per-(paper, property) MAE numbers into overall summary.

    The property-weighted form gives each (paper, property) entry equal
    weight — this is what the README headline traditionally reports. The
    point-weighted form weights each individual (Vp, normalized) measurement
    equally — the more standard convention in regression-error reporting.
    They differ because datasets carry very different numbers of points: in the
    bundled database the largest sets, with 16 to 35 points, reach far beyond 5 %
    voids, where the laws are further off, and the point-weighted number is the
    higher one. See issue #36.

    Returns a dict with both numbers, the count of entries, and the
    individual extremes.

    The interlaminar toughness entries (``G_Ic``, ``G_IIc``) are left out:
    their law is an uncalibrated placeholder, so they are summarized apart
    by :func:`summarize_toughness_mae` and never move this headline.
    """
    return _aggregate_mae(results, toughness=False)


#: Void content (percent) the empirical laws are calibrated to. Points beyond
#: it are extrapolations: they stay in the headline MAE, which
#: :func:`summarize_mae_by_range` splits there.
CALIBRATED_VP_PCT = 100.0 * _VP_CALIBRATION_MAX


def summarize_mae_by_range(results: Dict[str, Any],
                           bound_pct: float = CALIBRATED_VP_PCT) -> Dict[str, Any]:
    """The headline MAE split at the void content the laws are calibrated to.

    Returns ``{'bound_pct', 'within', 'beyond', 'by_property'}``: the summary
    of :func:`summarize_mae` over the points up to ``bound_pct`` and over those
    above it (an entry with points on both sides counts in both, each time with
    the points of that side only), and, by property, the property-weighted MAE
    and the number of entries of each side. The baseline points are left out, as
    everywhere, and so are the toughness entries.
    """
    sides: Dict[str, Dict[str, Any]] = {'within': {}, 'beyond': {}}
    by_property: Dict[str, Dict[str, list]] = {}
    for name, entries in results.items():
        if 'error' in entries:
            continue
        for prop, r in entries.items():
            if prop in _TOUGHNESS_PROPS or not {'mae', 'vp_pcts', 'baseline'} <= r.keys():
                continue
            vp = np.asarray(r['vp_pcts'], dtype=float)
            scored = ~np.asarray(r['baseline'], dtype=bool)
            for side, mask in (('within', scored & (vp <= bound_pct + 1e-9)),
                               ('beyond', scored & (vp > bound_pct + 1e-9))):
                if not mask.any():
                    continue
                mae = compute_mae(np.asarray(r['predicted'], dtype=float)[mask],
                                  np.asarray(r['experimental'], dtype=float)[mask])
                sides[side].setdefault(name, {})[prop] = {
                    'mae': mae, 'n_points': int(mask.sum())}
                by_property.setdefault(prop, {'within': [], 'beyond': []})[side].append(mae)
    return {
        'bound_pct': float(bound_pct),
        'within': _aggregate_mae(sides['within'], toughness=False),
        'beyond': _aggregate_mae(sides['beyond'], toughness=False),
        'by_property': {prop: {side: {
            'mae': float(np.mean(maes)) if maes else float('nan'), 'n_entries': len(maes)}
            for side, maes in found.items()} for prop, found in by_property.items()},
    }


def _two_point_coefficient(x: np.ndarray, y: np.ndarray, model: str) -> float:
    """The coefficient of the law through two points, its void-free value free."""
    a, b = (float(v) for v in x)
    p, q = (float(v) for v in y)
    if model == 'judd_wright':
        return float(np.log(p / q) / (b - a))
    if model == 'power_law':
        return float(np.log(q / p) / np.log((1.0 - b) / (1.0 - a)))
    return (p - q) / (p * b - q * a)


def study_coefficients(results: Dict[str, Any], model: str = 'judd_wright',
                       bound_pct: float = CALIBRATED_VP_PCT) -> Dict[str, Dict[str, Any]]:
    """The coefficient of a knockdown law that each study supports on its own.

    By loading mode: ``{'calibrated', 'studies', 'mean', 'std', 'cov'}``. ``studies`` has
    one entry per dataset (one material and test condition: a paper may give
    several) with at least two void contents up to ``bound_pct``:
    the ``coefficient`` of :func:`porosity_fe.fit_knockdown` (free void-free
    strength, so the baseline coupons are a point like the others), its
    ``standard_error`` (``None`` for two points, which any law fits exactly),
    ``n_points`` and ``max_vp_pct``. ``mean`` and ``std`` are over the studies,
    each counted once; ``cov`` is the root mean square of their relative
    difference from the calibrated value, what that value does not say about the
    next laminate (``Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV``). Nothing is refitted: ``calibrated`` is what
    :class:`~porosity_fe.EmpiricalSolver` uses.
    """
    tables = {'judd_wright': Calibration.JUDD_WRIGHT_ALPHA_QI,
              'power_law': Calibration.POWER_LAW_N_QI,
              'linear': Calibration.LINEAR_BETA_QI}
    if model not in tables:
        raise ValueError(f"Unknown knockdown model {model!r}. Use one of {sorted(tables)}.")
    found: Dict[str, Dict[str, Any]] = {}
    for name, entries in sorted(results.items()):
        if 'error' in entries:
            continue
        for prop, r in entries.items():
            mode = _PROPERTY_TO_MODE.get(prop)
            if mode is None or 'vp_pcts' not in r:
                continue
            vp = np.asarray(r['vp_pcts'], dtype=float) / 100.0
            kept = vp <= bound_pct / 100.0 + 1e-12
            x, y = vp[kept], np.asarray(r['experimental'], dtype=float)[kept]
            if x.size < 2 or np.ptp(x) == 0.0:
                continue
            if x.size == 2:
                fitted, error = _two_point_coefficient(x, y, model), None
            else:
                fit = fit_knockdown(x, y, model)
                fitted, error = fit.coefficient, fit.standard_error
            found.setdefault(mode, {})[name] = {
                'coefficient': fitted, 'standard_error': error,
                'n_points': int(x.size), 'max_vp_pct': float(100.0 * x.max())}
    out = {}
    for mode, calibrated in tables[model].items():
        studies = found.get(mode, {})
        values = np.array([s['coefficient'] for s in studies.values()])
        out[mode] = {
            'calibrated': float(calibrated), 'studies': studies,
            'mean': float(values.mean()) if values.size else float('nan'),
            'std': float(values.std(ddof=1)) if values.size > 1 else float('nan'),
            'cov': (float(np.sqrt(np.mean((values / calibrated - 1.0) ** 2)))
                    if values.size else float('nan'))}
    return out


def coefficients_by_void_origin(results: Dict[str, Any], model: str = 'judd_wright',
                                bound_pct: float = CALIBRATED_VP_PCT,
                                datasets_dir: str | None = None) -> Dict[str, Dict[str, Any]]:
    """The coefficients of :func:`study_coefficients` by how the voids were made.

    By the ``method`` of each dataset's ``void_origin`` (``'consolidation
    pressure'``, ``'atmospheric cure'``, ``'resin infusion'``, ``'added agent'``,
    ``'not stated'``): ``{'studies', 'mean', 'std'}``. ``studies`` maps
    ``(dataset, mode)`` to the study's coefficient over the calibrated one of its
    mode, so that the modes can be put together; 1 is a study that follows the
    law. ``mean`` and ``std`` count each entry once. ``datasets_dir`` is where the
    files of ``results`` are (default: the bundled ones); a dataset without a file
    there is left out.
    """
    folder = datasets_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets')
    origin: Dict[str, str] = {}
    for name in results:
        path = os.path.join(folder, f'{name}.json')
        if os.path.isfile(path):
            origin[name] = load_dataset(path).get('void_origin', {}).get('method', 'not stated')
    found: Dict[str, Dict[tuple, float]] = {}
    for mode, m in study_coefficients(results, model, bound_pct).items():
        for name, s in m['studies'].items():
            if name in origin:
                found.setdefault(origin[name], {})[name, mode] = s['coefficient'] / m['calibrated']
    out = {}
    for method, studies in sorted(found.items(), key=lambda kv: (kv[0] == 'not stated', kv[0])):
        values = np.array(list(studies.values()))
        out[method] = {'studies': studies, 'mean': float(values.mean()),
                       'std': float(values.std(ddof=1)) if values.size > 1 else float('nan')}
    return out


def summarize_toughness_mae(results: Dict[str, Any]) -> Dict[str, float]:
    """MAE summary of the interlaminar toughness entries alone.

    The same keys as :func:`summarize_mae`, over the ``G_Ic`` / ``G_IIc``
    entries only. Exploratory: the porosity-toughness law is an
    uncalibrated placeholder and the data are few, so this is reported
    separately from the strength / modulus headline.
    """
    return _aggregate_mae(results, toughness=True)


_MODULUS_PROPS = {'compression_modulus', 'tensile_modulus',
                  'transverse_tensile_modulus', 'flexural_modulus',
                  'shear_modulus'}


def _run_one_dataset(path: str, porosity_degradation: str = _DEFAULT_POROSITY_DEGRADATION):
    """Compute the per-dataset MAE results for a single dataset JSON file.

    Returns ``(name, dataset_results)`` where ``dataset_results`` has the same
    shape the serial loop produced: either an ``{'error', 'error_type'}`` dict
    on a load failure, or a ``{prop_key: {...}}`` mapping.

    This is a *top-level* function (not a closure) so it is picklable and can
    be dispatched to a ``ProcessPoolExecutor`` worker.  It contains zero
    cross-dataset state, so running it in any order / any process yields
    byte-identical results to the serial path (the pipeline is deterministic
    and RNG-free).
    """
    name = os.path.basename(path).replace('.json', '')
    try:
        data = load_dataset(path)
    except ValidationError as e:
        logger.warning("Skipping dataset %s: %s", name, e)
        return name, {
            'error': str(e),
            'error_type': type(e).__name__,
        }

    dataset_results = {}
    for prop_key, prop_data in data['properties'].items():
        vp = prop_data['void_content_pct']
        exp = prop_data['normalized_values']
        try:
            # Checked for every property: numpy would broadcast a single
            # value against all the predictions, and an empty block gives a
            # NaN MAE that turns every headline aggregate into NaN.
            if not vp:
                raise ValueError("no data points.")
            if len(vp) != len(exp):
                raise ValueError(
                    f"{len(vp)} void contents for {len(exp)} values.")
            predicted_band = None
            extra: Dict[str, Any] = {}
            if prop_key in _MODULUS_PROPS:
                pred = predict_modulus(data, prop_key, vp,
                                       porosity_degradation=porosity_degradation)
            elif prop_key in _TOUGHNESS_PROPS:
                pred, predicted_band = predict_toughness(data, prop_key, vp)
                law = ToughnessKnockdown()
                mode = _TOUGHNESS_PROPERTY_TO_MODE[prop_key]
                stage = _point_tags(prop_data, 'stage', len(vp))
                precrack = _point_tags(prop_data, 'precrack', len(vp))
                extra = {
                    'category': 'toughness',
                    'mode': mode,
                    'stage': stage,
                    'precrack': precrack,
                    'law': law.describe(),
                    'uncalibrated': law.uses_placeholder(mode),
                }
            else:
                pred, predicted_band = predict_strength(data, prop_key, vp)
            anchors = _baseline_anchors(
                vp, exp, float(data.get('baseline_porosity_pct', 0.0)))
            scored = [i for i, a in enumerate(anchors) if not a]
            if not scored:
                raise ValueError("only baseline points; nothing to validate.")
            mae = compute_mae([pred[i] for i in scored], [exp[i] for i in scored])
            entry = {
                'vp_pcts': list(vp),
                'experimental': list(exp),
                'predicted': pred,
                'mae': mae,
                # The MAE and the point count leave out the normalization
                # anchors (_baseline_anchors); the lists above keep them,
                # and 'baseline' marks them.
                'n_points': len(scored),
                'n_baseline_points': len(vp) - len(scored),
                'baseline': anchors,
                **extra,
            }
            # Issue #65: surface a per-point 1-sigma validation band when
            # the analytic sensitivity is available (strength props go
            # through the closed-form EmpiricalSolver path).
            if predicted_band is not None:
                entry['predicted_band'] = predicted_band
            dataset_results[prop_key] = entry
        except Exception as e:
            # logger.exception() captures the traceback so a downstream
            # debug log (logging level DEBUG/INFO) shows *why* the
            # property prediction failed, rather than just the bare
            # string we surface in the JSON results (#19).
            logger.exception("Prediction failed for %s/%s", name, prop_key)
            dataset_results[prop_key] = {
                'error': str(e),
                'error_type': type(e).__name__,
            }
    return name, dataset_results


def _run_one_dataset_fe(path: str, strength_degradation: str = _DEFAULT_FE_STRENGTH,
                        failure_criterion: str | None = None, ultimate: bool = True):
    """The FE counterpart of :func:`_run_one_dataset`, for one dataset file.

    ``(name, dataset_results)`` with one entry per strength or modulus
    property: the keys of the empirical entry (``vp_pcts``,
    ``experimental``, ``predicted``, ``mae``, ``n_points``,
    ``n_baseline_points``, ``baseline``) plus ``loading`` (the FE loading),
    ``quantity`` (``'stiffness'``, ``'ultimate_load'`` or
    ``'first_ply_failure'``), ``strength_degradation`` and the
    ``failure_criterion`` the strength used (``None`` for a modulus).
    The toughness properties are left out. Top-level, so it can be sent to
    a worker process.
    """
    name = os.path.basename(path).replace('.json', '')
    try:
        data = load_dataset(path)
    except ValidationError as e:
        logger.warning("Skipping dataset %s: %s", name, e)
        return name, {'error': str(e), 'error_type': type(e).__name__}

    dataset_results = {}
    for prop_key, prop_data in data['properties'].items():
        if prop_key in _TOUGHNESS_PROPS:
            continue
        vp = prop_data['void_content_pct']
        exp = prop_data['normalized_values']
        loading = _FE_PROPERTY_LOADING[prop_key][0]
        quantity, criterion = ('stiffness', None) if prop_key in _MODULUS_PROPS \
            else _strength_quantity(loading, failure_criterion, ultimate)
        try:
            if not vp:
                raise ValueError("no data points.")
            if len(vp) != len(exp):
                raise ValueError(
                    f"{len(vp)} void contents for {len(exp)} values.")
            pred = predict_fe(data, prop_key, vp, strength_degradation,
                              failure_criterion, ultimate)
            anchors = _baseline_anchors(
                vp, exp, float(data.get('baseline_porosity_pct', 0.0)))
            scored = [i for i, a in enumerate(anchors) if not a]
            if not scored:
                raise ValueError("only baseline points; nothing to validate.")
            dataset_results[prop_key] = {
                'vp_pcts': list(vp),
                'experimental': list(exp),
                'predicted': pred,
                'mae': compute_mae([pred[i] for i in scored],
                                   [exp[i] for i in scored]),
                'n_points': len(scored),
                'n_baseline_points': len(vp) - len(scored),
                'baseline': anchors,
                'loading': loading,
                'quantity': quantity,
                'strength_degradation': strength_degradation,
                'failure_criterion': criterion,
            }
        except Exception as e:
            logger.exception("FE prediction failed for %s/%s", name, prop_key)
            dataset_results[prop_key] = {
                'error': str(e),
                'error_type': type(e).__name__,
            }
    return name, dataset_results


def _resolve_n_jobs(n_jobs: int) -> int:
    """Map the public ``n_jobs`` contract onto a concrete worker count.

    ``n_jobs <= 0`` (covers ``-1`` and ``0``) means "use all cores".
    ``os.cpu_count()`` can return ``None`` on exotic platforms; fall back to
    ``1`` (serial) there so we never crash on a missing CPU count.
    """
    if n_jobs <= 0:
        return os.cpu_count() or 1
    return n_jobs


def run_all_datasets(datasets_dir: str = None,
                      n_jobs: int = 1,
                      porosity_degradation: str = _DEFAULT_POROSITY_DEGRADATION) -> Dict[str, Any]:
    """Run predictions for all datasets, return nested MAE results.

    Parameters
    ----------
    datasets_dir:
        Directory of dataset JSON files (defaults to the bundled
        ``validation/datasets/``).
    n_jobs:
        Process-level parallelism for the per-dataset work.

        * ``1`` (default) keeps the original *serial* code path verbatim —
          zero behaviour change, fully deterministic, back-compatible.
        * ``>1`` distributes per-dataset work across that many worker
          processes via ``concurrent.futures.ProcessPoolExecutor``.
        * ``-1`` or ``0`` uses ``os.cpu_count()`` workers.

        Every ``(dataset)`` task is fully independent and the pipeline is
        RNG-free, so the returned dict is identical (same keys, same values)
        regardless of ``n_jobs``.  Results are always assembled in sorted
        dataset order, so dict iteration order is deterministic too.
    porosity_degradation:
        How voids lower the ply stiffness behind the moduli
        (:func:`porosity_fe.compute_degraded_clt_moduli`): ``'long_voids'``
        (default, the headline), ``'diluted'`` or ``'isotropic'``. The strengths do not
        depend on it.
    """
    _check_porosity_degradation(porosity_degradation)
    worker = _run_one_dataset if porosity_degradation == _DEFAULT_POROSITY_DEGRADATION \
        else functools.partial(_run_one_dataset, porosity_degradation=porosity_degradation)
    return _run_datasets(worker, datasets_dir, n_jobs)


def _run_datasets(worker, datasets_dir: str | None, n_jobs: int) -> Dict[str, Any]:
    """``worker`` over every dataset file, serially or across processes."""
    if datasets_dir is None:
        datasets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    'datasets')

    paths = sorted(glob.glob(os.path.join(datasets_dir, '*.json')))
    workers = _resolve_n_jobs(n_jobs)

    if workers <= 1 or len(paths) <= 1:
        # Serial path: byte-identical to the historical implementation.
        return {name: res for name, res in (worker(p) for p in paths)}

    # Parallel path: dispatch independent per-dataset tasks across processes,
    # then reassemble in sorted (== input) order so the result dict is
    # deterministic and identical to the serial path.
    by_name = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for name, dataset_results in executor.map(worker, paths):
            by_name[name] = dataset_results
    return {os.path.basename(p).replace('.json', ''):
            by_name[os.path.basename(p).replace('.json', '')]
            for p in paths}


def run_all_datasets_fe(datasets_dir: str = None,
                        n_jobs: int = 1,
                        strength_degradation: str = _DEFAULT_FE_STRENGTH,
                        failure_criterion: str | None = None,
                        ultimate: bool = True) -> Dict[str, Any]:
    """Run the FE solver against the strength and modulus datasets.

    The counterpart of :func:`run_all_datasets` for the FE path
    (:func:`predict_fe`): one FE solve per data point, on coarse meshes
    with one element layer per ply (about a minute for the bundled
    datasets, serially). The result has the shape of
    :func:`run_all_datasets`, without the toughness properties (a dataset
    with nothing else maps to an empty dict), so :func:`summarize_mae`
    summarizes it. It is reported apart from the empirical headline.

    ``strength_degradation`` is the rule of the FE ply strengths
    (``FESolver(strength_degradation=...)``): ``'empirical'`` (the
    solver's default), or the heuristic ``'stiffness'``. It is recorded on
    every entry; the moduli do not depend on it.
    The tension, compression and shear strengths are compared with the ultimate
    load of the laminate, which is what the tests measured
    (:meth:`FESolver.progressive_failure`); ``ultimate=False`` takes the load at the
    first ply failure instead, as the interlaminar shear strength does either way.
    ``failure_criterion`` is the solver's: by default maximum stress for the ultimate
    loads and Tsai-Wu for the first-ply failures. Each entry records its ``quantity``
    and its criterion.
    """
    from porosity_fe.fe.failure import SUPPORTED_FAILURE_CRITERIA, _check_strength_degradation
    _check_strength_degradation(strength_degradation)
    if failure_criterion is not None and failure_criterion not in SUPPORTED_FAILURE_CRITERIA:
        raise ValueError(f"Unknown failure_criterion {failure_criterion!r}. "
                         f"Use one of {list(SUPPORTED_FAILURE_CRITERIA)}.")
    _strength_quantity('', failure_criterion, ultimate)      # refuses Tsai-Wu once, up front
    options = {}
    if strength_degradation != _DEFAULT_FE_STRENGTH:
        options['strength_degradation'] = strength_degradation
    if failure_criterion is not None:
        options['failure_criterion'] = failure_criterion
    if not ultimate:
        options['ultimate'] = False
    worker = functools.partial(_run_one_dataset_fe, **options) if options \
        else _run_one_dataset_fe
    return _run_datasets(worker, datasets_dir, n_jobs)




def _emit_per_paper_band_pngs(results: Dict[str, Any], output_dir: str) -> list:
    """Emit one ``validation_<dataset>_band.png`` per dataset that has a band.

    Each PNG shows the predicted curve, the +/-1-sigma Vp band, and the
    experimental points, without error bars (the uncertainties a dataset
    records are not drawn).  Strengths and toughnesses only: the moduli have
    no such band.

    Returns the list of PNG paths written.
    """
    written = []
    for ds_name, ds_results in sorted(results.items()):
        if 'error' in ds_results:
            continue
        for prop, r in sorted(ds_results.items()):
            band = r.get('predicted_band')
            if band is None:
                continue
            vp = r['vp_pcts']
            exp = r['experimental']
            pred = r['predicted']
            lower = [b[0] for b in band]
            upper = [b[1] for b in band]
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            ax.fill_between(vp, lower, upper, alpha=0.25,
                            color='#1f77b4',
                            label=r'$\pm 1\sigma$ ($\sigma_{V_p}=0.2$ vol-%)')
            model = ('placeholder exponential, uncalibrated'
                     if r.get('category') == 'toughness' else 'Judd-Wright')
            ax.plot(vp, pred, '-', color='#1f77b4',
                    label=f'predicted ({model})')
            ax.plot(vp, exp, 'ko', label='experimental')
            ax.set_xlabel('Void content (%)')
            ax.set_ylabel('Normalized ' + prop.replace('_', ' '))
            ax.set_title(f"{ds_name} — {prop}")
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            png_path = os.path.join(
                output_dir, f'validation_{ds_name}_{prop}_band.png')
            plt.savefig(png_path)
            plt.close(fig)
            written.append(png_path)
    return written


# ----------------------------------------------------------------------
# Parity plots: predicted against measured, per property
# ----------------------------------------------------------------------

#: Panel titles of the parity figures, in panel order; a property that is
#: not listed is appended under its own name.
_PARITY_TITLES = {
    'compression_strength': 'Compression strength',
    'tensile_strength': 'Tensile strength',
    'shear_strength': 'In-plane shear strength',
    'ilss': 'Interlaminar shear strength',
    'transverse_tensile_strength': 'Transverse tensile strength',
    'compression_modulus': 'Compression modulus',
    'tensile_modulus': 'Tensile modulus',
    'transverse_tensile_modulus': 'Transverse tensile modulus',
    'shear_modulus': 'In-plane shear modulus',
    'flexural_modulus': 'Flexural modulus',
    'G_Ic': 'Mode I toughness G_Ic',
    'G_IIc': 'Mode II toughness G_IIc',
}

#: Half-width (percent of the measured value) of the band drawn around the
#: 1:1 line of a parity plot, and of the "within" count of its panels.
PARITY_BAND_PCT = 10.0

#: File names of the parity figures of :func:`generate_parity_plots`.
PARITY_PNG_EMPIRICAL = 'validation_parity_strength_modulus.png'
PARITY_PNG_TOUGHNESS = 'validation_parity_toughness.png'
PARITY_PNG_FE = 'validation_parity_fe.png'


def parity_points(results: Dict[str, Any],
                  toughness: bool | None = None) -> Dict[str, Dict[str, list]]:
    """The scored (measured, predicted) pairs of a validation run, by property.

    Parameters
    ----------
    results:
        The result of :func:`run_all_datasets` or :func:`run_all_datasets_fe`.
    toughness:
        ``True`` keeps the interlaminar toughness properties only, ``False``
        the strength and modulus ones only, ``None`` (default) all of them.

    Returns
    -------
    dict
        ``{property: {'dataset': [...], 'vp_pct': [...], 'measured': [...],
        'predicted': [...]}}``, the four lists parallel, one entry per data
        point. Measured and predicted values are normalized to the
        dataset's baseline. The baseline anchors (1 by construction, the
        entry's ``baseline`` mask) are left out, as they are from the MAE,
        and so are datasets and properties that failed. An entry without
        the mask (results built by hand) drops the points measured and
        predicted at exactly 1. Properties are in the panel order of the
        parity figures.
    """
    found: Dict[str, Dict[str, list]] = {}
    for ds_name, ds_results in sorted(results.items()):
        if 'error' in ds_results:
            continue
        for prop, entry in sorted(ds_results.items()):
            if 'error' in entry or 'skipped' in entry:
                continue
            if toughness is not None and (prop in _TOUGHNESS_PROPS) != toughness:
                continue
            rows = found.setdefault(
                prop, {'dataset': [], 'vp_pct': [], 'measured': [], 'predicted': []})
            anchors = entry.get('baseline')
            if anchors is None:
                # Results built by hand, without the mask of the runners.
                anchors = [float(e) == 1.0 and float(q) == 1.0
                           for e, q in zip(entry['experimental'], entry['predicted'],
                                           strict=True)]
            for vp, exp, pred, anchor in zip(
                    entry['vp_pcts'], entry['experimental'], entry['predicted'],
                    anchors, strict=True):
                if anchor:
                    continue
                rows['dataset'].append(ds_name)
                rows['vp_pct'].append(float(vp))
                rows['measured'].append(float(exp))
                rows['predicted'].append(float(pred))
    order = [p for p in _PARITY_TITLES if p in found]
    order += sorted(p for p in found if p not in _PARITY_TITLES)
    return {p: found[p] for p in order if found[p]['measured']}


def parity_statistics(points: Dict[str, list]) -> Dict[str, Any]:
    """Agreement of one property's parity points (:func:`parity_points`).

    ``mae`` (percent over the points, as :func:`compute_mae`),
    ``dataset_mae`` (the mean of the datasets' own MAEs, the
    property-weighted form of the report's tables), ``within_band`` (the
    fraction of points whose prediction is within :data:`PARITY_BAND_PCT`
    percent of the measured value), ``n_points``, ``n_datasets``, and the
    dataset with the largest MAE (``worst_dataset``, ``worst_mae``).
    """
    measured = np.asarray(points['measured'], dtype=float)
    predicted = np.asarray(points['predicted'], dtype=float)
    datasets = np.asarray(points['dataset'])
    err = np.abs(predicted - measured) / np.maximum(np.abs(measured), 1e-12) * 100.0
    per_dataset = {str(d): float(err[datasets == d].mean())
                   for d in sorted(set(datasets.tolist()))}
    worst = max(per_dataset, key=lambda d: per_dataset[d])
    return {
        'mae': float(err.mean()),
        'dataset_mae': float(np.mean(list(per_dataset.values()))),
        'within_band': float(np.mean(err <= PARITY_BAND_PCT)),
        'n_points': int(err.size),
        'n_datasets': len(per_dataset),
        'worst_dataset': worst,
        'worst_mae': per_dataset[worst],
    }


def _parity_panel(ax, points: Dict[str, list], title: str, norm) -> None:
    """One property's parity panel: the 1:1 line, the band and the points."""
    x = np.asarray(points['measured'], dtype=float)
    y = np.asarray(points['predicted'], dtype=float)
    vp = np.asarray(points['vp_pct'], dtype=float)
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max(), 1.0))
    pad = max(0.06 * (hi - lo), 0.02)
    lo, hi = max(lo - pad, 0.0), hi + pad
    line = np.array([lo, hi])
    band = PARITY_BAND_PCT / 100.0
    ax.fill_between(line, (1.0 - band) * line, (1.0 + band) * line, color='0.92',
                    linewidth=0, zorder=0)
    ax.plot(line, line, color='0.25', linewidth=1.2, zorder=2)
    order = np.argsort(vp, kind='stable')
    ax.scatter(x[order], y[order], c=vp[order], norm=norm, s=30, edgecolors='white',
               linewidths=0.7, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    stats = parity_statistics(points)
    several = stats['n_datasets'] > 1
    lines = [f"MAE {stats['mae']:.1f} % by point"
             + (f", {stats['dataset_mae']:.1f} % by dataset" if several else ""),
             f"{stats['n_points']} points in {stats['n_datasets']} "
             f"dataset{'s' if several else ''}, "
             f"{100.0 * stats['within_band']:.0f} % within ±{PARITY_BAND_PCT:g} %"]
    if several:
        lines.append(f"Largest dataset MAE: {stats['worst_dataset']} "
                     f"({stats['worst_mae']:.0f} %)")
    ax.set_title(title, loc='left', fontsize=11, pad=8 + 13 * len(lines))
    ax.annotate("\n".join(lines), xy=(0.0, 1.0), xycoords='axes fraction',
                xytext=(0, 5), textcoords='offset points', ha='left', va='bottom',
                fontsize=8, color='0.3', linespacing=1.35)


def _emit_parity_png(points: Dict[str, Dict[str, list]], path: str, title: str,
                     note: str, predicted_label: str = 'Predicted') -> str | None:
    """Write one parity figure (a panel per property of ``points``).

    Returns ``path``, or ``None`` (and writes nothing) without points.
    """
    props = list(points)
    if not props:
        return None
    ncols = min(3, len(props))
    nrows = -(-len(props) // ncols)
    width = 4.0 * ncols
    measured = np.concatenate([points[p]['measured'] for p in props])
    predicted = np.concatenate([points[p]['predicted'] for p in props])
    err = np.abs(predicted - measured) / np.maximum(np.abs(measured), 1e-12) * 100.0
    # No-break spaces keep a number and its unit on one line when wrapped.
    overall = (f"All panels: MAE {err.mean():.1f}\u00a0% over {err.size} points, "
               f"{100.0 * np.mean(err <= PARITY_BAND_PCT):.0f}\u00a0% within "
               f"±{PARITY_BAND_PCT:g}\u00a0%.")
    # The header is wrapped to the figure's width (about 8.5 characters of
    # the title and 13.5 of the note per inch) and the panels start below it.
    head = textwrap.fill(title, width=int(8.5 * width))
    body = "\n".join(textwrap.fill(line, width=int(13.5 * width))
                     for line in f"{note}\n{overall}".split("\n"))
    head_in = 0.27 * (head.count("\n") + 1)
    header = 0.15 + head_in + 0.1 + 0.18 * (body.count("\n") + 1)
    # One column is too narrow for the key beside the colour bar: stack them.
    stacked = ncols == 1
    foot = 2.1 if stacked else 1.3
    height = header + 4.1 * nrows + 0.3 + foot
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    vmax = max(max(points[p]['vp_pct']) for p in props)
    norm = matplotlib.colors.Normalize(0.0, vmax if vmax > 0.0 else 1.0)
    for k, prop in enumerate(props):
        ax = axes[k // ncols][k % ncols]
        _parity_panel(ax, points[prop], _PARITY_TITLES.get(prop, prop.replace('_', ' ')),
                      norm)
        if k % ncols == 0:
            ax.set_ylabel(f"{predicted_label} (fraction of baseline)", fontsize=10)
        if k + ncols >= len(props):
            ax.set_xlabel("Measured (fraction of baseline)", fontsize=10)
    for k in range(len(props), nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    fig.text(0.012, 1.0 - 0.15 / height, head, ha='left', va='top', fontsize=13,
             fontweight='bold')
    fig.text(0.012, 1.0 - (0.25 + head_in) / height, body, ha='left', va='top',
             fontsize=9, color='0.3', linespacing=1.4)
    fig.subplots_adjust(left=0.24 / ncols + 0.02, right=0.985,
                        top=1.0 - (header + 1.0) / height, bottom=foot / height,
                        wspace=0.3, hspace=0.75)
    cax = fig.add_axes((0.2, 0.55 / height, 0.7, 0.13 / height) if stacked
                       else (0.58, 0.55 / height, 0.38, 0.13 / height))
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm), cax=cax,
                            orientation='horizontal')
    colorbar.set_label('Void content (%)', fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    key = [plt.Line2D([], [], color='0.25', linewidth=1.2, label='1:1, perfect agreement'),
           matplotlib.patches.Patch(color='0.92',
                                    label=f'within ±{PARITY_BAND_PCT:g} % of measured')]
    fig.legend(handles=key, loc='center left', frameon=False, fontsize=9,
               bbox_to_anchor=(0.04, (1.25 if stacked else 0.6) / height),
               ncol=1 if stacked else 2)
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_parity_plots(results: Dict[str, Any], output_dir: str | None = None,
                          fe_results: Dict[str, Any] | None = None) -> list:
    """Write the parity figures of a validation run: predicted against measured.

    One panel per property, every scored point of every dataset
    (:func:`parity_points`), coloured by void content, with the 1:1 line of
    perfect agreement and a band of :data:`PARITY_BAND_PCT` percent of the
    measured value around it. Both axes are normalized to each dataset's
    baseline. Each panel gives the MAE (over its points, and averaged by
    dataset as the report's tables do), the share of points in the band and
    the dataset that is furthest off.

    - :data:`PARITY_PNG_EMPIRICAL`: the empirical path, strength (the
      Judd-Wright law) and modulus (lamination theory with porous plies);
    - :data:`PARITY_PNG_TOUGHNESS`: the interlaminar toughness (the
      exponential law, uncalibrated placeholders), when the run has
      toughness data;
    - :data:`PARITY_PNG_FE`: the FE path, with ``fe_results``.

    Parameters
    ----------
    results:
        The result of :func:`run_all_datasets`.
    output_dir:
        Where to write (default: the current directory).
    fe_results:
        The result of :func:`run_all_datasets_fe`, optional.

    Returns
    -------
    list of str
        The paths written, in the order above; a figure without points is
        not written.
    """
    if output_dir is None:
        output_dir = os.getcwd()
    normalized = ("Both axes are normalized to the dataset's baseline; the baseline "
                  "points, 1 by construction, are left out.")
    figures = [
        (parity_points(results, toughness=False), PARITY_PNG_EMPIRICAL,
         "Empirical model against experiment: strength and stiffness",
         "Strengths by the Judd-Wright law, moduli by lamination theory with porous plies. "
         + normalized, 'Predicted'),
        (parity_points(results, toughness=True), PARITY_PNG_TOUGHNESS,
         "Empirical model against experiment: interlaminar toughness",
         "Exponential porosity law with its uncalibrated placeholder coefficients. "
         + normalized, 'Predicted'),
    ]
    if fe_results is not None:
        figures.append(
            (parity_points(fe_results, toughness=False), PARITY_PNG_FE,
             "FE model against experiment: strength and stiffness",
             "Moduli from the solve's stiffness; strengths are the "
             + (f"ultimate load by progressive failure ({_fe_criterion_name(fe_results)}; "
                f"interlaminar shear: first-ply failure) " if fe_ultimate(fe_results)
                else f"first-ply-failure load ({_fe_criterion_name(fe_results)}) ")
             + ("with each ply strength on the calibrated Judd-Wright law of its "
                "mode (strength_degradation='empirical').\n"
                if fe_strength_degradation(fe_results) == 'empirical' else
                "by the uncalibrated sqrt(stiffness retention) heuristic.\n")
             + normalized, 'FE predicted'))
    written = []
    for points, name, title, note, label in figures:
        path = _emit_parity_png(points, os.path.join(output_dir, name), title, note,
                                label)
        if path is not None:
            written.append(path)
    return written


def _parity_report_lines(written: list, fe: bool = False) -> list:
    """The parity-plot section of the detail report for the figures
    ``written`` (:func:`generate_parity_plots`); empty without any.

    ``fe=False`` is the "Parity plots" section of the empirical figures;
    ``fe=True`` the subsection that closes the "FE path" section, so the
    report without FE results stays a prefix of the report with them.
    """
    names = [os.path.basename(path) for path in written]
    names = [n for n in names if (n == PARITY_PNG_FE) == fe]
    if not names:
        return []
    captions = {
        PARITY_PNG_EMPIRICAL: 'Empirical path, strength and modulus',
        PARITY_PNG_TOUGHNESS: 'Empirical path, interlaminar toughness '
                              '(uncalibrated placeholder law)',
        PARITY_PNG_FE: 'FE path, strength and modulus',
    }
    lines = [
        '',
        '### Parity plot of the FE path' if fe else '## Parity plots',
        '',
        f'Predicted against measured, one panel per property and one point per '
        f'scored data point, coloured by void content. The line is 1:1 (perfect '
        f'agreement) and the band ±{PARITY_BAND_PCT:g} % of the measured value.',
        '',
    ]
    for name in names:
        lines.append(f'- {captions[name]}: `{name}`')
        lines.extend(['', f'![{captions[name]}]({name})', ''])
    return lines


def _range_report_lines(results: Dict[str, Any]) -> list:
    """The Markdown section that splits the MAE at the calibrated void content."""
    split = summarize_mae_by_range(results)
    if not (split['within']['n_entries'] and split['beyond']['n_entries']):
        return []

    def cell(part: Dict[str, Any]) -> str:
        return f"{part['mae']:.2f}% ({part['n_entries']})" if part['n_entries'] else '-'

    bound = f"{split['bound_pct']:g} % voids"
    lines = [
        '## Within and beyond the calibrated void content', '',
        f"- Up to {bound}: **{split['within']['property_weighted_mae']:.2f}%** "
        f"(n={split['within']['n_entries']} entries, {split['within']['n_points']} points)",
        f"- Beyond it: **{split['beyond']['property_weighted_mae']:.2f}%** "
        f"(n={split['beyond']['n_entries']} entries, {split['beyond']['n_points']} points)",
        '',
        '_The laws are calibrated up to there; the points beyond it are extrapolations. '
        'Property-weighted, number of entries in brackets; an entry with points on both '
        'sides counts in both._', '',
        f'| Property | Up to {bound} | Beyond |', '|---|---|---|']
    lines += [f"| {prop} | {cell(p['within'])} | {cell(p['beyond'])} |"
              for prop, p in sorted(split['by_property'].items())]
    return lines + ['']


def _coefficient_report_lines(results: Dict[str, Any]) -> list:
    """The Markdown section with the Judd-Wright coefficient of each study."""
    modes = study_coefficients(results)
    if not any(m['studies'] for m in modes.values()):
        return []
    lines = [
        '', '## The coefficient each study supports', '',
        f'Judd-Wright `alpha`, fitted to each dataset on its own up to {CALIBRATED_VP_PCT:g} % '
        'voids with a free void-free strength (`fit_knockdown`); the standard error is the '
        'scatter about that fit. The calibrated value is what the model uses; nothing is '
        'refitted here.', '',
        '| Mode | Calibrated | Mean of the studies | Standard deviation between them | Studies |',
        '|---|---|---|---|---|']
    for mode, m in modes.items():
        if not m['studies']:
            continue
        spread = f"{m['std']:.1f}" if np.isfinite(m['std']) else '-'
        lines.append(f"| {mode} | {m['calibrated']:g} | {m['mean']:.1f} | {spread} | "
                     + ', '.join(
                         f"{name} {s['coefficient']:.1f}"
                         + (f" ± {s['standard_error']:.1f}" if s['standard_error'] is not None
                            else ' (two points)')
                         for name, s in sorted(m['studies'].items(),
                                               key=lambda kv: kv[1]['coefficient'])) + ' |')
    groups = coefficients_by_void_origin(results)
    if groups:
        lines += [
            '', 'The same coefficients by how the voids were made, each over the calibrated one of '
            'its mode (1 follows the law, below 1 lost less):', '',
            '| Voids from | Entries | Lowest to highest | Mean | Standard deviation |',
            '|---|---|---|---|---|']
        for method, g in groups.items():
            values = list(g['studies'].values())
            spread = f"{g['std']:.2f}" if np.isfinite(g['std']) else '-'
            lines.append(f"| {method} | {len(values)} | {min(values):.2f} to {max(values):.2f} | "
                         f"{g['mean']:.2f} | {spread} |")
    return lines + ['']


def _register_report_lines(names) -> list:
    """The table of the registered datasets among ``names``, by letter; empty
    when there is none (a folder of the user's own)."""
    entries = [e for e in load_dataset_register() if e['dataset'] in names]
    if not entries:
        return []
    return ['## Datasets by letter', '',
            '| Letter | Dataset | Numbers against the paper |', '|---|---|---|',
            *(f"| {e['letter']} | {e['dataset']} | {e['source']} |" for e in entries), '']


def _toughness_report_lines(results: Dict[str, Any]) -> list:
    """The Markdown section of the interlaminar toughness entries, separate
    from the strength / modulus headline; empty without such entries."""
    rows = []
    for ds_name, ds_results in sorted(results.items()):
        if 'error' in ds_results:
            continue
        for prop in sorted(ds_results.keys()):
            if prop not in _TOUGHNESS_PROPS:
                continue
            r = ds_results[prop]
            if 'error' in r:
                rows.append(f"| {ds_name} | {prop} | - | - | - | ERROR |")
                continue
            rows.append(
                f"| {ds_name} | {prop} | {_summary_tag(r['stage'])} | "
                f"{_summary_tag(r['precrack'])} | {r['n_points']} | {r['mae']:.2f} |")
    if not rows:
        return []
    summary = summarize_toughness_mae(results)
    lines = [
        '',
        '## Interlaminar toughness (exploratory, not in the overall MAE)',
        '',
        f"Predicted by the porosity-toughness law {ToughnessKnockdown().describe()}, "
        'normalized to each dataset\'s baseline group. Its coefficients are '
        'uncalibrated two-point literature estimates taken in part from these '
        'same studies (b_I from Hakim 2017 and Olivier 2007, b_II from Agius '
        'and Fox 2015), so the MAE is a consistency check, not an independent '
        'validation. The data are few and disagree, so these entries are '
        'reported apart from the strength and modulus MAE above.',
        '',
    ]
    if summary['n_entries']:
        lines.extend([
            f"- Property-weighted: **{summary['property_weighted_mae']:.2f}%** "
            f"(n={summary['n_entries']} paper-property entries)",
            f"- Point-weighted:    **{summary['point_weighted_mae']:.2f}%** "
            f"(n={summary['n_points']} individual data points)",
            '',
        ])
    lines.extend([
        '| Dataset | Property | Stage | Starter crack | N points | MAE (%) |',
        '|---|---|---|---|---|---|',
        *rows,
    ])
    return lines


_FE_REPORT_NOTE = (
    "_One FE analysis per data point (uniform porosity, one element "
    "layer per ply), normalized at each dataset's baseline. A modulus is "
    "the FE structural stiffness. {strength} {rule} Not in the overall "
    "MAE above._"
)

#: What the strengths of a run are, for its report.
_FE_NOTE_ULTIMATE = (
    "A tensile, compressive or in-plane shear strength is the ultimate load, as in the "
    "test: a failed ply loses its stiffness and the rest carry on until the laminate "
    "collapses (progressive failure, {ultimate}, gripped edges; a research method). "
    "The interlaminar shear strength is the first-ply-failure load of the short beam "
    "({first}, interior elements)."
)
_FE_NOTE_FIRST_PLY = (
    "A strength is the FE first-ply-failure load ({first}, interior elements), which "
    "in a multidirectional laminate is below the load the test measures."
)

#: What the ply strengths of a run follow, for its report.
_FE_NOTE_RULES = {
    'empirical': (
        "The ply strengths take the solver's default strength "
        "rule, `strength_degradation='empirical'`: each follows the "
        "calibrated Judd-Wright law of its mode at the element's void content. "
        "These are the laws of the empirical predictions above, with the same "
        "coefficients, so the strength rows show how well the FE path reproduces "
        "them and are not an independent check."),
    'stiffness': (
        "With `strength_degradation='stiffness'` the ply strengths scale with the "
        "heuristic sqrt(stiffness retention), which is not fitted to coupon "
        "data, so the strength rows test that heuristic."),
}


#: Failure criteria by the name the reports print.
FE_CRITERION_NAMES = {'tsai_wu': 'Tsai-Wu', 'hashin': 'Hashin',
                      'max_stress': 'maximum stress', 'larc04': 'LaRC04'}

_FE_REPORT_NOTE_LARC04 = (
    "_LaRC04 takes fibre compression as kinking: the compressive strength "
    "of the porous ply follows from its shear strength and shear modulus, "
    "and no coefficient fitted to compression data enters it. The "
    "compression rows are then a prediction from the shear law._"
)


def _recorded_option(fe_results: Dict[str, Any], name: str, default: str) -> str:
    """The solver option ``name`` the entries of an FE validation run record."""
    for ds_results in fe_results.values():
        if 'error' in ds_results:
            continue
        for entry in ds_results.values():
            if name in entry:
                return str(entry[name])
    return default


def fe_strength_degradation(fe_results: Dict[str, Any]) -> str:
    """The rule of the FE ply strengths of an FE validation run
    (:func:`run_all_datasets_fe`): the ``strength_degradation`` its entries
    record, ``'stiffness'`` for results without it."""
    return _recorded_option(fe_results, 'strength_degradation',
                            _UNRECORDED_STRENGTH_DEGRADATION)


def _fe_criteria(fe_results: Dict[str, Any]) -> Dict[str, str]:
    """The failure criterion of each kind of strength (``quantity``) in an FE
    validation run."""
    return {entry['quantity']: entry['failure_criterion']
            for ds_results in fe_results.values() if 'error' not in ds_results
            for entry in ds_results.values() if entry.get('failure_criterion') is not None}


def fe_ultimate(fe_results: Dict[str, Any]) -> bool:
    """Whether an FE validation run has ultimate loads among its strengths."""
    return 'ultimate_load' in _fe_criteria(fe_results)


def fe_failure_criterion(fe_results: Dict[str, Any]) -> str:
    """The failure criterion of an FE validation run: that of its ultimate loads
    where it has any, else that of its first-ply failures (``'tsai_wu'``, the
    default there, for results with no strength)."""
    criteria = _fe_criteria(fe_results)
    return criteria.get('ultimate_load', criteria.get('first_ply_failure', 'tsai_wu'))


def _fe_criterion_name(fe_results: Dict[str, Any]) -> str:
    return FE_CRITERION_NAMES[fe_failure_criterion(fe_results)]


def fe_path_title(fe_results: Dict[str, Any]) -> str:
    """What an FE validation run compares, for the headings that report it."""
    return ('stiffness and ultimate load' if fe_ultimate(fe_results)
            else 'stiffness and first-ply failure')


def _fe_report_note(fe_results: Dict[str, Any]) -> str:
    """The note under the FE summary: what its strengths are."""
    criteria = _fe_criteria(fe_results)
    strength = (_FE_NOTE_ULTIMATE if fe_ultimate(fe_results) else _FE_NOTE_FIRST_PLY).format(
        ultimate=_fe_criterion_name(fe_results),
        first=FE_CRITERION_NAMES[criteria.get('first_ply_failure', 'tsai_wu')])
    note = _FE_REPORT_NOTE.format(
        strength=strength, rule=_FE_NOTE_RULES[fe_strength_degradation(fe_results)])
    if 'larc04' in criteria.values():
        note += f"\n\n{_FE_REPORT_NOTE_LARC04}"
    return note


def _fe_category_mae(fe_results: Dict[str, Any], results: Dict[str, Any],
                     modulus: bool) -> Dict[str, Any]:
    """MAE of the FE entries of one category (moduli or strengths), with the
    empirical-pipeline MAE of the same entries."""
    fe_mae, emp_mae, npts = [], [], []
    for ds_name, ds_results in fe_results.items():
        if 'error' in ds_results:
            continue
        for prop, r in ds_results.items():
            if 'mae' not in r or (prop in _MODULUS_PROPS) != modulus:
                continue
            fe_mae.append(r['mae'])
            npts.append(r['n_points'])
            other = results.get(ds_name, {}).get(prop, {})
            emp_mae.append(other.get('mae', float('nan')))
    if not fe_mae:
        return {'n_entries': 0, 'n_points': 0, 'fe_mae': float('nan'),
                'reference_mae': float('nan')}
    return {'n_entries': len(fe_mae), 'n_points': int(sum(npts)),
            'fe_mae': float(np.mean(fe_mae)),
            'reference_mae': float(np.mean(emp_mae))}


def summarize_fe_mae(fe_results: Dict[str, Any],
                     results: Dict[str, Any]) -> Dict[str, Any]:
    """FE-path MAE summary, beside the empirical pipeline's on the same entries.

    Parameters
    ----------
    fe_results:
        The result of :func:`run_all_datasets_fe`.
    results:
        The result of :func:`run_all_datasets` on the same datasets.

    Returns
    -------
    dict
        ``overall`` (:func:`summarize_mae` of ``fe_results``) and, for
        ``modulus`` and ``strength``, ``n_entries``, ``n_points``,
        ``fe_mae`` and ``reference_mae``: the property-weighted MAE of the
        FE path and of the empirical pipeline (the CLT moduli, the
        Judd-Wright strengths) over the entries of that category.
    """
    return {
        'overall': summarize_mae(fe_results),
        'modulus': _fe_category_mae(fe_results, results, modulus=True),
        'strength': _fe_category_mae(fe_results, results, modulus=False),
    }


def _fe_report_lines(fe_results: Dict[str, Any], results: Dict[str, Any]) -> list:
    """Markdown lines of the FE section of the report (after the toughness one)."""
    summary = summarize_fe_mae(fe_results, results)
    overall = summary['overall']
    if not overall['n_entries']:
        return []
    lines = [
        '',
        f'## FE path ({fe_path_title(fe_results)})',
        '',
        f"- Property-weighted: **{overall['property_weighted_mae']:.2f}%** "
        f"(n={overall['n_entries']} paper-property entries)",
        f"- Point-weighted:    **{overall['point_weighted_mae']:.2f}%** "
        f"(n={overall['n_points']} individual data points)",
    ]
    for key, label, reference in (
            ('modulus', 'Moduli', 'CLT'),
            ('strength', 'Strengths', 'empirical Judd-Wright')):
        cat = summary[key]
        if cat['n_entries']:
            lines.append(
                f"- {label}: **{cat['fe_mae']:.2f}%** property-weighted over "
                f"{cat['n_entries']} entries ({reference}: "
                f"{cat['reference_mae']:.2f}%)")
    lines.extend([
        '',
        _fe_report_note(fe_results),
        '',
        '| Dataset | Property | FE loading | N points | FE MAE (%) | Empirical MAE (%) |',
        '|---|---|---|---|---|---|',
    ])
    for ds_name, ds_results in sorted(fe_results.items()):
        if 'error' in ds_results:
            lines.append(f"| {ds_name} | LOAD ERROR | - | - | - | - |")
            continue
        for prop in sorted(ds_results):
            r = ds_results[prop]
            if 'error' in r:
                lines.append(f"| {ds_name} | {prop} | - | - | ERROR | - |")
                continue
            other = results.get(ds_name, {}).get(prop, {})
            emp = f"{other['mae']:.2f}" if 'mae' in other else '-'
            lines.append(f"| {ds_name} | {prop} | {r['loading']} | "
                         f"{r['n_points']} | {r['mae']:.2f} | {emp} |")
    return lines


def generate_master_report(results: Dict[str, Any], output_dir: str = None,
                           emit_band_pngs: bool = False,
                           fe_results: Dict[str, Any] | None = None,
                           emit_parity_pngs: bool = True):
    """Generate master validation report (PNG plot + Markdown table).

    Parameters
    ----------
    results:
        Nested results dict from :func:`run_all_datasets`.
    output_dir:
        Directory to write artifacts into (defaults to ``os.getcwd()``).
    emit_band_pngs:
        Issue #65 — when True, also emit one
        ``validation_<dataset>_<prop>_band.png`` per dataset/property
        showing the +/-1-sigma Vp confidence band around the predicted
        curve.  Defaults to False for back-compat with existing call
        sites and CI artefact lists.
    fe_results:
        The result of :func:`run_all_datasets_fe`, optional. When given,
        the Markdown report gains a section "FE path" after the toughness
        one: the FE MAE, overall and by category, and a row per entry
        beside the empirical MAE. The plot and the overall MAE do not
        change.
    emit_parity_pngs:
        When True (default), also write the parity figures of
        :func:`generate_parity_plots` (predicted against measured, a panel
        per property; the FE one with ``fe_results``) and list them in the
        Markdown report: a "Parity plots" section, and the FE figure at the
        end of the "FE path" section.
    """
    if output_dir is None:
        # Default to cwd, not the package directory: when running inside a
        # PyInstaller-frozen bundle (macOS .app / Windows .exe) the package
        # path is read-only and writing the PNG/MD there crashes.
        output_dir = os.getcwd()

    by_property = {}
    for ds_name, ds_results in results.items():
        if 'error' in ds_results:
            continue
        for prop, prop_result in ds_results.items():
            if 'error' in prop_result or 'skipped' in prop_result:
                continue
            if prop in _TOUGHNESS_PROPS:
                continue        # reported in its own section, not in the plot
            by_property.setdefault(prop, []).append({
                'dataset': ds_name,
                'mae': prop_result['mae'],
                'n': prop_result['n_points'],
            })

    fig, ax = plt.subplots(figsize=(14, 8))
    labels = []
    values = []
    colors = []
    for prop, entries in sorted(by_property.items()):
        for e in entries:
            labels.append(f"{e['dataset']}\n{prop}")
            values.append(e['mae'])
            if e['mae'] < 5:
                colors.append('#5cb85c')
            elif e['mae'] < 10:
                colors.append('#f0ad4e')
            else:
                colors.append('#d9534f')

    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    # Tick labels intentionally smaller than rcParams.xtick.labelsize: this
    # axis has 30+ rotated "dataset\nproperty" labels and needs the room.
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel(LABEL_MAE_PCT)
    ax.set_title('Master Validation Report: MAE across all papers/properties')
    ax.grid(True, axis='y')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'validation_master_report.png')
    # DPI and bbox come from ``_configure_matplotlib_style`` (#53) so the
    # validation PNG matches the rest of the project's static PNGs.
    plt.savefig(plot_path)
    plt.close(fig)

    md_lines = ['# Master Validation Report', '']

    # Overall MAE summary — report both aggregation forms (#36).
    summary = summarize_mae(results)
    if summary['n_entries']:
        md_lines.extend([
            '## Overall MAE',
            '',
            f"- Property-weighted: **{summary['property_weighted_mae']:.2f}%** "
            f"(n={summary['n_entries']} paper-property entries)",
            f"- Point-weighted:    **{summary['point_weighted_mae']:.2f}%** "
            f"(n={summary['n_points']} individual data points)",
            '',
            '_The two aggregations weight datasets differently (entries vs. data points); '
            'point-weighted is the standard convention in regression-error reporting. '
            'Each dataset\'s baseline point (normalized to 1, so predicted exactly) is '
            'left out of the MAE and the point count._',
            '',
        ])
        md_lines.extend(_range_report_lines(results))
    md_lines.extend(_register_report_lines(results))

    md_lines.extend([
        '## Per-(dataset, property) breakdown',
        '',
        '| Dataset | Property | N points | MAE (%) |',
        '|---|---|---|---|',
    ])
    for ds_name, ds_results in sorted(results.items()):
        if 'error' in ds_results:
            md_lines.append(f"| {ds_name} | LOAD ERROR | - | - |")
            continue
        for prop in sorted(ds_results.keys()):
            if prop in _TOUGHNESS_PROPS:
                continue
            r = ds_results[prop]
            if 'skipped' in r:
                md_lines.append(f"| {ds_name} | {prop} | - | SKIPPED (no model) |")
            elif 'error' in r:
                md_lines.append(f"| {ds_name} | {prop} | - | ERROR |")
            else:
                md_lines.append(f"| {ds_name} | {prop} | {r['n_points']} | {r['mae']:.2f} |")

    md_lines.extend(_coefficient_report_lines(results))
    md_lines.extend(_toughness_report_lines(results))
    parity = (generate_parity_plots(results, output_dir, fe_results=fe_results)
              if emit_parity_pngs else [])
    md_lines.extend(_parity_report_lines(parity))
    if fe_results is not None:
        md_lines.extend(_fe_report_lines(fe_results, results))
        md_lines.extend(_parity_report_lines(parity, fe=True))

    md_path = os.path.join(output_dir, 'validation_detail_report.md')
    with open(md_path, 'w', encoding='utf-8', newline='') as f:
        f.write('\n'.join(md_lines))

    if emit_band_pngs:
        _emit_per_paper_band_pngs(results, output_dir)

    return plot_path, md_path


if __name__ == "__main__":
    results = run_all_datasets()
    plot, md = generate_master_report(results)
    print(f"Plot: {plot}")
    print(f"Markdown: {md}")
    summary = summarize_mae(results)
    if summary['n_entries']:
        print(
            f"\nOverall MAE (property-weighted): {summary['property_weighted_mae']:.2f}%  "
            f"(n={summary['n_entries']} entries)"
        )
        print(
            f"Overall MAE (point-weighted):    {summary['point_weighted_mae']:.2f}%  "
            f"(n={summary['n_points']} points)"
        )
    tough = summarize_toughness_mae(results)
    if tough['n_entries']:
        print(
            f"Toughness MAE (exploratory, uncalibrated law; not in the overall MAE): "
            f"{tough['property_weighted_mae']:.2f}% property-weighted "
            f"(n={tough['n_entries']} entries), "
            f"{tough['point_weighted_mae']:.2f}% point-weighted (n={tough['n_points']} points)"
        )
