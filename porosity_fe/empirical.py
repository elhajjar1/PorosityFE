"""Empirical (analytical) porosity knockdown solver: strength, and the
interlaminar toughness modes of delamination plan item 4.3."""

from __future__ import annotations

import functools
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import numpy as np

from ._layup import _membrane_energy_partition
from ._ply_angles import _PLY_ANGLES_QI, _PLY_ANGLES_UD, _resolve_ply_angles
from ._types import KnockdownModel, LoadingMode
from ._vp import check_fraction
from .fatigue import FatigueModel
from .materials import MaterialProperties
from .mesh import CompositeMesh
from .ply_stack import PlyStack, as_material, stack_angles
from .results import FailureResult, PorosityAllowable
from .toughness import (
    _TOUGHNESS_B_PLACEHOLDER,
    _TOUGHNESS_LAWS,
    ToughnessKnockdown,
    ToughnessKnockdownSpec,
    ToughnessMode,
    _log_uncalibrated_once,
    _placeholder_applied,
    _resolve_toughness_knockdown,
)

#: The stress ratio of a fatigue request: one ``R`` for every mode, a
#: mapping of mode to ``R`` (a mode left out takes the calibration ratio),
#: or ``None`` for the calibration ratio.
StressRatio = float | Mapping[str, float] | None

logger = logging.getLogger("porosity_fe_analysis")

#: Empirical toughness modes (delamination plan 4.3) and the fracture mode
#: of the porosity-toughness law (:class:`~porosity_fe.ToughnessKnockdown`)
#: each one evaluates. They return ``G_c(Vp) / G_c0`` at the
#: specimen-average ``Vp``; :attr:`EmpiricalSolver.PRISTINE_TOUGHNESS_KEY`
#: names the pristine value. Like ``'transverse_tension'`` they are
#: empirical only (not :data:`~porosity_fe.FELoadingMode`), and they are in
#: no default sweep (:meth:`EmpiricalSolver.get_all_failure_loads`).
_TOUGHNESS_FRACTURE_MODE: dict[str, ToughnessMode] = {
    'mode_I_toughness': 'I',
    'mode_II_toughness': 'II',
}

#: Upper porosity bound (as a fraction) over which the empirical knockdown
#: coefficients are meant to hold (``Vp ≲ 0.05``). Evaluating a
#: built-in knockdown model at a larger specimen-average ``Vp``, or at a larger
#: local ``Vp`` in the per-node field, extrapolates beyond the validated range,
#: so :meth:`EmpiricalSolver.apply_loading` (local peak) and
#: :meth:`EmpiricalSolver.get_failure_load` (specimen average) each emit a
#: single :class:`UserWarning` flagging the extrapolation (CLAUDE.md: "flag
#: extrapolations explicitly"). User-supplied callables own their own
#: calibration contract and are exempt from the warning.
_VP_CALIBRATION_MAX = 0.05

#: Substring that identifies the layup-amplification ``UserWarning`` (see
#: :meth:`EmpiricalSolver.get_failure_load`), so batch callers can collapse it.
_LAYUP_WARNING_MARKER = "unvalidated layup amplification"

#: Layup scales within this tolerance of 1 are snapped to exactly 1.0, so
#: every quasi-isotropic permutation and in-plane-isotropic layup (whose
#: energy blend equals the QI value to round-off) is bit-identical to QI.
_LAYUP_SCALE_TOL = 1e-9

_F_MD_RETIRED = (
    "The f_md / 0.5 layup scaling and its floors were replaced by the CLT "
    "energy-blend scaling (IMPROVEMENT_PLAN 2.7), so this constant no longer "
    "has any effect; see EmpiricalSolver.layup_scale. It will be removed in "
    "2.0."
)


class _DeprecatedConstant:
    """Read-only class constant that warns on every access.

    Works for class and instance access (``Calibration.F_MD_REF``,
    ``solver._F_MD_REF``) and keeps the value readable during the
    deprecation window.
    """

    def __init__(self, value: float, note: str) -> None:
        self._value = value
        self._note = note
        self._name = "constant"

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = f"{owner.__name__}.{name}"

    def __get__(self, obj: object | None, objtype: type | None = None) -> float:
        warnings.warn(f"{self._name} is deprecated. {self._note}",
                      DeprecationWarning, stacklevel=2)
        return self._value


class Calibration:
    """All empirical knockdown & fatigue calibration constants in one place.

    Single source of truth for tuning surfaces. See issue #121.
    Override per material by passing kwargs to :class:`EmpiricalSolver`
    (``judd_wright_alpha``, ``power_law_n``, ``linear_beta``) or to the
    relevant solver entry points.

    The previously scattered module-level / class-level names
    (``_JUDD_WRIGHT_ALPHA_QI``, ``_FATIGUE_B_QI``, ``_PLY_ANGLES_QI``,
    ``_UQ_DEFAULT_PERCENTILES``, etc.) remain available as deprecated
    aliases pointing back at the attributes defined here.

    ``F_MD_REF``, ``F_MD_FLOOR`` and ``F_MD_FLOOR_ILSS`` belong to the
    retired ``f_md / 0.5`` layup rule (IMPROVEMENT_PLAN 2.7). They keep
    their values but have no effect; reading one emits a
    :class:`DeprecationWarning`, and they will be removed in 2.0.
    """

    # ------------------------------------------------------------------
    # Empirical Vp -> strength knockdown coefficients
    # ------------------------------------------------------------------
    # They hold unscaled for a quasi-isotropic laminate, hence the name of the
    # tables; not every one was fitted to such coupons. Compression and tension
    # were fitted to an
    # early data file for the ``[0/45/90/-45/0]_s`` coupons of Elhajjar 2025
    # (Sci. Rep. 15:25977) whose points are not in the paper. The coupons
    # themselves, digitized from its Fig. 5a, support alpha = 2.6 +- 0.4
    # (compression) and 1.1 +- 0.4 (tension): the shipped 6.9 / 3.9 take too
    # much off, which is the safe side, and changing them is the owner's
    # decision (#221). Shear and transverse tension are the highest value a
    # study read from its paper supports up to 5 % voids (Stamopoulos 2016 for
    # both), by the owner's decision of 2026-12-30; before it they were 8.0
    # and 10.0, above every study. What ILSS was fitted to is not on record.
    # The layup scaling below leaves every quasi-isotropic and
    # in-plane-isotropic layup at scale 1, so the tables are used unscaled
    # there.
    # See README "Empirical Strength Knockdown" for definitions, units (alpha, n
    # are dimensionless when Vp is a fraction in [0, 1]), validity bounds, and
    # the calibration recipe for custom materials.
    # Modes: 'compression' (sigma_1c, fiber+matrix), 'tension' (sigma_1t,
    # fiber-dominated), 'shear' (tau_12, in-plane, matrix-dominated),
    # 'ilss' (tau_ilss, short-beam, matrix/interface-dominated),
    # 'transverse_tension' (sigma_2t, in-plane transverse, matrix-dominated).
    # The linear betas of the last and of shear were lowered with their alphas,
    # to the same study's value; the power-law exponents were already below it.
    JUDD_WRIGHT_ALPHA_QI: dict[str, float] = {
        'compression': 6.9, 'tension': 3.9, 'shear': 6.0, 'ilss': 10.0,
        'transverse_tension': 6.6,
    }
    #: Judd-Wright coefficient of the through-thickness (interlaminar) tensile
    #: strength ``Z_t`` (:attr:`~porosity_fe.MaterialProperties.sigma_3t`), which
    #: only the FE path reads. No dataset has it: two series of curved-beam tests
    #: support 11.6 and 12 to 14 (theory page on micromechanics), more than
    #: transverse tension in the plane, whose value it had until 2026-12-30.
    JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION: float = 10.0
    POWER_LAW_N_QI: dict[str, float] = {
        'compression': 2.8, 'tension': 1.8, 'shear': 3.5, 'ilss': 4.5,
        'transverse_tension': 4.5,
    }
    LINEAR_BETA_QI: dict[str, float] = {
        'compression': 5.5, 'tension': 3.5, 'shear': 5.3, 'ilss': 9.0,
        'transverse_tension': 5.7,
    }
    #: How far the Judd-Wright coefficient of one published study is from the
    #: calibrated ``JUDD_WRIGHT_ALPHA_QI``, by mode: the root mean square of the
    #: relative difference over the datasets of the validation database, each
    #: fitted on its own up to 5 % voids (4 to 17 datasets per mode, some of them
    #: from one publication;
    #: ``validation.validate_all.study_coefficients``, which a test compares with
    #: this table). It is the ``coef_cov='studies'`` of
    #: :func:`~porosity_fe.propagate_uncertainty` and changes no knockdown.
    JUDD_WRIGHT_ALPHA_STUDY_COV: dict[str, float] = {
        'compression': 0.47, 'tension': 0.68, 'shear': 0.67, 'ilss': 0.45,
        'transverse_tension': 0.45,
    }

    # ------------------------------------------------------------------
    # Fatigue S-N surface (issue #104 / #59) — mirrored from
    # :mod:`porosity_fe.fatigue` to keep ``Calibration`` a single
    # discovery point. The fatigue module remains the implementation
    # site (FatigueModel uses these); the values here are the same
    # objects (assigned at the bottom of this module to break the
    # ``fatigue -> empirical`` import cycle).
    # ------------------------------------------------------------------
    FATIGUE_B_QI: dict[str, float]
    FATIGUE_KD_FLOOR: float

    # ------------------------------------------------------------------
    # Porosity -> interlaminar toughness (delamination plan, phase 4) —
    # mirrored from :mod:`porosity_fe.toughness`, the implementation site
    # (``_TOUGHNESS_LAWS``, :class:`~porosity_fe.ToughnessKnockdown`).
    # ------------------------------------------------------------------
    #: Uncalibrated placeholder exponents ``b`` (per unit ``Vp``) of the
    #: default toughness law ``G_c = G_c0 exp(-b Vp)``, by fracture mode
    #: (``'I'``, ``'II'``; mode III follows mode II). Two-point literature
    #: estimates; the same object as the toughness module's table. The
    #: empirical toughness modes (``'mode_I_toughness'``,
    #: ``'mode_II_toughness'``) use it through the default law of
    #: :class:`EmpiricalSolver` (``toughness_knockdown='exponential'``); no
    #: strength mode uses it.
    TOUGHNESS_B_PLACEHOLDER: dict[str, float] = _TOUGHNESS_B_PLACEHOLDER

    # ------------------------------------------------------------------
    # Layup scaling (IMPROVEMENT_PLAN 2.7; replaces the f_md / 0.5 rule)
    # ------------------------------------------------------------------
    #: Laminate modes loaded along the laminate ``x`` (fiber) direction.
    #: Only these are layup-scaled: their coefficient is multiplied by
    #: ``scale = max(1, alpha_blend(layup) / alpha_QI[mode])``, where
    #: ``alpha_blend = e1*a_fib + e2*a_2 + e6*a_6`` weights per-mode alphas
    #: by the fiber / transverse / shear split ``(e1, e2, e6)`` of the
    #: pristine CLT membrane strain energy under a unit ``N_x`` load, and
    #: ``a_fib`` is solved so that ``alpha_blend(QI) == alpha_QI[mode]``
    #: (no fitted constant). The other modes (``shear``, ``ilss``,
    #: ``transverse_tension``) are ply / interlaminar matrix properties and
    #: are layup-independent (scale 1).
    FIBER_DIRECTION_MODES = frozenset({'tension', 'compression'})
    #: Matrix anchors ``(a_2 mode, a_6 mode)`` of the energy blend, looked up
    #: in :attr:`JUDD_WRIGHT_ALPHA_QI`. Compression uses the shear alpha for
    #: the transverse energy because no transverse-compression mode is
    #: calibrated (IMPROVEMENT_PLAN 3.1).
    LAYUP_MATRIX_ANCHORS: dict[str, tuple[str, str]] = {
        'tension': ('transverse_tension', 'shear'),
        'compression': ('shear', 'shear'),
    }
    #: Modes that used the elevated ``F_MD_FLOOR_ILSS`` floor under the
    #: retired f_md rule. Retained for back-compat; no longer used.
    MATRIX_DOMINATED_MODES = frozenset({'ilss', 'transverse_tension'})
    # The f_md rule's reference fraction and its two floors (0.15 / 0.80,
    # untraced; issue #139) no longer have any effect. Reading them emits a
    # DeprecationWarning; they will be removed in 2.0.
    #: Deprecated and without effect (removal in 2.0). Reference ``f_md`` of the
    #: retired ``f_md / 0.5`` layup rule.
    F_MD_REF = _DeprecatedConstant(0.5, _F_MD_RETIRED)
    #: Deprecated and without effect (removal in 2.0). Fiber-mode floor (0.15) of
    #: the retired rule.
    F_MD_FLOOR = _DeprecatedConstant(0.15, _F_MD_RETIRED)
    #: Deprecated and without effect (removal in 2.0). ILSS / transverse-tension
    #: floor (0.80) of the retired rule.
    F_MD_FLOOR_ILSS = _DeprecatedConstant(0.80, _F_MD_RETIRED)

    # ------------------------------------------------------------------
    # Canonical ply-angle baselines (sentinel expansion for 'QI' / 'UD')
    # ------------------------------------------------------------------
    #: Canonical QI baseline layup (8-ply symmetric ``[0/90/45/-45]_s``).
    PLY_ANGLES_QI: tuple[float, ...] = _PLY_ANGLES_QI
    #: Canonical UD baseline (4 plies, all 0 deg).
    PLY_ANGLES_UD: tuple[float, ...] = _PLY_ANGLES_UD

    # ------------------------------------------------------------------
    # Numerical floors / reporting defaults
    # ------------------------------------------------------------------
    #: Lower clamp on per-element strengths (MPa) inside the FE failure
    #: index loop. Prevents the 1/X reciprocals in Tsai-Wu / Hashin from
    #: overflowing to ``inf`` for heavily degraded elements.
    STRENGTH_FLOOR_MPA: float = 1e-3
    #: Default percentiles reported by the UQ helpers (5/50/95 band, the
    #: spread an A-/B-basis workflow typically wants to see first).
    UQ_DEFAULT_PERCENTILES: tuple[float, ...] = (5.0, 50.0, 95.0)


# ----------------------------------------------------------------------
# Knockdown laws: the one implementation of each empirical form. ``Vp`` is a
# fraction in [0, 1] (scalar or ndarray) and the coefficient is the
# layup-scaled per-mode value; the result has the shape of ``Vp``.
# ----------------------------------------------------------------------

def _kd_judd_wright(Vp, alpha):
    """Judd-Wright: ``KD = exp(-alpha * Vp)``."""
    return np.exp(-alpha * Vp)


def _kd_power_law(Vp, n):
    """Power law: ``KD = (1 - Vp)**n``."""
    return (1.0 - Vp) ** n


def _kd_linear(Vp, beta):
    """Linear, clipped at zero: ``KD = max(1 - beta * Vp, 0)``."""
    return np.maximum(1.0 - beta * Vp, 0.0)


#: Built-in model name -> (law, name of the per-mode coefficient dict that
#: :class:`EmpiricalSolver` populates with layup-scaled values).
_KNOCKDOWN_LAWS: dict[str, tuple[Callable[[Any, float], Any], str]] = {
    'judd_wright': (_kd_judd_wright, 'JUDD_WRIGHT_ALPHA'),
    'power_law': (_kd_power_law, 'POWER_LAW_N'),
    'linear': (_kd_linear, 'LINEAR_BETA'),
}


#: Void contents at which a user callable is sampled to bracket its first
#: crossing with a requirement (:func:`_largest_vp_meeting`).
_ALLOWABLE_GRID = 201


def _largest_vp_meeting(kd: Callable[[float], float], required: float, *,
                        monotone: bool) -> float:
    """Largest ``Vp`` in ``[0, 1]`` with ``kd >= required`` from 0 up to it.

    ``nan`` when ``kd(0) < required`` (nothing meets the requirement) and
    ``1.0`` when it holds everywhere. ``monotone`` says ``kd`` does not
    increase with ``Vp``, so ``[0, 1]`` brackets the one crossing; otherwise
    ``kd`` is sampled on :data:`_ALLOWABLE_GRID` points and the first
    interval where it falls below is bisected. The bisection keeps
    ``kd(lo) >= required > kd(hi)`` and ends when no float lies between
    them, returning ``lo``: the result meets the requirement.
    """
    if kd(0.0) < required:
        return math.nan
    lo, hi = 0.0, 1.0
    if monotone:
        if kd(1.0) >= required:
            return 1.0
    else:
        for Vp in np.linspace(0.0, 1.0, _ALLOWABLE_GRID)[1:]:
            if kd(float(Vp)) < required:
                hi = float(Vp)
                break
            lo = float(Vp)
        else:
            return 1.0
    while True:
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            return lo
        if kd(mid) >= required:
            lo = mid
        else:
            hi = mid


def _layup_scales(material: MaterialProperties,
                  ply_angles: list[float] | tuple[float, ...], *,
                  thicknesses: Sequence[float] | None = None) -> dict[str, float]:
    """Per-mode layup multiplier for the empirical coefficients (design R1).

    ``shear``, ``ilss`` and ``transverse_tension`` get 1.0. For each mode in
    :attr:`Calibration.FIBER_DIRECTION_MODES` the pristine CLT membrane
    strain energy under a unit ``N_x`` is split into fiber / transverse /
    shear fractions ``(e1, e2, e6)`` (:func:`_membrane_energy_partition`)
    and the calibrated alphas are blended::

        alpha_blend(layup) = e1*a_fib + e2*a_2 + e6*a_6
        scale = max(1, alpha_blend(layup) / alpha_QI[mode])

    with ``(a_2, a_6)`` from :attr:`Calibration.LAYUP_MATRIX_ANCHORS` and
    ``a_fib`` solved so that ``alpha_blend(QI) == alpha_QI[mode]``. Only the
    Judd-Wright QI table enters, so the scale is the same for all three laws
    and for user overrides. It is clamped to ``max(a_2, a_6) / alpha_QI``
    (the convex-combination bound: 1.69 for tension, 1 for compression),
    continuous in ply angle, invariant to stacking order, and snapped to
    exactly 1.0 within ``_LAYUP_SCALE_TOL`` so QI permutations and
    in-plane-isotropic layups are bit-identical to QI.

    The keys are the strength modes only. The toughness modes
    (:data:`_TOUGHNESS_FRACTURE_MODE`) are layup-independent: their law
    takes no layup scale (:meth:`EmpiricalSolver._layup_scale` gives 1.0).
    ``thicknesses`` (one per angle) weight the plies of a single-material
    :class:`~porosity_fe.PlyStack` of plies of different thickness.
    """
    scales = {mode: 1.0 for mode in EmpiricalSolver.PRISTINE_STRENGTH_KEY}
    alpha = Calibration.JUDD_WRIGHT_ALPHA_QI
    e1, e2, e6 = _membrane_energy_partition(material, ply_angles, 'x',
                                            thicknesses=thicknesses)
    q1, q2, q6 = _membrane_energy_partition(
        material, Calibration.PLY_ANGLES_QI, 'x')
    if q1 <= 0.0:  # degenerate stiffness: no fiber energy to anchor on
        return scales
    for mode in sorted(Calibration.FIBER_DIRECTION_MODES):
        anchor_2, anchor_6 = Calibration.LAYUP_MATRIX_ANCHORS[mode]
        a_mode, a_2, a_6 = alpha[mode], alpha[anchor_2], alpha[anchor_6]
        a_fib = (a_mode - q2 * a_2 - q6 * a_6) / q1
        ratio = (e1 * a_fib + e2 * a_2 + e6 * a_6) / a_mode
        # Poisson coupling can leave a component of a few tenths of a
        # percent negative for a lone off-axis ply, nudging the blend just
        # past its convex bound; clamp to the bound so the matrix alphas
        # stay the ceiling.
        ratio = min(ratio, max(a_2, a_6) / a_mode)
        scales[mode] = ratio if ratio > 1.0 + _LAYUP_SCALE_TOL else 1.0
    return scales


class EmpiricalSolver:
    """Fast analytical solver using empirical porosity-strength models.

    The coefficients (:class:`Calibration`, which says what each was fitted to)
    hold unscaled for a quasi-isotropic laminate. Only the
    fiber-direction laminate modes (``tension``, ``compression``) are
    layup-scaled: layups more matrix-dominated than QI under an ``x`` load
    (``[±45]``, ``[90]``, ...) are amplified by a CLT strain-energy blend of
    the calibrated per-mode coefficients, which is never below 1 (see
    :attr:`layup_scale`). ``shear``, ``ilss`` and ``transverse_tension`` are
    ply / interlaminar matrix properties and are layup-independent.

    Knockdowns are evaluated at the specimen-average porosity (Vp_mean),
    matching how the original correlations were calibrated — not at the
    local peak Vp that clustered distributions produce.

    Two optional modes screen the interlaminar toughness instead of a
    strength (delamination plan 4.3): ``'mode_I_toughness'`` and
    ``'mode_II_toughness'`` return ``G_c(Vp) / G_c0`` from the
    porosity-toughness law ``toughness_knockdown``
    (:class:`~porosity_fe.ToughnessKnockdown`, the law the FE fracture path
    applies at each crack-front node), with no FE solve and no layup scale.
    They are in no default sweep (:meth:`get_all_failure_loads`); see
    :meth:`get_failure_load`.
    """

    # Calibration constants now live on :class:`Calibration` (#121). The
    # class-level names below are deprecated back-compat aliases (removal in
    # 2.0, docs/deprecations.md) preserved
    # so existing tests and downstream callers that read
    # ``EmpiricalSolver._JUDD_WRIGHT_ALPHA_QI`` continue to work. New code
    # should reference ``Calibration.JUDD_WRIGHT_ALPHA_QI`` etc. directly.
    # See the ``Calibration`` docstring for the full list and the inline
    # commentary on each constant.
    _JUDD_WRIGHT_ALPHA_QI = Calibration.JUDD_WRIGHT_ALPHA_QI
    _POWER_LAW_N_QI = Calibration.POWER_LAW_N_QI
    _LINEAR_BETA_QI = Calibration.LINEAR_BETA_QI
    # No 'transverse_compression' mode: sigma_2c has no porosity dataset to
    # calibrate against (IMPROVEMENT_PLAN 3.1). The FE criteria still use it.
    PRISTINE_STRENGTH_KEY = {
        'compression': 'sigma_1c', 'tension': 'sigma_1t',
        'shear': 'tau_12', 'ilss': 'tau_ilss',
        'transverse_tension': 'sigma_2t',
    }
    # The toughness modes (delamination plan 4.3) and the optional material
    # field (N/mm, default None) that holds each pristine toughness. Kept
    # apart from PRISTINE_STRENGTH_KEY, which the CLI's --uq and the app's
    # uncertainty panel iterate as "every strength mode".
    PRISTINE_TOUGHNESS_KEY = {
        'mode_I_toughness': 'G_Ic', 'mode_II_toughness': 'G_IIc',
    }
    _MATRIX_DOMINATED_MODES = Calibration.MATRIX_DOMINATED_MODES
    # Deprecated, no effect (removal in 2.0); see Calibration.F_MD_REF.
    _F_MD_REF = _DeprecatedConstant(0.5, _F_MD_RETIRED)
    _F_MD_FLOOR = _DeprecatedConstant(0.15, _F_MD_RETIRED)
    _F_MD_FLOOR_ILSS = _DeprecatedConstant(0.80, _F_MD_RETIRED)

    def __init__(self, mesh: CompositeMesh, material: MaterialProperties | PlyStack,
                 ply_angles: list[float] | str | None = 'QI',
                 *,
                 judd_wright_alpha: dict[str, float] | None = None,
                 power_law_n: dict[str, float] | None = None,
                 linear_beta: dict[str, float] | None = None,
                 toughness_knockdown: ToughnessKnockdownSpec = 'exponential',
                 fatigue_model: FatigueModel | None = None):
        """Empirical knockdown solver.

        Parameters
        ----------
        mesh : CompositeMesh
            Mesh whose nodal porosity drives the knockdown.
        material : MaterialProperties or PlyStack
            Composite material; supplies pristine strengths. A
            :class:`~porosity_fe.PlyStack` of one material (a mesh built
            from one) is taken with its plies weighted by thickness in the
            layup scaling, ``ply_angles`` tiled to its plies; a stack of
            several materials is refused: the knockdown laws act on one
            material's strength, and a hybrid laminate has none (use
            :class:`FESolver`).
        ply_angles : list of float or {'QI', 'UD'}, optional
            Per-ply orientation in degrees, OR a string sentinel:

            - ``'QI'`` (default) -> ``[0, 90, 45, -45]_s`` quasi-isotropic
              baseline (layup scale 1 for every mode: the calibration
              basis).
            - ``'UD'`` -> ``[0, 0, 0, 0]`` unidirectional baseline.
            - explicit list of floats -> used verbatim.

            Passing ``None`` is deprecated and currently resolved to
            ``'QI'`` with a :class:`DeprecationWarning` (#44 item 2);
            this back-compat path will be removed in 2.0.
            ``judd_wright_alpha`` / ``power_law_n`` /
            ``linear_beta`` are optional partial overrides for the
            QI-calibrated coefficients (see README "Empirical Strength
            Knockdown"). Each accepts a dict keyed by mode
            (``'compression'`` / ``'tension'`` / ``'shear'`` / ``'ilss'`` /
            ``'transverse_tension'``);
            modes that are absent fall back to the QI defaults. Override
            values are layup-scaled exactly like the defaults (the scale
            itself is computed from the QI tables, never from the
            overrides): for a QI or in-plane-isotropic layup, and for every
            ``shear`` / ``ilss`` / ``transverse_tension`` override, the
            scale is 1.0 and a passed-in ``alpha`` is the value used
            directly.
        toughness_knockdown : ToughnessKnockdown, str, callable or None, optional
            Keyword-only. The porosity-toughness law of the toughness modes
            ``'mode_I_toughness'`` and ``'mode_II_toughness'``, as
            ``FESolver.solve(toughness_knockdown=...)`` takes it: a
            :class:`~porosity_fe.ToughnessKnockdown`, a law name, a callable
            ``f(Vp, mode)`` with ``mode`` ``'I'`` or ``'II'``, or ``None``
            for no knockdown. Default ``'exponential'``, whose placeholder
            coefficients (``b_I = 6.2``, ``b_II = 14``) are uncalibrated.
            Stored resolved as :attr:`toughness_knockdown`. The strength
            modes do not use it.
        fatigue_model : FatigueModel, optional
            Keyword-only. The S-N model of a ``cycles=`` request, for its
            opt-in mean-stress correction or porosity-dependent slope.
            ``None`` (default) is the calibrated :class:`FatigueModel`, with
            which ``R`` does not change the result. With a porosity-dependent
            slope the failure load takes it at the specimen-average ``Vp``,
            and :meth:`allowable_porosity` at each trial void content.

        Attributes
        ----------
        layup_scale : dict of str to float
            Per-mode multiplier applied to ``alpha``, ``n`` and ``beta``.
            ``1.0`` for ``shear``, ``ilss`` and ``transverse_tension``. For
            ``tension`` and ``compression`` it is
            ``max(1, alpha_blend(layup) / alpha_QI[mode])`` with the CLT
            energy blend described on :class:`Calibration`; it equals 1.0
            for UD, cross-ply, QI and every in-plane isotropic layup, and
            rises to ``alpha_QI['transverse_tension'] / alpha_QI['tension']``
            (1.69) for ``[90]_n`` in tension; in compression it is 1 on every
            layup, the shear coefficient being below the compression one.
            Values above 1 are outside the validated range: they are recorded
            in ``FailureResult.details`` and flagged with a
            :class:`UserWarning`. The toughness modes are not keys: they take
            no layup scale.
        toughness_knockdown : ToughnessKnockdown
            The law of the toughness modes, resolved from the argument.
        matrix_energy_fraction : float
            Share of the pristine CLT membrane strain energy under a unit
            ``N_x`` load stored in the ply transverse and shear components
            (``e2 + e6``, 0 for UD, 1 for ``[90]_n``). Informational.
        f_md : float
            Legacy binned matrix-dominated fraction (0 / 0.5 / 1 per ply).
            Kept for display and back-compat; it no longer drives the
            scaling.

        Notes
        -----
        ``ply_angles`` defaults — ``'QI'`` is the standardised default
        across :class:`EmpiricalSolver`, :class:`CompositeMesh`, and
        :class:`FESolver` (#44 item 2). The string sentinels expand to
        canonical baselines; explicit lists pass through unchanged.
        """
        material, stack = as_material(material)
        mesh_stack = getattr(mesh, 'ply_stack', None)
        if stack is not None or mesh_stack is not None:
            if stack is not None and mesh_stack is not None and stack != mesh_stack:
                raise ValueError(
                    "EmpiricalSolver: the PlyStack differs from the mesh's.")
            stack = stack if stack is not None else mesh_stack
            assert stack is not None
            if stack.is_hybrid:
                raise ValueError(
                    "EmpiricalSolver: the empirical knockdown laws act on one "
                    "material's pristine strength and are calibrated on "
                    f"single-material laminates; this PlyStack has "
                    f"{len(stack.materials)} materials. Use FESolver for a "
                    f"hybrid laminate.")
            material = stack.reference
        self.ply_stack = stack
        self.mesh = mesh
        self.material = material
        self.nodal_knockdown = None
        if fatigue_model is not None and not isinstance(fatigue_model, FatigueModel):
            raise TypeError(
                f"fatigue_model must be a FatigueModel or None; got "
                f"{type(fatigue_model).__name__}.")
        self.fatigue_model = fatigue_model
        # Per-void cache for the discrete-void SCF post-step (#179). Each
        # entry is a ``(influence_array, scf_dict)`` tuple keyed by the void's
        # index in ``mesh.porosity_field.discrete_voids``. Both the influence
        # field (from ``distance_field`` / ``radii``) and the SCF dict are
        # independent of loading mode and knockdown model — only the scalar
        # ``scf_dict[mode]`` differs at use time — so they are computed once
        # and reused across all ``apply_loading`` calls. The mesh, porosity
        # field, and voids are fixed for a solver instance, so lazy
        # first-use caching is safe. ``None`` => not yet populated.
        self._void_scf_cache: (
            list[tuple[np.ndarray, dict[str, float]]] | None
        ) = None
        # Peak of the distributed porosity over the mesh nodes, for the
        # extrapolation warning. Lazily cached on the same fixed-mesh
        # argument as ``_void_scf_cache``. ``None`` => not yet populated.
        self._local_vp_peak_cache: float | None = None

        # Resolve the ply_angles sentinel (#44 item 2). ``None`` is the
        # deprecated path and emits a DeprecationWarning inside
        # ``_resolve_ply_angles``.
        ply_angles_resolved = _resolve_ply_angles(
            ply_angles, none_means='QI', caller='EmpiricalSolver.ply_angles')
        # The toughness modes' law, checked here so a bad one raises before
        # any solve (delamination plan 4.3).
        self.toughness_knockdown: ToughnessKnockdown = _resolve_toughness_knockdown(
            toughness_knockdown)

        # Resolve coefficient dicts: per-mode merge of class default with override.
        alpha_qi = self._merge_coefficient_override(
            Calibration.JUDD_WRIGHT_ALPHA_QI, judd_wright_alpha, 'judd_wright_alpha')
        n_qi = self._merge_coefficient_override(
            Calibration.POWER_LAW_N_QI, power_law_n, 'power_law_n')
        beta_qi = self._merge_coefficient_override(
            Calibration.LINEAR_BETA_QI, linear_beta, 'linear_beta')

        # Legacy descriptor (no longer drives the scaling).
        self.f_md = self._matrix_dominated_fraction(ply_angles_resolved)
        # Layup scaling (IMPROVEMENT_PLAN 2.7): CLT energy blend for the
        # fiber-direction modes, 1.0 for the matrix modes.
        layup = (list(ply_angles_resolved) if ply_angles_resolved
                 else list(Calibration.PLY_ANGLES_QI))
        weights: np.ndarray | None = None
        if stack is not None and not stack.uniform_thickness:
            # Plies of different thickness: weight each by its thickness.
            layup = stack_angles(stack, layup)
            weights = stack.thicknesses
        self.layup_scale: dict[str, float] = _layup_scales(material, layup,
                                                           thicknesses=weights)
        _e1, e2, e6 = _membrane_energy_partition(material, layup, 'x',
                                                 thicknesses=weights)
        self.matrix_energy_fraction: float = min(max(e2 + e6, 0.0), 1.0)
        # Set while get_all_failure_loads() runs so it warns once, not per mode.
        self._defer_layup_warning = False

        # Build scaled coefficient dicts. Explicit annotations let static
        # checkers narrow `self.JUDD_WRIGHT_ALPHA[mode]` etc. to `float`
        # at the vectorized call sites in `apply_loading` (#114/#115).
        self.JUDD_WRIGHT_ALPHA: dict[str, float] = {}
        self.POWER_LAW_N: dict[str, float] = {}
        self.LINEAR_BETA: dict[str, float] = {}
        for mode in ['compression', 'tension', 'shear', 'ilss',
                     'transverse_tension']:
            s = self._layup_scale(mode)
            self.JUDD_WRIGHT_ALPHA[mode] = alpha_qi[mode] * s
            self.POWER_LAW_N[mode] = max(n_qi[mode] * s, 0.1)
            self.LINEAR_BETA[mode] = beta_qi[mode] * s

    @classmethod
    def _merge_coefficient_override(cls, defaults: dict[str, float],
                                    override: dict[str, float] | None,
                                    name: str) -> dict[str, float]:
        """Validate ``override`` and merge it onto ``defaults``."""
        if override is None:
            return dict(defaults)
        if not isinstance(override, dict):
            raise TypeError(
                f"{name} must be a dict mapping mode -> coefficient, "
                f"got {type(override).__name__}."
            )
        valid_modes = set(cls.PRISTINE_STRENGTH_KEY)
        unknown = set(override) - valid_modes
        if unknown:
            hint = (" The toughness modes take their coefficients from "
                    "toughness_knockdown=ToughnessKnockdown(b_I=..., b_II=...)."
                    if unknown & set(cls.PRISTINE_TOUGHNESS_KEY) else "")
            raise ValueError(
                f"{name} has unknown mode keys {sorted(unknown)}. "
                f"Use a subset of {sorted(valid_modes)}.{hint}"
            )
        for mode, value in override.items():
            if not isinstance(value, (int, float, np.floating, np.integer)):
                raise TypeError(
                    f"{name}[{mode!r}] must be a number, "
                    f"got {type(value).__name__}."
                )
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name}[{mode!r}] must be a positive finite number, got {value!r}."
                )
        return {**defaults, **override}

    @staticmethod
    def _matrix_dominated_fraction(ply_angles: list[float] | None) -> float:
        """Fraction of matrix-dominated plies in the layup (0 to 1).

        - 0-degree plies contribute 0 (fiber-dominated)
        - +/-45-degree plies contribute 0.5 (intermediate)
        - 90-degree plies contribute 1.0 (matrix-dominated)

        Returns 0.5 (QI reference) if ply_angles is None.
        """
        if ply_angles is None or len(ply_angles) == 0:
            return 0.5  # default = QI reference
        total = 0.0
        for angle in ply_angles:
            a = abs(angle) % 180
            if a <= 10:        # near 0°
                total += 0.0
            elif a >= 80:      # near 90°
                total += 1.0
            else:              # off-axis (30°, 45°, 60°, etc.)
                total += 0.5
        return total / len(ply_angles)

    def _layup_scale(self, mode: str) -> float:
        """Layup multiplier for ``mode``'s empirical coefficients.

        Thin accessor for :attr:`layup_scale`, computed once in ``__init__``
        by :func:`_layup_scales`. See the TestEmpiricalLayupScaling and
        TestLayupScaleRegressionPin classes in ``tests/test_empirical.py``.
        The toughness modes are layup-independent: 1.0.
        """
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            return 1.0
        return self.layup_scale[mode]

    def _local_vp_peak(self) -> float:
        """Peak of the distributed porosity field over the mesh nodes.

        Nodes in and next to a discrete void carry its share of the
        elements around them in ``mesh.porosity`` (up to 1); the void is
        represented by the SCF post-step rather than the empirical law, so it
        is excluded by sampling only the distributed component of the field.
        """
        if self._local_vp_peak_cache is None:
            x, y, z = self.mesh.nodes.T
            dist = self.mesh.porosity_field._distributed(x, y, z) * float(
                getattr(self.mesh, 'porosity_renormalization', 1.0))
            self._local_vp_peak_cache = float(np.max(dist))
        return self._local_vp_peak_cache

    def _warn_if_extrapolated(self, model: object, *, nodal: bool) -> None:
        """Emit a single ``UserWarning`` when ``Vp`` exceeds the calibration bound.

        The built-in empirical coefficients are calibrated to
        ``Vp ≲ _VP_CALIBRATION_MAX`` (Elhajjar 2025). Two regimes are
        flagged:

        - the specimen-average ``Vp`` exceeds the bound, so both the
          specimen-level failure load and the per-node field are
          extrapolated;
        - the average is within the bound but the local peak of a
          ``clustered`` / ``interface`` distribution is not, so the per-node
          knockdown field is extrapolated near the peak while the
          specimen-level result is not.

        ``nodal`` says whether the caller's product is the per-node field
        (:meth:`apply_loading`) or the specimen-average failure load
        (:meth:`get_failure_load`); only the former checks the local peak.
        We warn once per public call (never per node). User-supplied
        callables own their own calibration contract (#62), so a non-string
        ``model`` is exempt.
        """
        if not isinstance(model, str):
            return
        vp_mean = float(self.mesh.porosity_field.Vp)
        bound = _VP_CALIBRATION_MAX
        if vp_mean <= bound and not nodal:
            return
        vp_peak = self._local_vp_peak() if nodal else vp_mean
        if vp_mean > bound:
            peak_note = (f" (local peak Vp = {vp_peak:.4g})"
                         if vp_peak > vp_mean * (1 + 1e-9) else "")
            message = (
                f"Empirical knockdown evaluated beyond calibration bound "
                f"(Vp <= {bound}): specimen-average Vp = {vp_mean:.4g}"
                f"{peak_note}. Results are extrapolated and may be inaccurate."
            )
        elif vp_peak > bound:
            message = (
                f"Empirical knockdown evaluated beyond calibration bound "
                f"(Vp <= {bound}) in the per-node field: local peak "
                f"Vp = {vp_peak:.4g} (specimen-average Vp = {vp_mean:.4g} is "
                f"within the bound). Per-node knockdowns where Vp > {bound} "
                f"are extrapolated; get_failure_load() uses the average and "
                f"is not."
            )
        else:
            return
        warnings.warn(message, UserWarning, stacklevel=3)

    def _amplified_modes(self, model: object, modes: tuple[str, ...]
                         ) -> dict[str, float]:
        """Modes among ``modes`` whose built-in coefficient is amplified (> 1).

        User callables bypass the layup scaling, so they are never amplified.
        """
        if not isinstance(model, str):
            return {}
        return {m: self.layup_scale[m] for m in modes
                if self.layup_scale[m] > 1.0}

    def _warn_if_layup_amplified(self, model: object,
                                 modes: tuple[str, ...]) -> None:
        """Emit a single ``UserWarning`` when a layup scale above 1 is used.

        Scales above 1 (``tension`` / ``compression`` on layups more
        matrix-dominated than QI under an ``x`` load) come from the CLT
        energy blend alone; no bundled coupon dataset covers them. Mirrors
        :meth:`_warn_if_extrapolated`: once per public call, never per node,
        and user callables are exempt.
        """
        amplified = self._amplified_modes(model, modes)
        if not amplified or self._defer_layup_warning:
            return
        parts = ", ".join(f"{m} x{s:.3g}" for m, s in amplified.items())
        warnings.warn(
            f"Empirical knockdown evaluated beyond the validated layup range: "
            f"{_LAYUP_WARNING_MARKER} of the QI coefficients ({parts}). The "
            f"layup is more matrix-dominated under the fiber-direction load "
            f"than the QI calibration basis and the CLT-derived amplification "
            f"is not validated against coupon data. Results are extrapolated "
            f"and may be inaccurate.",
            UserWarning, stacklevel=3)

    @staticmethod
    def _check_internal_Vp(Vp: float) -> float:
        # Defensive: tolerate fp overshoot (~1e-15) from element-mean averaging
        # by clipping to [0, 1]; reject non-finite outright.
        #
        # Scalar fast-path (#180): the sweep calls this ~1440x on plain
        # Python / numpy scalars; routing those through math.isfinite +
        # builtin max/min avoids per-call numpy dispatch overhead. The
        # numpy fallback below preserves behavior for genuine arrays.
        # math.isfinite and max/min work on np.floating; float(...) on the
        # result yields the same bytes as the np.clip path for scalars.
        if isinstance(Vp, (int, float, np.floating)):
            if not math.isfinite(Vp):
                raise ValueError(f"Internal Vp is non-finite: {Vp!r}")
            return float(min(max(Vp, 0.0), 1.0))
        if not np.isfinite(Vp):
            raise ValueError(f"Internal Vp is non-finite: {Vp!r}")
        return float(np.clip(Vp, 0.0, 1.0))

    @staticmethod
    def _validate_user_kd_callable(model_func: Callable[[float, str], float],
                                   mode: str,
                                   max_Vp: float = 1.0,
                                   n_grid: int = 11) -> None:
        """Validate that a user-supplied knockdown callable is well-behaved.

        The callable contract is ``model(Vp: float, mode: str) -> float in
        [0, 1]``. We sample ``Vp`` on a uniform grid over ``[0, max_Vp]`` and
        check that the return is finite and in the closed unit interval.
        Reuses :meth:`_check_internal_Vp` so the same overshoot/finite policy
        applies as the built-in models.

        Raises
        ------
        TypeError
            If ``model_func`` is not callable.
        ValueError
            If the callable returns a non-finite value, or a value outside
            ``[0, 1]``, on any grid point.
        """
        if not callable(model_func):
            raise TypeError(
                f"User knockdown model must be callable; got "
                f"{type(model_func).__name__}."
            )
        grid = np.linspace(0.0, float(max_Vp), int(n_grid))
        for Vp in grid:
            Vp = EmpiricalSolver._check_internal_Vp(float(Vp))
            try:
                kd = model_func(Vp, mode)
            except Exception as exc:
                raise ValueError(
                    f"User knockdown model raised {type(exc).__name__} at "
                    f"Vp={Vp:.3f}, mode={mode!r}: {exc}"
                ) from exc
            kd_f = float(kd)
            if not np.isfinite(kd_f):
                raise ValueError(
                    f"User knockdown model returned non-finite value "
                    f"{kd_f!r} at Vp={Vp:.3f}, mode={mode!r}; "
                    f"expected a finite float in [0, 1]."
                )
            if kd_f < 0.0 or kd_f > 1.0:
                raise ValueError(
                    f"User knockdown model returned {kd_f!r} at Vp={Vp:.3f}, "
                    f"mode={mode!r}; expected a value in [0, 1]."
                )

    def _builtin_law(self, model: object, mode: str, *,
                     callable_ok: bool = True
                     ) -> tuple[Callable[[Any, float], Any], float]:
        """Return ``(law, layup-scaled coefficient)`` for a built-in model name.

        ``callable_ok`` only changes the error message: entry points that
        also accept a user callable say so.
        """
        law, coef_attr = self._knockdown_law_entry(model, callable_ok=callable_ok)
        return law, getattr(self, coef_attr)[mode]

    @staticmethod
    def _knockdown_law_entry(model: object, *, callable_ok: bool = True
                             ) -> tuple[Callable[[Any, float], Any], str]:
        """The :data:`_KNOCKDOWN_LAWS` entry of a built-in model name;
        :class:`ValueError` for any other value."""
        entry = _KNOCKDOWN_LAWS.get(model) if isinstance(model, str) else None
        if entry is None:
            alternative = " or pass a callable" if callable_ok else ""
            raise ValueError(
                f"Unknown knockdown model {model!r}. "
                f"Use one of {sorted(_KNOCKDOWN_LAWS)}{alternative}."
            )
        return entry

    def _builtin_kd(self, model: str, Vp: float, mode: str) -> float:
        """Scalar knockdown for a built-in model at a single ``Vp``."""
        Vp = self._check_internal_Vp(Vp)
        law, coef = self._builtin_law(model, mode)
        return float(law(Vp, coef))

    def _judd_wright(self, Vp: float, mode: str) -> float:
        """Judd-Wright knockdown: KD = exp(-alpha * Vp).

        Vp is a void volume fraction in [0, 1]. ``alpha`` is the
        layup-scaled, mode-specific sensitivity coefficient (see
        ``JUDD_WRIGHT_ALPHA`` and the README "Empirical Strength
        Knockdown" section for definitions and ranges).
        """
        return self._builtin_kd('judd_wright', Vp, mode)

    def _power_law(self, Vp: float, mode: str) -> float:
        """Power-law knockdown: KD = (1 - Vp)**n.

        Vp is a void volume fraction in [0, 1]. ``n`` is the
        layup-scaled, mode-specific exponent (see ``POWER_LAW_N`` and
        the README "Empirical Strength Knockdown" section for
        definitions and ranges).
        """
        return self._builtin_kd('power_law', Vp, mode)

    def _linear(self, Vp: float, mode: str) -> float:
        """Linear knockdown clipped at zero: KD = max(1 - beta * Vp, 0)."""
        return self._builtin_kd('linear', Vp, mode)

    def _check_mode(self, mode: str) -> None:
        if mode not in self.PRISTINE_STRENGTH_KEY and \
                mode not in self.PRISTINE_TOUGHNESS_KEY:
            raise ValueError(
                f"Unknown loading mode {mode!r}. Use one of "
                f"{sorted(self.PRISTINE_STRENGTH_KEY)} or the toughness modes "
                f"{sorted(self.PRISTINE_TOUGHNESS_KEY)}."
            )

    def _get_pristine_strength(self, mode: str) -> float:
        self._check_mode(mode)
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            raise ValueError(
                f"{mode!r} is a toughness mode; its pristine value is the "
                f"toughness {self.PRISTINE_TOUGHNESS_KEY[mode]} (N/mm).")
        return getattr(self.material, self.PRISTINE_STRENGTH_KEY[mode])

    def _get_pristine_toughness(self, mode: str) -> float | None:
        """Pristine toughness (N/mm) of a toughness mode; ``None`` when the
        material does not set it (``G_Ic`` / ``G_IIc`` are optional)."""
        value = getattr(self.material, self.PRISTINE_TOUGHNESS_KEY[mode])
        return None if value is None else float(value)

    # ------------------------------------------------------------------
    # Toughness modes (delamination plan 4.3)
    # ------------------------------------------------------------------

    def _check_toughness_request(self, model: object,
                                 cycles: float | None,
                                 environment: dict[str, float] | None) -> None:
        """Validate the arguments a toughness mode takes but does not use.

        The law is :attr:`toughness_knockdown`, so a strength ``model``
        name is accepted (an unknown one raises as for a strength mode) and
        does not change the result; a callable ``model`` would be a second
        way to give a toughness law and is refused. No hygrothermal or S-N
        law of the toughness is calibrated, so ``environment`` and
        ``cycles`` are refused rather than ignored.
        """
        if callable(model):
            raise ValueError(
                "A toughness mode takes its law from the solver's "
                "toughness_knockdown, not from a callable model: pass "
                "EmpiricalSolver(..., toughness_knockdown=f) with "
                "f(Vp, mode) -> float in [0, 1] and mode 'I' or 'II'.")
        self._knockdown_law_entry(model, callable_ok=False)
        if environment is not None:
            raise ValueError(
                "environment= has no effect a toughness mode could use: no "
                "hygrothermal law of the interlaminar toughness is calibrated "
                "(the environment knockdown is a strength law).")
        if cycles is not None:
            raise ValueError(
                "cycles= has no effect a toughness mode could use: the S-N "
                "knockdown is a strength law; fatigue delamination growth is "
                "not modelled.")

    def _toughness_model_label(self) -> str:
        """``FailureResult.model`` of a toughness mode: the law it used."""
        law = self.toughness_knockdown.law
        name = law if isinstance(law, str) else getattr(
            law, '__name__', 'user_callable')
        return f"toughness_{name}"

    def _toughness_warning_model(self) -> str | None:
        """What :meth:`_warn_if_extrapolated` checks for a toughness mode.

        The built-in forms (``'exponential'``, ``'linear'``) rest on data up
        to ``Vp = 0.05``, like the strength laws, so they warn beyond it; a
        callable owns its range and ``'none'`` is 1, so they are exempt.
        """
        law = self.toughness_knockdown.law
        return law if isinstance(law, str) and law in _TOUGHNESS_LAWS else None

    def _populate_toughness_knockdown(self, mode: str) -> None:
        """``nodal_knockdown`` of a toughness mode: the law at each node's
        local ``Vp``. No discrete-void stress concentration applies: it is
        a stress effect, and the toughness is not a stress."""
        Vp_arr = self.mesh.porosity
        assert Vp_arr is not None, "CompositeMesh.porosity not populated"
        # The overshoot tolerance of _check_internal_Vp, per node.
        Vp_arr = np.clip(np.asarray(Vp_arr, dtype=float), 0.0, 1.0)
        law = self.toughness_knockdown
        fracture_mode = _TOUGHNESS_FRACTURE_MODE[mode]
        self.nodal_knockdown = law.factor(Vp_arr, fracture_mode)  # type: ignore[assignment]  # lazy-init attr starts None
        if _placeholder_applied(law, Vp_arr, (fracture_mode,)):
            _log_uncalibrated_once(law)

    def _toughness_failure_result(self, mode: str) -> FailureResult:
        """The specimen-average toughness knockdown of a toughness mode."""
        law = self.toughness_knockdown
        fracture_mode = _TOUGHNESS_FRACTURE_MODE[mode]
        Vp_mean = self._check_internal_Vp(self.mesh.porosity_field.Vp)
        kd = float(law.factor(Vp_mean, fracture_mode))
        uncalibrated = _placeholder_applied(law, Vp_mean, (fracture_mode,))
        if uncalibrated:
            _log_uncalibrated_once(law)
        G_c0 = self._get_pristine_toughness(mode)
        details: dict[str, Any] = {
            'critical_location': [0.0, 0.0, 0.0],
            'mode': mode,
            'fracture_mode': fracture_mode,
            'pristine_toughness': G_c0,
            'toughness_knockdown': law.describe(),
            'toughness_uncalibrated': bool(uncalibrated),
        }
        return FailureResult(
            failure_stress=math.nan if G_c0 is None else float(G_c0 * kd),
            knockdown=kd,
            model=self._toughness_model_label(),
            details=details,
        )

    def _environment_knockdown_factor(self, mode: str,
                                      environment: dict[str, float] | None
                                      ) -> float:
        """Resolve the hygrothermal knockdown factor (issue #59).

        Returns ``1.0`` (back-compat no-op) when ``environment`` is
        ``None``. Otherwise delegates to
        :meth:`MaterialProperties.environment_knockdown`, pulling ``T``
        and ``M`` out of the dict (either key is optional — a missing
        key falls back to the material's ``T_service`` / ``M_service``).
        """
        if environment is None:
            return 1.0
        if not isinstance(environment, dict):
            raise TypeError(
                f"environment must be a dict (e.g. {{'T': 80.0, 'M': 1.2}}), "
                f"got {type(environment).__name__}."
            )
        allowed_keys = {'T', 'M'}
        unknown = set(environment) - allowed_keys
        if unknown:
            raise ValueError(
                f"environment has unknown keys {sorted(unknown)}. "
                f"Use a subset of {sorted(allowed_keys)}."
            )
        T = environment.get('T')
        M = environment.get('M')
        return float(self.material.environment_knockdown(mode, T=T, M=M))

    def _fatigue_knockdown_factor(self, mode: str,
                                  cycles: float | None,
                                  R: StressRatio,
                                  Vp: float | None = None) -> float:
        """Resolve the S-N fatigue knockdown factor (issue #59).

        Returns ``1.0`` (back-compat no-op) when ``cycles`` is ``None``.
        Otherwise evaluates :meth:`FatigueModel.knockdown_factor` at the
        requested ``cycles`` and ``R``: of a default :class:`FatigueModel`
        (``R = 0.1`` if not specified), or of :attr:`fatigue_model`, which
        takes ``R = None`` as its calibration ratio and ``Vp`` (default the
        specimen average) for a porosity-dependent slope.
        """
        if cycles is None:
            return 1.0
        if isinstance(R, Mapping):
            R = R.get(mode)
        if self.fatigue_model is None:
            R_eff = 0.1 if R is None else float(R)
            return float(FatigueModel().knockdown_factor(mode, cycles, R_eff))
        Vp_eff = float(self.mesh.porosity_field.Vp) if Vp is None else float(Vp)
        return float(self.fatigue_model.knockdown_factor(mode, cycles, R, Vp=Vp_eff))

    def _build_void_scf_cache(self) -> list[tuple[np.ndarray, dict[str, float]]]:
        """Precompute each discrete void's influence field and SCF dict (#179).

        The per-void influence array (derived from ``distance_field`` and the
        void radii) and the stress-concentration-factor dict are independent
        of the loading mode and the knockdown model — only the scalar
        ``scf_dict[mode]`` selected at use time varies. Computing them once
        and caching avoids recomputing ``distance_field`` /
        ``stress_concentration_factor`` on every ``apply_loading`` call
        (~15x per solver: once per mode x model). The values are byte-for-byte
        identical to the previous inline computation; this only removes
        redundant work.
        """
        cache: list[tuple[np.ndarray, dict[str, float]]] = []
        for void in self.mesh.porosity_field.discrete_voids:
            scf_dict = void.stress_concentration_factor(
                self.material.matrix_poisson)
            dist = void.distance_field(self.mesh.nodes[:, 0],
                                        self.mesh.nodes[:, 1],
                                        self.mesh.nodes[:, 2])
            influence = np.exp(-np.maximum(dist, 0) / max(void.radii))
            cache.append((influence, scf_dict))
        return cache

    def _apply_discrete_void_scf(self, base_knockdown: np.ndarray, mode: str) -> np.ndarray:
        if self._void_scf_cache is None:
            self._void_scf_cache = self._build_void_scf_cache()
        kd = base_knockdown.copy()
        for influence, scf_dict in self._void_scf_cache:
            scf = scf_dict.get(mode, 1.0)
            kd *= (1.0 - influence * (1.0 - 1.0 / scf))
        return kd

    def _resolve_knockdown_model(
            self, model: str | Callable[[float, str], float], mode: str
    ) -> tuple[Callable[[float, str], float], bool]:
        """Resolve ``model`` to a ``(callable, is_user_supplied)`` pair.

        Built-in string names dispatch to the corresponding ``_judd_wright``
        / ``_power_law`` / ``_linear`` bound method (and therefore go through
        the existing layup-scaled coefficient table). A user-supplied
        callable is validated on a ``Vp ∈ [0, 1]`` grid (so the contract
        ``model(Vp, mode) -> float in [0, 1]`` is enforced once at dispatch
        time, not silently propagated to downstream nodal arrays) and
        returned as-is — the caller owns the coefficients, so the layup
        scaling is bypassed (#62).
        """
        if isinstance(model, str):
            self._builtin_law(model, mode)  # raises on an unknown name
            return functools.partial(self._builtin_kd, model), False
        # User-supplied callable.
        self._validate_user_kd_callable(model, mode)
        return model, True

    def apply_loading(self, mode: LoadingMode = 'compression',
                      model: KnockdownModel | Callable[[float, str], float] = 'judd_wright',
                      *,
                      cycles: float | None = None,
                      environment: dict[str, float] | None = None,
                      R: StressRatio = None):
        """Compute per-node knockdown for a given loading mode and model.

        Populates ``self.nodal_knockdown`` (shape ``(n_nodes,)``, values in
        ``(0, 1]``) by evaluating the empirical model at each node's local
        ``Vp`` and folding in any discrete-void stress concentration factors.
        When ``environment`` and / or ``cycles`` are supplied, the hygrothermal
        and / or S-N fatigue knockdowns are composed multiplicatively into
        the per-node field (issue #59).

        Parameters
        ----------
        mode : str
            One of ``'compression'``, ``'tension'``, ``'shear'``, ``'ilss'``,
            ``'transverse_tension'``, ``'mode_I_toughness'`` or
            ``'mode_II_toughness'`` (:data:`~porosity_fe.LoadingMode`).
            Loading mode that selects the pristine strength and the
            mode-specific empirical coefficient. The two toughness modes
            evaluate :attr:`toughness_knockdown` at each node's local ``Vp``
            instead (see :meth:`get_failure_load`); no discrete-void stress
            concentration applies to them, and the first use of a
            placeholder coefficient at a non-zero ``Vp`` logs one INFO line
            per process.
        model : str or callable
            Empirical knockdown form. A string in
            ``{'judd_wright', 'power_law', 'linear'}`` dispatches to the
            built-in model with its layup-scaled coefficient. Alternatively,
            a callable matching the contract
            ``model(Vp: float, mode: str) -> float ∈ [0, 1]`` plugs in a
            user-defined knockdown law. User callables own their own
            coefficients, so the internal layup scaling is bypassed; the
            discrete-void SCF post-step still applies so caller-defined
            knockdowns and explicit voids compose the same way as the
            built-in models. A toughness mode accepts a built-in name
            without using it and refuses a callable.
        cycles : int or float, optional
            Number of load cycles ``N`` for an S-N fatigue knockdown
            (issue #59). When ``None`` (default) no fatigue effect is
            applied. When supplied, the :class:`FatigueModel` log-linear
            knockdown is composed multiplicatively. Requires ``N >= 1``.
        environment : dict, optional
            Mapping with optional keys ``'T'`` (service temperature, deg C)
            and ``'M'`` (moisture content, wt%) for the hygrothermal
            knockdown (issue #59). When ``None`` (default) no environment
            effect is applied. The hygrothermal factor comes from
            :meth:`MaterialProperties.environment_knockdown`.
        R : float or dict, optional
            Stress ratio ``sigma_min / sigma_max`` of the fatigue knockdown,
            or a mapping of mode to it. It changes the result only with a
            :attr:`fatigue_model` that has a mean-stress correction; the
            default (``None``) is the calibration ratio, ``R = 0.1``
            (tension-tension).

        Notes
        -----
        Sign convention: ``mode='compression'`` and ``mode='ilss'`` return a
        **positive magnitude** failure stress (and a knockdown in ``(0, 1]``),
        not a signed value. Tension and compression strengths are stored on
        :class:`MaterialProperties` as positive numbers (``sigma_1c``,
        ``sigma_1t``), and the downstream
        ``failure_stress_MPa = KD * sigma_0`` is reported with the same
        positive-magnitude sign. Distinguish modes by the ``mode`` field of
        the returned dict, not by the sign of the stress. This is the
        empirical-solver convention only — :class:`FieldResults` stores
        **signed** FE stresses and strains in Voigt order
        ``[11, 22, 33, 23, 13, 12]`` (engineering shear).
        """
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            self._check_toughness_request(model, cycles, environment)
            self._populate_toughness_knockdown(mode)
            self._warn_if_extrapolated(self._toughness_warning_model(), nodal=True)
            return
        _, env_kd, fat_kd = self._prepare_loading(
            mode, model, cycles, environment, R)
        self._populate_nodal_knockdown(mode, model, env_kd, fat_kd)
        # Flag extrapolation past the empirical calibration bound (#184).
        # The per-node field is this method's product, so local peaks count.
        self._warn_if_extrapolated(model, nodal=True)
        self._warn_if_layup_amplified(model, (mode,))

    def _prepare_loading(
            self, mode: str,
            model: KnockdownModel | Callable[[float, str], float],
            cycles: float | None, environment: dict[str, float] | None,
            R: StressRatio,
    ) -> tuple[Callable[[float, str], float], float, float]:
        """Validate a loading request once; return ``(model_func, env_kd, fat_kd)``.

        Shared by :meth:`apply_loading` and :meth:`get_failure_load` so a
        user callable is grid-validated, and the hygrothermal / fatigue
        factors are evaluated, exactly once per public call.
        """
        self._check_mode(mode)
        model_func, _is_user = self._resolve_knockdown_model(model, mode)
        env_kd = self._environment_knockdown_factor(mode, environment)
        fat_kd = self._fatigue_knockdown_factor(mode, cycles, R)
        return model_func, env_kd, fat_kd

    def _populate_nodal_knockdown(
            self, mode: str,
            model: KnockdownModel | Callable[[float, str], float],
            env_kd: float, fat_kd: float) -> None:
        """Evaluate ``model`` at every node's local ``Vp`` into ``nodal_knockdown``.

        ``mode`` and ``model`` must already be validated by
        :meth:`_prepare_loading`, which also supplies ``env_kd`` / ``fat_kd``.
        """
        # #115: vectorize the built-in knockdown evaluation. The scalar list
        # comprehension was ~60x slower than NumPy on the per-node Vp array
        # (4400-element typical mesh). User-supplied callables still get the
        # scalar path so the (Vp, mode) -> float contract from #62 holds.
        Vp_arr = self.mesh.porosity
        # Mesh.porosity is None before `generate_mesh()` runs; the solver
        # never gets that far without it, but narrow the type explicitly so
        # static checkers can see the vectorized branches are well-typed.
        assert Vp_arr is not None, "CompositeMesh.porosity not populated"
        if isinstance(model, str):
            law, coef = self._builtin_law(model, mode)
            kd = law(Vp_arr, coef)
        else:
            kd = np.array([model(Vp, mode) for Vp in Vp_arr])
        kd = self._apply_discrete_void_scf(kd, mode)
        if env_kd != 1.0:
            kd = kd * env_kd
        if fat_kd != 1.0:
            kd = kd * fat_kd
        self.nodal_knockdown = kd  # type: ignore[assignment]  # lazy-init attr starts None

    def get_failure_load(self, mode: LoadingMode = 'compression',
                         model: KnockdownModel | Callable[[float, str], float]
                         = 'judd_wright',
                         *,
                         cycles: float | None = None,
                         environment: dict[str, float] | None = None,
                         R: StressRatio = None) -> FailureResult:
        """Compute failure load using specimen-average porosity.

        The knockdown is evaluated at the mean Vp (matching how the original
        correlations were calibrated), not at the local peak.  Per-node
        knockdown is still populated on ``nodal_knockdown`` for
        visualization, as :meth:`apply_loading` would. The extrapolation
        warning checks only the specimen-average ``Vp`` here; call
        :meth:`apply_loading` directly to be warned about local peaks.
        Optional hygrothermal (``environment``) and S-N fatigue
        (``cycles`` / ``R``) knockdowns compose multiplicatively with the
        porosity knockdown (issue #59).

        Parameters
        ----------
        mode : str
            Loading mode; see :meth:`apply_loading`.
        model : str or callable
            Either a built-in name (``'judd_wright'``, ``'power_law'``,
            ``'linear'``) or a user-supplied callable with signature
            ``model(Vp: float, mode: str) -> float ∈ [0, 1]``. User
            callables bypass the layup-scaled coefficient table (the caller
            owns their model).
        cycles : int or float, optional
            Number of load cycles ``N`` for an S-N fatigue knockdown.
            When ``None`` (default) returns ``1.0`` for the fatigue
            factor (no fatigue effect). When supplied, the
            :class:`FatigueModel` log-linear knockdown composes
            multiplicatively with the porosity knockdown. The result
            ``details`` dict gains a ``'fatigue_knockdown'`` entry so the
            breakdown is auditable.
        environment : dict, optional
            Hygrothermal conditioning dict with optional keys ``'T'``
            (service temperature, deg C) and ``'M'`` (moisture content,
            wt%). When ``None`` (default) no hygrothermal knockdown is
            applied. Composed multiplicatively with porosity and fatigue;
            the result ``details`` dict gains an ``'environment_knockdown'``
            entry when active.
        R : float or dict, optional
            Stress ratio for the fatigue knockdown, or a mapping of mode to
            it; see :meth:`apply_loading` (default ``None`` -> the
            calibration ratio).

        Returns
        -------
        FailureResult
            Unified failure summary (#44 item 1) with ``failure_stress``,
            ``knockdown``, ``model`` attributes plus a ``details`` dict
            carrying the legacy ``'critical_location'`` extra and the new
            ``'environment_knockdown'`` / ``'fatigue_knockdown'`` entries
            (when active). When a built-in model uses a layup scale above 1
            (``tension`` / ``compression`` on a layup more matrix-dominated
            than QI, see :attr:`layup_scale`), ``details`` also carries
            ``'layup_scale'`` (the multiplier) and ``'layup_extrapolated'``
            (``True``), and a :class:`UserWarning` is emitted once per call
            (once per :meth:`get_all_failure_loads` call). Back-compat dict-style access
            (``result['failure_stress']``, ``result['critical_location']``,
            etc.) is preserved via the :class:`FailureResult`
            ``__getitem__`` shim and will be removed in 2.0 — prefer
            attribute access.

        Raises
        ------
        ValueError
            For an unknown ``mode`` or ``model``; for a toughness mode, also
            for a callable ``model``, ``environment`` or ``cycles``.

        Notes
        -----
        **Toughness modes** (delamination plan 4.3). ``'mode_I_toughness'``
        and ``'mode_II_toughness'`` screen the interlaminar toughness, with
        no FE: ``knockdown`` is ``G_c(Vp) / G_c0`` from
        :attr:`toughness_knockdown` (fracture mode ``'I'`` or ``'II'``) at
        the specimen-average ``Vp``, the value
        :func:`~porosity_fe.toughness_knockdown_factor` gives for the same
        law. The FE fracture path applies the same law at each crack-front
        node.

        - ``failure_stress`` holds the knocked-down toughness
          ``G_c0 * knockdown`` in **N/mm** (not a stress), with ``G_c0`` the
          material's ``G_Ic`` or ``G_IIc``. Those fields are optional: when
          the one needed is ``None`` the knockdown is still returned, and
          ``failure_stress`` is ``nan``.
        - ``model`` names the law used (``'toughness_exponential'``,
          ``'toughness_linear'``, ``'toughness_none'`` or
          ``'toughness_<callable name>'``). A built-in strength ``model``
          name is accepted and does not change the result; a callable is
          refused (give a toughness law as ``toughness_knockdown``).
        - ``details`` carries ``'fracture_mode'``, ``'pristine_toughness'``
          (N/mm or ``None``), ``'toughness_knockdown'`` (the law's
          :meth:`~porosity_fe.ToughnessKnockdown.describe`) and
          ``'toughness_uncalibrated'``: ``True`` when the law uses a
          placeholder coefficient for this mode and ``Vp > 0``, the rule of
          ``CrackFront.toughness_uncalibrated``. The first such use logs one
          INFO line per process.
        - The layup scale is 1, no discrete-void stress concentration
          applies, and ``environment`` / ``cycles`` raise: no hygrothermal
          or fatigue law of the toughness is calibrated. Past
          ``Vp = 0.05`` the ``'exponential'`` and ``'linear'`` laws warn as
          the strength laws do (their data span ``Vp <= 0.05``).

        Neither mode is in :meth:`get_all_failure_loads`, the sweeps, the
        app or the NCR disposition.
        """
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            self._check_toughness_request(model, cycles, environment)
            self._populate_toughness_knockdown(mode)
            self._warn_if_extrapolated(self._toughness_warning_model(), nodal=False)
            return self._toughness_failure_result(mode)
        model_func, env_kd, fat_kd = self._prepare_loading(
            mode, model, cycles, environment, R)
        self._populate_nodal_knockdown(mode, model, env_kd, fat_kd)
        # The returned failure load uses the specimen-average Vp, so only
        # the average is checked against the calibration bound here.
        self._warn_if_extrapolated(model, nodal=False)
        self._warn_if_layup_amplified(model, (mode,))
        sigma_0 = self._get_pristine_strength(mode)

        # Use specimen-average Vp for knockdown (matches calibration basis)
        Vp_mean = self.mesh.porosity_field.Vp
        porosity_kd = float(model_func(Vp_mean, mode))

        # Hygrothermal and fatigue knockdowns compose multiplicatively at
        # the same point as the porosity knockdown so the final
        # `failure_stress` carries all three effects, mirroring how the
        # layup scaling is folded into the empirical coefficients upstream.
        mean_kd = porosity_kd * env_kd * fat_kd

        # Record a JSON-friendly label even when the caller passes a
        # callable (lambdas/closures don't round-trip through json.dumps).
        model_label = model if isinstance(model, str) else getattr(
            model, '__name__', 'user_callable')

        details: dict[str, Any] = {
            'critical_location': [0.0, 0.0, 0.0],
            'mode': mode,
        }
        # Surface the per-knockdown breakdown in ``details`` so callers
        # (e.g. the #65 tornado sensitivities) can audit the composition.
        if environment is not None:
            details['environment_knockdown'] = float(env_kd)
        if cycles is not None:
            details['fatigue_knockdown'] = float(fat_kd)
            if self.fatigue_model is not None:
                details['fatigue_model'] = {**self.fatigue_model.describe(), 'R': R}
        # Record an unvalidated layup amplification (IMPROVEMENT_PLAN 2.7).
        amplified = self._amplified_modes(model, (mode,))
        if amplified:
            details['layup_scale'] = float(amplified[mode])
            details['layup_extrapolated'] = True

        return FailureResult(
            failure_stress=float(sigma_0 * mean_kd),
            knockdown=float(mean_kd),
            model=str(model_label),
            details=details,
        )

    def get_all_failure_loads(
            self,
            extra_models: dict[str, Callable[[float, str], float]] | None = None,
            *,
            cycles: float | None = None,
            environment: dict[str, float] | None = None,
            R: StressRatio = None,
    ) -> dict:
        """Compute failure loads for all modes against all built-in models.

        Parameters
        ----------
        extra_models : dict[str, callable], optional
            User-supplied knockdown callables to evaluate alongside the
            built-ins. Each entry's key is the label used in the result
            dict; its value must be a callable matching the contract
            ``model(Vp: float, mode: str) -> float ∈ [0, 1]``. The built-in
            three models are always included.
        cycles : int or float, optional
            Number of load cycles ``N`` for an S-N fatigue knockdown
            (issue #59). Threaded into every :meth:`get_failure_load` call.
            ``None`` -> no fatigue effect.
        environment : dict, optional
            Hygrothermal conditioning dict (see :meth:`apply_loading`).
            Threaded into every :meth:`get_failure_load` call. ``None`` ->
            no hygrothermal effect.
        R : float or dict, optional
            Stress ratio for the fatigue knockdown, or a mapping of mode to
            it (a single ``R`` cannot suit tension, ``0 <= R <= 1``, and
            compression, ``R >= 1``, under a mean-stress correction).
        """
        results: dict[str, dict[str, FailureResult]] = {}
        all_models: list[tuple[str, str | Callable[[float, str], float]]] = [
            ('judd_wright', 'judd_wright'),
            ('power_law', 'power_law'),
            ('linear', 'linear'),
        ]
        if extra_models:
            for label, fn in extra_models.items():
                all_models.append((str(label), fn))
        # Warn about a layup amplification once for the whole table rather
        # than once per (mode, model) pair.
        self._defer_layup_warning = True
        try:
            for mode in ['compression', 'tension', 'shear', 'ilss',
                         'transverse_tension']:
                results[mode] = {}
                for label, model in all_models:
                    results[mode][label] = self.get_failure_load(
                        mode, model,
                        cycles=cycles, environment=environment, R=R,
                    )
        finally:
            self._defer_layup_warning = False
        self._warn_if_layup_amplified(
            'judd_wright', tuple(sorted(Calibration.FIBER_DIRECTION_MODES)))
        return results

    # ------------------------------------------------------------------
    # Allowable porosity: the inverse of get_failure_load
    # ------------------------------------------------------------------

    def _required_knockdown(self, required_knockdown: float | None,
                            required_stress: float | None,
                            pristine: float | None, unit: str) -> float:
        """The requirement as a knockdown, from exactly one of its two forms.

        ``required_knockdown`` must lie in ``(0, 1]``. ``required_stress``
        (in ``unit``, like ``pristine``) may exceed the pristine value: the
        knockdown is then above 1 and no void content meets it.
        """
        if (required_knockdown is None) == (required_stress is None):
            raise ValueError(
                "Give exactly one of required_knockdown (a fraction of the "
                f"pristine value) and required_stress ({unit}).")
        name, value = (('required_knockdown', required_knockdown)
                       if required_stress is None
                       else ('required_stress', required_stress))
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) \
                or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be a finite number above 0; got {value!r}.")
        if required_stress is None:
            if value > 1.0:
                raise ValueError(
                    f"required_knockdown is the fraction of the pristine value "
                    f"to retain, in (0, 1]; got {value!r}. A percent? Pass "
                    f"{value / 100.0:g}.")
            return float(value)
        if pristine is None:
            raise ValueError(
                f"required_stress needs the pristine value ({unit}), which "
                f"this material does not set; give required_knockdown instead.")
        return float(value) / float(pristine)

    def _allowable_porosity(
            self, required_knockdown: float | None, mode: str,
            model: KnockdownModel | Callable[[float, str], float],
            required_stress: float | None, cycles: float | None,
            environment: dict[str, float] | None, R: StressRatio,
    ) -> PorosityAllowable:
        """:meth:`allowable_porosity` without its warnings."""
        details: dict[str, Any]
        fatigue_of_vp = False     # a fatigue factor that varies with Vp
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            self._check_toughness_request(model, cycles, environment)
            law = self.toughness_knockdown
            fracture_mode = _TOUGHNESS_FRACTURE_MODE[mode]
            G_c0 = self._get_pristine_toughness(mode)
            required = self._required_knockdown(
                required_knockdown, required_stress, G_c0, 'N/mm')

            def kd(Vp: float) -> float:
                return float(law.factor(Vp, fracture_mode))

            builtin = self._toughness_warning_model() is not None
            # A 'none' law is constant, a built-in form decreases with Vp.
            monotone = isinstance(law.law, str)
            label = self._toughness_model_label()
            details = {
                'pristine_toughness': G_c0,
                'required_stress': None if G_c0 is None else required * G_c0,
                'knockdown_at_zero_porosity': kd(0.0),
                'fracture_mode': fracture_mode,
                'toughness_knockdown': law.describe(),
            }
        else:
            model_func, env_kd, fat_kd = self._prepare_loading(
                mode, model, cycles, environment, R)
            sigma_0 = self._get_pristine_strength(mode)
            required = self._required_knockdown(
                required_knockdown, required_stress, sigma_0, 'MPa')

            fatigue_of_vp = (cycles is not None and self.fatigue_model is not None
                             and self.fatigue_model.porosity_slope > 0.0)

            def fatigue(Vp: float) -> float:
                if not fatigue_of_vp:
                    return fat_kd
                with warnings.catch_warnings():
                    # Warned once for the specimen Vp by _prepare_loading.
                    warnings.simplefilter('ignore', UserWarning)
                    return self._fatigue_knockdown_factor(mode, cycles, R, Vp)

            def kd(Vp: float) -> float:
                # The expression of get_failure_load, so the two agree.
                return float(model_func(Vp, mode)) * env_kd * fatigue(Vp)

            builtin = monotone = isinstance(model, str)
            label = str(model if builtin else getattr(
                model, '__name__', 'user_callable'))
            details = {
                'pristine_strength': float(sigma_0),
                'required_stress': required * float(sigma_0),
                'knockdown_at_zero_porosity': kd(0.0),
            }
            if environment is not None:
                details['environment_knockdown'] = float(env_kd)
            if cycles is not None:
                details['fatigue_knockdown'] = float(fat_kd)
                if self.fatigue_model is not None:
                    details['fatigue_model'] = {**self.fatigue_model.describe(), 'R': R}
            amplified = self._amplified_modes(model, (mode,))
            if amplified:
                details['layup_scale'] = float(amplified[mode])
                details['layup_extrapolated'] = True

        Vp = _largest_vp_meeting(kd, required, monotone=monotone)
        achievable = not math.isnan(Vp)
        if mode not in self.PRISTINE_TOUGHNESS_KEY and fatigue_of_vp:
            # The fatigue factor at the allowable (at zero voids without one).
            details['fatigue_knockdown'] = float(fatigue(Vp if achievable else 0.0))
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            details['toughness_uncalibrated'] = bool(
                achievable and _placeholder_applied(
                    self.toughness_knockdown, Vp, (details['fracture_mode'],)))
        return PorosityAllowable(
            Vp=Vp, required_knockdown=required, achievable=achievable,
            extrapolated=bool(builtin and achievable and Vp > _VP_CALIBRATION_MAX),
            mode=mode, model=label, details=details)

    @staticmethod
    def _warn_if_allowable_extrapolated(results: list[PorosityAllowable]) -> None:
        """One ``UserWarning`` for the allowables past the calibration bound."""
        beyond = [r for r in results if r.extrapolated]
        if not beyond:
            return
        parts = ", ".join(f"{r.mode} / {r.model}: Vp = {r.Vp:.4g}" for r in beyond)
        warnings.warn(
            f"Allowable porosity beyond the calibration bound "
            f"(Vp <= {_VP_CALIBRATION_MAX}): {parts}. The laws are "
            f"extrapolated there and the allowable may be inaccurate.",
            UserWarning, stacklevel=3)

    def allowable_porosity(self, required_knockdown: float | None = None,
                           mode: LoadingMode = 'compression',
                           model: KnockdownModel | Callable[[float, str], float]
                           = 'judd_wright',
                           *,
                           required_stress: float | None = None,
                           cycles: float | None = None,
                           environment: dict[str, float] | None = None,
                           R: StressRatio = None) -> PorosityAllowable:
        """Largest void content that still meets a retained-strength requirement.

        The inverse of :meth:`get_failure_load`: the largest
        specimen-average ``Vp`` at which the knockdown of ``mode`` is still
        at least the requirement, and stays so at every smaller ``Vp``. It
        depends on the material, the layup and the coefficients only: the
        mesh's own porosity and its discrete voids do not enter.

        Parameters
        ----------
        required_knockdown : float, optional
            Fraction of the pristine strength to retain, in ``(0, 1]``
            (``0.9`` keeps 90 %). Give this or ``required_stress``.
        mode : str
            Loading mode; see :meth:`apply_loading`. The toughness modes
            are accepted and invert :attr:`toughness_knockdown`.
        model : str or callable
            Knockdown model, as :meth:`get_failure_load` takes it.
        required_stress : float, optional
            Keyword-only. The requirement as a stress in MPa (N/mm for a
            toughness mode), divided by the pristine value. One above the
            pristine value is not achievable.
        cycles, environment, R : optional
            The fatigue and hygrothermal factors of
            :meth:`get_failure_load`. They multiply the knockdown at every
            ``Vp``, so they lower the allowable.

        Returns
        -------
        PorosityAllowable
            ``Vp`` (a fraction), ``achievable``, ``extrapolated`` and the
            ``details`` of the requirement. ``Vp`` is ``1.0`` when every
            void content meets the requirement.

        Raises
        ------
        ValueError
            If not exactly one of the two requirements is given, if it is
            not a finite number above 0, if ``required_knockdown`` exceeds
            1, or as :meth:`get_failure_load` for ``mode`` and ``model``.

        Notes
        -----
        A built-in law decreases with ``Vp``, so the allowable is its one
        crossing with the requirement, found by bisection to the last bit
        and rounded towards the safe side: ``get_failure_load`` at the
        returned ``Vp`` gives a knockdown of at least the requirement. A
        user callable need not decrease: it is first sampled at 201 void
        contents from 0 to 1 and the crossing is taken in the first interval
        where it falls below, so a dip narrower than 0.005 is not seen.

        The built-in laws are calibrated to ``Vp <= 0.05``. An allowable
        beyond that sets ``extrapolated`` and emits one
        :class:`UserWarning`; a layup scale above 1 warns as in
        :meth:`get_failure_load`.

        Examples
        --------
        >>> from porosity_fe import MATERIALS, build_empirical_pipeline
        >>> _, _, solver = build_empirical_pipeline(MATERIALS['T700_epoxy'], 0.02)
        >>> allowable = solver.allowable_porosity(0.9, 'ilss')
        >>> round(allowable.Vp, 4)
        0.0105
        """
        result = self._allowable_porosity(
            required_knockdown, mode, model, required_stress, cycles,
            environment, R)
        self._warn_if_allowable_extrapolated([result])
        if mode in self.PRISTINE_STRENGTH_KEY:
            self._warn_if_layup_amplified(model, (mode,))
        return result

    def get_all_allowable_porosities(
            self,
            required_knockdown: float | dict[str, float],
            extra_models: dict[str, Callable[[float, str], float]] | None = None,
            *,
            cycles: float | None = None,
            environment: dict[str, float] | None = None,
            R: StressRatio = None,
    ) -> dict[str, dict[str, PorosityAllowable]]:
        """Allowable porosity of the strength modes for every built-in model.

        The table of :meth:`allowable_porosity`, laid out like
        :meth:`get_all_failure_loads`: ``{mode: {model: PorosityAllowable}}``.

        Parameters
        ----------
        required_knockdown : float or dict
            One requirement for the five strength modes, or a dict of mode
            to requirement that evaluates only the modes it names (a
            margin of safety differs from one loading mode to the next).
        extra_models : dict[str, callable], optional
            User knockdown callables to add, as in
            :meth:`get_all_failure_loads`.
        cycles, environment, R : optional
            Passed to every :meth:`allowable_porosity` call.

        Raises
        ------
        ValueError
            For a dict that is empty or names a mode that is not a strength
            mode (invert a toughness mode with :meth:`allowable_porosity`).

        Notes
        -----
        The extrapolation and layup warnings are emitted once for the table,
        not once per entry.
        """
        modes = ['compression', 'tension', 'shear', 'ilss', 'transverse_tension']
        if isinstance(required_knockdown, dict):
            unknown = set(required_knockdown) - set(modes)
            if unknown or not required_knockdown:
                raise ValueError(
                    f"required_knockdown must name at least one strength mode "
                    f"of {modes}; got {sorted(required_knockdown)}. A toughness "
                    f"mode is inverted with allowable_porosity().")
            required = {m: required_knockdown[m] for m in modes
                        if m in required_knockdown}
        else:
            required = {m: required_knockdown for m in modes}
        all_models: list[tuple[str, str | Callable[[float, str], float]]] = [
            (name, name) for name in ('judd_wright', 'power_law', 'linear')]
        if extra_models:
            all_models += [(str(label), fn) for label, fn in extra_models.items()]
        results: dict[str, dict[str, PorosityAllowable]] = {}
        for mode, value in required.items():
            results[mode] = {
                label: self._allowable_porosity(
                    value, mode, model, None, cycles, environment, R)
                for label, model in all_models}
        self._warn_if_allowable_extrapolated(
            [r for row in results.values() for r in row.values()])
        self._warn_if_layup_amplified(
            'judd_wright', tuple(m for m in sorted(Calibration.FIBER_DIRECTION_MODES)
                                 if m in results))
        return results

    def local_sensitivities(self, mode: str = 'compression',
                            model: str = 'judd_wright',
                            Vp: float | None = None) -> dict[str, float]:
        """Closed-form local sensitivities of the empirical knockdown.

        Returns the analytic partials ``dKD/dVp`` and ``dKD/dcoef`` (the
        layup-scaled coefficient for the chosen model) at the supplied
        porosity ``Vp``.  The three knockdown laws are closed form, so the
        partials are exact, dimensionless, and effectively free to compute
        (no FD, no sampling).

        Partial-derivative table (with ``c`` denoting the layup-scaled
        coefficient — ``alpha`` for Judd-Wright, ``n`` for power-law,
        ``beta`` for linear):

        =============  ===========================  ===========================
        Model          ``dKD/dVp``                  ``dKD/dcoef``
        =============  ===========================  ===========================
        judd_wright    ``-alpha * KD``              ``-Vp * KD``
        power_law      ``-n * (1 - Vp)**(n-1)``     ``(1-Vp)**n * ln(1-Vp)``
        linear         ``-beta`` (or 0 if clipped)  ``-Vp``  (or 0 if clipped)
        =============  ===========================  ===========================

        Parameters
        ----------
        mode:
            Loading mode (same keys as :meth:`get_failure_load`).
        model:
            Empirical knockdown law: ``'judd_wright'``, ``'power_law'``,
            or ``'linear'``.
        Vp:
            Specimen-average porosity at which to evaluate.  Defaults to
            ``self.mesh.porosity_field.Vp`` — the same value
            :meth:`get_failure_load` uses.

        Returns
        -------
        dict
            ``{'KD': float, 'dKD_dVp': float, 'dKD_dcoef': float}``.
            ``dKD_dcoef`` is the partial with respect to the layup-scaled
            coefficient (alpha/n/beta) that the solver actually applied;
            it already reflects the layup scaling from
            :attr:`layup_scale` (also for user overrides). Unlike
            :meth:`get_failure_load` this method does not warn about a
            layup scale above 1.

            For a toughness mode the partials are those of
            :attr:`toughness_knockdown` for its fracture mode, with ``coef``
            the law's ``b`` (no layup scale): ``'exponential'`` as
            Judd-Wright, ``'linear'`` as linear, ``'none'`` 0 and 0, and a
            callable law raises :class:`NotImplementedError` (use
            :meth:`sensitivity_fd`). ``model`` must be a built-in name and
            does not change them. The dict also carries
            ``'toughness_uncalibrated'``, as on :meth:`get_failure_load`.
        """
        self._check_mode(mode)
        if Vp is None:
            Vp = self.mesh.porosity_field.Vp
        else:
            # A user value: a percent or a negative fraction raises instead
            # of being clipped into [0, 1].
            Vp = float(check_fraction(Vp))
        Vp = self._check_internal_Vp(Vp)
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            self._knockdown_law_entry(model, callable_ok=False)
            return self._toughness_sensitivities(mode, Vp)
        law, coef = self._builtin_law(model, mode, callable_ok=False)
        kd = float(law(Vp, coef))
        match model:
            case 'judd_wright':
                d_dVp = float(-coef * kd)
                d_dcoef = float(-Vp * kd)
            case 'power_law':
                one_minus = 1.0 - Vp
                # Guard the log when Vp = 1 (degenerate edge): KD is 0 there
                # and the d/dn partial collapses to 0 because KD * ln(1-Vp)
                # is 0 * (-inf) in the limit.  We pin it to 0.0 explicitly so
                # callers see a finite value.
                if one_minus <= 0.0:
                    d_dcoef = 0.0
                    d_dVp = 0.0
                else:
                    d_dcoef = float(kd * np.log(one_minus))
                    d_dVp = float(-coef * one_minus**(coef - 1.0))
            case 'linear':
                # The linear law is clipped at 0: once 1 - beta*Vp <= 0 the
                # piecewise-constant 0 floor has zero gradient.
                if kd <= 0.0:
                    d_dVp = 0.0
                    d_dcoef = 0.0
                else:
                    d_dVp = float(-coef)
                    d_dcoef = float(-Vp)
            case _:
                raise NotImplementedError(
                    f"No analytic sensitivities for knockdown model {model!r}; "
                    f"use sensitivity_fd() instead."
                )
        return {'KD': kd, 'dKD_dVp': d_dVp, 'dKD_dcoef': d_dcoef}

    def _toughness_sensitivities(self, mode: str, Vp: float) -> dict[str, float]:
        """:meth:`local_sensitivities` of a toughness mode at ``Vp``."""
        law = self.toughness_knockdown
        fracture_mode = _TOUGHNESS_FRACTURE_MODE[mode]
        if callable(law.law):
            raise NotImplementedError(
                f"No analytic sensitivities for the toughness law "
                f"{law.describe()}; use sensitivity_fd() instead.")
        kd = float(law.factor(Vp, fracture_mode))
        b = law.coefficient(fracture_mode)
        if b is None or (law.law == 'linear' and kd <= 0.0):
            # 'none' is 1 everywhere; the linear law is clipped at 0.
            d_dVp = d_dcoef = 0.0
        elif law.law == 'exponential':
            d_dVp = float(-b * kd)
            d_dcoef = float(-Vp * kd)
        else:  # 'linear', not clipped
            d_dVp = float(-b)
            d_dcoef = float(-Vp)
        return {'KD': kd, 'dKD_dVp': d_dVp, 'dKD_dcoef': d_dcoef,
                'toughness_uncalibrated': _placeholder_applied(
                    law, Vp, (fracture_mode,))}

    def sensitivity_fd(self, mode: str = 'compression',
                       model: str = 'judd_wright',
                       param: str = 'Vp',
                       h: float = 1e-4) -> float:
        """Central-difference fallback for the local knockdown sensitivity.

        For a law whose gradient is not closed form, such as a callable
        toughness law. For the bundled empirical models it
        matches :meth:`local_sensitivities` to ~1e-7, as a cross-check.

        Parameters
        ----------
        mode:
            Loading mode (same keys as :meth:`get_failure_load`).
        model:
            Empirical knockdown law.
        param:
            Either ``'Vp'`` (porosity) or ``'coef'`` (the layup-scaled
            coefficient that the model actually applied — alpha/n/beta).
        h:
            Step size for the central difference.

        Returns
        -------
        float
            ``(KD(x+h) - KD(x-h)) / (2*h)`` evaluated at the same
            ``Vp_mean`` :meth:`get_failure_load` uses.

            For a toughness mode the difference is taken on
            :attr:`toughness_knockdown` (``coef`` is its ``b``; ``model``
            must be a built-in name and does not change it). ``'none'``
            gives 0; a callable law has no coefficient, so it takes
            ``param='Vp'`` only, at a ``Vp_mean`` at least ``h`` from 0 and
            1.
        """
        self._check_mode(mode)
        if mode in self.PRISTINE_TOUGHNESS_KEY:
            self._knockdown_law_entry(model, callable_ok=False)
            return self._toughness_sensitivity_fd(mode, param, h)
        law, coef = self._builtin_law(model, mode, callable_ok=False)
        if param not in ('Vp', 'coef'):
            raise ValueError(
                f"param must be 'Vp' or 'coef', got {param!r}."
            )
        Vp0 = float(self.mesh.porosity_field.Vp)
        coef0 = float(coef)

        # Evaluate the law directly so the parameter can be perturbed
        # without mutating solver state.
        def f(Vp_val, coef_val):
            return float(law(Vp_val, coef_val))

        if param == 'Vp':
            return float((f(Vp0 + h, coef0) - f(Vp0 - h, coef0)) / (2.0 * h))
        # param == 'coef'
        return float((f(Vp0, coef0 + h) - f(Vp0, coef0 - h)) / (2.0 * h))

    def _toughness_sensitivity_fd(self, mode: str, param: str, h: float) -> float:
        """:meth:`sensitivity_fd` of a toughness mode."""
        if param not in ('Vp', 'coef'):
            raise ValueError(
                f"param must be 'Vp' or 'coef', got {param!r}."
            )
        law = self.toughness_knockdown
        fracture_mode = _TOUGHNESS_FRACTURE_MODE[mode]
        Vp0 = float(self.mesh.porosity_field.Vp)
        if law.law == 'none':
            return 0.0
        if callable(law.law):
            if param == 'coef':
                raise ValueError(
                    f"The toughness law {law.describe()} has no coefficient; "
                    "use param='Vp'.")
            # law.factor checks that Vp0 -/+ h is a fraction in [0, 1].
            return float((law.factor(Vp0 + h, fracture_mode)
                          - law.factor(Vp0 - h, fracture_mode)) / (2.0 * h))
        # The built-in form itself (_TOUGHNESS_LAWS, the one implementation
        # the law evaluates), so the coefficient can be perturbed.
        form = _TOUGHNESS_LAWS[law.law]
        b0 = law.coefficient(fracture_mode)
        assert b0 is not None

        def f(Vp_val: float, b_val: float) -> float:
            return float(form(np.asarray(Vp_val, dtype=float), b_val))

        if param == 'Vp':
            return float((f(Vp0 + h, b0) - f(Vp0 - h, b0)) / (2.0 * h))
        return float((f(Vp0, b0 + h) - f(Vp0, b0 - h)) / (2.0 * h))


# Wire the fatigue calibration into ``Calibration`` after the fatigue
# module has finished importing. This breaks the
# ``fatigue -> empirical -> fatigue`` cycle: ``fatigue.py`` defines the
# canonical dict/floor, and ``Calibration`` exposes the same objects so
# callers can discover every tuning surface from one namespace (#121).
from .fatigue import _FATIGUE_B_QI as _FATIGUE_B_QI_SRC  # noqa: E402
from .fatigue import _FATIGUE_KD_FLOOR as _FATIGUE_KD_FLOOR_SRC  # noqa: E402

Calibration.FATIGUE_B_QI = _FATIGUE_B_QI_SRC
Calibration.FATIGUE_KD_FLOOR = _FATIGUE_KD_FLOOR_SRC

