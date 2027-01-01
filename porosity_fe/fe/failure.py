"""FE failure criteria and porosity-degraded ply strengths.

Pure functions over recovered ply-local stresses, used by
:meth:`FESolver.solve <porosity_fe.fe.solver.FESolver.solve>`; split out of
``fe/solver.py`` (IMPROVEMENT_PLAN 5.1). :class:`FESolver` keeps its
``_degraded_strengths`` / ``_evaluate_*`` methods as thin wrappers.
"""

from __future__ import annotations

from typing import cast

import numpy as np

from .._types import (
    _DEFAULT_STRENGTH_DEGRADATION,
    STRENGTH_DEGRADATIONS,
    STRENGTH_POROSITIES,
    PorosityDegradation,
    StrengthDegradation,
)
from ..empirical import _VP_CALIBRATION_MAX, Calibration, _kd_judd_wright
from ..homogenization import (
    _DEFAULT_POROSITY_DEGRADATION,
    _check_porosity_degradation,
    _degraded_composite_stiffness,
    _mt_effective_stiffness,
)
from ..materials import MaterialProperties
from ..ply_stack import PlyStack
from . import larc
from .element import VOID_VP_THRESHOLD

#: Failure criteria accepted by :func:`evaluate_failure` and
#: :meth:`FESolver.solve <porosity_fe.fe.solver.FESolver.solve>`.
SUPPORTED_FAILURE_CRITERIA: tuple[str, ...] = (
    'tsai_wu', 'hashin', 'max_stress', 'larc04')

# STRENGTH_DEGRADATIONS (imported above): the rules that degrade the ply
# strengths with porosity, ``FESolver(..., strength_degradation=...)``; see
# :data:`porosity_fe.StrengthDegradation` and :func:`degraded_strengths`.

#: Under ``strength_degradation='empirical'``, the empirical loading mode
#: whose calibrated Judd-Wright coefficient
#: (:attr:`Calibration.JUDD_WRIGHT_ALPHA_QI`) degrades each ply strength,
#: by the :class:`~porosity_fe.MaterialProperties` field of the strength.
#: ``'interlaminar_tension'`` is not a mode of the empirical path: its
#: coefficient is :attr:`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`.
#: An interlaminar strength the material leaves unset is filled by a
#: stand-in and still takes the coefficient of its own entry here
#: (``sigma_3t``, ``tau_13``), not the stand-in's.
#: ``sigma_2c`` has no dataset and takes the in-plane shear coefficient,
#: transverse compression being a matrix shear failure; the coefficient of
#: compression or of transverse tension instead moves the validation error of
#: the FE strengths by less than 0.01 percentage points (theory page on
#: failure).
EMPIRICAL_STRENGTH_MODES: dict[str, str] = {
    'sigma_1t': 'tension',
    'sigma_1c': 'compression',
    'sigma_2t': 'transverse_tension',
    'sigma_2c': 'shear',
    'tau_12': 'shear',
    'tau_ilss': 'ilss',
    'sigma_3t': 'interlaminar_tension',
    'tau_13': 'ilss',
}

#: Void content up to which the empirical coefficients are calibrated
#: (``Vp <= 0.05``); beyond it ``'empirical'`` strengths are extrapolated.
EMPIRICAL_STRENGTH_VP_MAX: float = _VP_CALIBRATION_MAX


def _check_criterion_material(criterion: str,
                              material: MaterialProperties | PlyStack) -> None:
    """Raise ``ValueError`` for a ply ``criterion`` cannot describe: with
    ``'larc04'``, one whose compressive strength is not a kinking load
    (:func:`~porosity_fe.fe.larc.larc04_constants`)."""
    if criterion == 'larc04':
        for m in (material.materials if isinstance(material, PlyStack) else (material,)):
            larc.larc04_constants(m)


def _check_strength_degradation(strength_degradation: str) -> str:
    """Return ``strength_degradation`` if it is supported, else raise ``ValueError``."""
    if strength_degradation not in STRENGTH_DEGRADATIONS:
        raise ValueError(
            f"Unknown strength_degradation {strength_degradation!r}. "
            f"Use one of {list(STRENGTH_DEGRADATIONS)}."
        )
    return strength_degradation


def empirical_strength_factor(strength: str, elem_Vp: float) -> float:
    """Retention of one ply strength under ``strength_degradation='empirical'``.

    ``exp(-alpha Vp)``, the Judd-Wright law with the calibrated coefficient
    of the strength's mode (:data:`EMPIRICAL_STRENGTH_MODES`), at the void
    content ``elem_Vp`` (a fraction). ``strength`` is the
    :class:`~porosity_fe.MaterialProperties` field of the strength
    (``'sigma_1t'``, ``'sigma_1c'``, ``'sigma_2t'``, ``'sigma_2c'``,
    ``'tau_12'``, ``'tau_ilss'``, ``'sigma_3t'``, ``'tau_13'``). The
    coefficients are the laminate ones; no layup scale applies, since the
    FE model resolves the layup. Calibrated to
    :data:`EMPIRICAL_STRENGTH_VP_MAX`.

    Examples
    --------
    >>> round(empirical_strength_factor('tau_ilss', 0.03), 4)    # alpha = 10
    0.7408
    >>> empirical_strength_factor('sigma_1c', 0.0)
    1.0
    """
    if strength not in EMPIRICAL_STRENGTH_MODES:
        raise ValueError(
            f"Unknown strength {strength!r}. Use one of {list(EMPIRICAL_STRENGTH_MODES)}.")
    mode = EMPIRICAL_STRENGTH_MODES[strength]
    alpha = Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION \
        if mode == 'interlaminar_tension' else Calibration.JUDD_WRIGHT_ALPHA_QI[mode]
    return float(_kd_judd_wright(float(elem_Vp), alpha))


#: Empty per-mode failure-index dict used when an element is skipped
#: (void) or for criteria that do not populate a particular mode.
#: Separate failure modes of the Hashin and max-stress criteria, the keys
#: of :attr:`~porosity_fe.FieldResults.failure_mode_maxima` (besides
#: ``'max_fi'`` in the breakdown at the maximum).
MODE_KEYS: tuple[str, ...] = (
    'fiber_t', 'fiber_c', 'matrix_t', 'matrix_c', 'shear', 'delamination')

EMPTY_MODE_FI: dict[str, float] = {
    'max_fi': 0.0,
    'fiber_t': 0.0,
    'fiber_c': 0.0,
    'matrix_t': 0.0,
    'matrix_c': 0.0,
    'shear': 0.0,
    'delamination': 0.0,
}

def _element_porosity_and_skip(porosity: np.ndarray, elements: np.ndarray,
                               void_elements=None) -> tuple[np.ndarray, np.ndarray]:
    """Nodal-mean element porosity and the mask of elements failure ignores.

    An element is skipped if its mean porosity exceeds
    :data:`~porosity_fe.fe.element.VOID_VP_THRESHOLD` or it is a geometric
    void (``void_elements``, the indices in ``CompositeMesh.void_elements``).
    """
    elem_Vp = np.clip(np.mean(porosity[elements], axis=1), 0.0, 1.0)
    skip = elem_Vp > VOID_VP_THRESHOLD
    if void_elements is not None:
        void_idx = np.asarray(void_elements, dtype=np.intp).ravel()
        if void_idx.size:
            skip[void_idx] = True
    return elem_Vp, skip


def _check_strength_porosity(strength_porosity: str) -> str:
    """Return ``strength_porosity`` if it is supported, else raise ``ValueError``."""
    if strength_porosity not in STRENGTH_POROSITIES:
        raise ValueError(
            f"Unknown strength_porosity {strength_porosity!r}. "
            f"Use one of {list(STRENGTH_POROSITIES)}.")
    return strength_porosity


def ply_porosity(mesh) -> np.ndarray:
    """Void content of every element's ply at the element's place in the plane.

    ``(n_elem,)``: the mean over the element layers of the ply, weighted with
    their thickness. Void elements are left out of the mean and keep their own
    value. With one element layer per ply it is each element's own void
    content, and so it is where the void content does not vary through a ply.
    """
    own, skip = _element_porosity_and_skip(mesh.porosity, mesh.elements, mesh.void_elements)
    layers = int(mesh.nz)
    vp = own.reshape(layers, -1)
    solid = ~skip.reshape(layers, -1)
    height = np.ptp(np.asarray(mesh.nodes)[mesh.elements][:, :, 2], axis=1).reshape(layers, -1)
    ply = np.asarray(mesh.elem_ply_ids).reshape(layers, -1)[:, 0]
    out = vp.copy()
    for p in np.unique(ply):
        rows = np.flatnonzero(ply == p)
        if rows.size == 1:
            continue
        weight = height[rows] * solid[rows]
        total = weight.sum(axis=0)
        mean = np.divide((weight * vp[rows]).sum(axis=0), total,
                         out=np.zeros_like(total), where=total > 0.0)
        # A ply of one void content keeps it to the last bit.
        same = np.ptp(np.where(solid[rows], vp[rows], mean), axis=0) == 0.0
        out[rows] = np.where(solid[rows] & ~same, mean, vp[rows])
    return out.reshape(-1)


def strength_porosity_of(mesh, strength_porosity: str) -> np.ndarray | None:
    """The ``strength_Vp`` of :func:`evaluate_failure` for a rule of
    :data:`porosity_fe.StrengthPorosity`: ``None`` for ``'element'``."""
    return ply_porosity(mesh) if strength_porosity == 'ply' else None


def _strength_Vp(elem_Vp: np.ndarray, strength_Vp: np.ndarray | None) -> np.ndarray:
    """The void contents the strengths read: ``strength_Vp`` if given."""
    if strength_Vp is None:
        return elem_Vp
    given = np.asarray(strength_Vp, dtype=float)
    if given.shape != elem_Vp.shape or not np.all(np.isfinite(given)):
        raise ValueError(
            f"strength_Vp must be {elem_Vp.shape[0]} finite void contents, one per "
            f"element; got shape {given.shape}.")
    return np.clip(given, 0.0, 1.0)


def _material_groups(material: MaterialProperties | PlyStack, n_elem: int,
                     element_material_ids: np.ndarray | None, void_elements
                     ) -> list[tuple[MaterialProperties, object]] | None:
    """Per-material ``(material, void_elements)`` runs of a hybrid stack.

    ``None`` for a single material (the caller's unchanged path). For a
    :class:`~porosity_fe.PlyStack` of several materials, one entry per
    material whose ``void_elements`` adds every element of the other
    materials, so the single-material code skips them and its per-element
    results are the material's own (0 failure index and ``inf`` load
    factor elsewhere).
    """
    if not isinstance(material, PlyStack):
        return None
    if element_material_ids is None:
        raise ValueError(
            "A PlyStack needs element_material_ids, the material index of "
            "every element (CompositeMesh.elem_material_ids).")
    ids = np.asarray(element_material_ids, dtype=np.intp).ravel()
    if ids.shape != (n_elem,):
        raise ValueError(
            f"element_material_ids has {ids.size} entries for {n_elem} elements.")
    voids = (np.zeros(0, dtype=np.intp) if void_elements is None
             else np.asarray(void_elements, dtype=np.intp).ravel())
    return [(m, np.union1d(voids, np.flatnonzero(ids != i)))
            for i, m in enumerate(material.materials)]


#: Optional interlaminar strength overrides ``(Z_t, S_13)`` (MPa) of one
#: element, or arrays of them; ``None`` in a slot keeps that criterion's
#: historical stand-in (see :func:`degraded_interlaminar_strengths`).
Interlaminar = tuple[float | np.ndarray | None, float | np.ndarray | None]
#: The scalar form, for one element's Tsai-Wu coefficients.
ScalarInterlaminar = tuple[float | None, float | None]

#: Stand-in for the interlaminar shear strength ``S_13`` of each criterion
#: when ``MaterialProperties.tau_13`` is ``None``: the in-plane ``tau_12``
#: for Tsai-Wu and maximum stress, the short-beam ``tau_ilss`` for Hashin's
#: delamination mode and for the interface onset criteria of
#: :mod:`porosity_fe.fe.interlaminar` (theory page on failure, "Strengths
#: and their fallbacks"). The stand-in is resolved here, and takes the
#: porosity factor of ``S_13``, under the default
#: ``strength_degradation='empirical'``; under ``'stiffness'`` only with
#: ``porosity_degradation='directional'`` or in-situ strengths, and is left to
#: each criterion otherwise.
_S13_STAND_IN: dict[str, str] = {
    'tsai_wu': 'tau_12',
    'max_stress': 'tau_12',
    'hashin': 'tau_ilss',
    'larc04': 'tau_ilss',
    'brewer_lagace': 'tau_ilss',
    'ye': 'tau_ilss',
}


def _strength_ratios(material: MaterialProperties, void_shape_radii: tuple | None,
                     elem_Vp: float) -> tuple[float, float]:
    """Porosity retention ratios ``(r_matrix, r_fiber)`` of the strengths under
    ``strength_degradation='stiffness'``.

    See :func:`degraded_strengths` for the rule; both are 1.0 at
    ``elem_Vp <= 1e-12``. The same for every ``porosity_degradation``:
    the directional mapping changes only the interlaminar ratios of
    :func:`_interlaminar_strength_ratios`. Without ``void_shape_radii`` the
    voids are spheres here, whatever shape the stiffness rule takes.
    """
    mat = material
    C_m_pristine = mat.get_isotropic_matrix_stiffness()
    if elem_Vp > 1e-12:
        C_eff = _mt_effective_stiffness(
            C_m_pristine, elem_Vp,
            void_shape_radii,
            mat.matrix_poisson)
        # Matrix stiffness degradation ratio (matrix-dominated)
        r_matrix = np.sqrt(max(C_eff[0, 0] / C_m_pristine[0, 0], 0.0))
        # Fiber-direction ratio: scale by ROM ratio (much weaker effect)
        E_m = mat.matrix_modulus
        E_m_eff_approx = E_m * max(C_eff[0, 0] / C_m_pristine[0, 0], 0.0)
        Vf = mat.fiber_volume_fraction
        Vm = 1.0 - Vf
        r_fiber = (Vf * mat.fiber_modulus + Vm * E_m_eff_approx) / \
                  (Vf * mat.fiber_modulus + Vm * E_m)
        r_fiber = np.sqrt(max(r_fiber, 0.0))  # sqrt for strength vs stiffness
    else:
        r_matrix = 1.0
        r_fiber = 1.0
    return r_matrix, r_fiber


def _interlaminar_strength_ratios(
        material: MaterialProperties, void_shape_radii: tuple | None, elem_Vp: float, *,
        porosity_degradation: PorosityDegradation = _DEFAULT_POROSITY_DEGRADATION,
        ) -> tuple[float, float, float]:
    """Porosity retention ratios ``(r_Zt, r_S13, r_S23)`` of the interlaminar
    strengths ``Z_t``, ``S_13`` and ``S_23`` (and of ``Z_c``) under
    ``strength_degradation='stiffness'``.

    Without ``'directional'`` all three are the matrix ratio ``r_m`` of
    :func:`_strength_ratios`, whatever the void shape. With
    ``'directional'``, and ``rho_kk = C*_kk / C_m,kk`` the diagonal
    retention of the Mori-Tanaka tensor of the porous matrix in the ply
    axes (``k = 1..6`` in Voigt order)::

        r_Zt  = r_m sqrt(rho_33 / rho_22)
        r_S13 = r_m sqrt(rho_55 / rho_66)
        r_S23 = r_m sqrt(rho_44 / rho_66)

    Each is relative to the in-plane ratio, so spherical voids
    (``rho_33 = rho_22``, ``rho_44 = rho_55 = rho_66``) keep ``r_m``
    exactly, as every other strength does; a literal ``sqrt(rho_55)`` would
    change spherical results (0.972 against ``r_m = 0.959`` at ``Vp =
    0.03``). For penny voids in the ply plane ``rho_22 = rho_11``, so
    ``r_Zt = sqrt(rho_33)``: the ``C_33`` rule of delamination plan 1.4.
    All are 1.0 at ``elem_Vp <= 1e-12``.
    """
    _check_porosity_degradation(porosity_degradation)
    r_matrix, _ = _strength_ratios(material, void_shape_radii, elem_Vp)
    if porosity_degradation != 'directional' or elem_Vp <= 1e-12:
        return r_matrix, r_matrix, r_matrix
    C_m = material.get_isotropic_matrix_stiffness()
    C_eff = _mt_effective_stiffness(C_m, elem_Vp, void_shape_radii,
                                    material.matrix_poisson)
    rho = np.diag(C_eff) / np.diag(C_m)

    def relative(num: int, den: int) -> float:
        if not rho[den] > 0.0:
            return 1.0
        return float(np.sqrt(max(rho[num] / rho[den], 0.0)))

    return (r_matrix * relative(2, 1), r_matrix * relative(4, 5),
            r_matrix * relative(3, 5))


def degraded_interlaminar_strengths(
        material: MaterialProperties, void_shape_radii: tuple | None, elem_Vp: float, *,
        porosity_degradation: PorosityDegradation = _DEFAULT_POROSITY_DEGRADATION,
        criterion: str | None = None,
        strength_degradation: StrengthDegradation = _DEFAULT_STRENGTH_DEGRADATION,
        ) -> tuple[float | None, float | None]:
    """Porosity-degraded optional interlaminar strengths ``(Z_t, S_13)``.

    With ``strength_degradation='empirical'``, the default, both slots are
    always set: ``Z_t`` is ``MaterialProperties.sigma_3t``, or its stand-in
    ``sigma_2t``; ``S_13`` is ``tau_13``, or the stand-in of ``criterion``
    (:data:`_S13_STAND_IN`: ``tau_12`` for ``'tsai_wu'`` and
    ``'max_stress'``, ``tau_ilss`` for ``'hashin'``, ``'larc04'``,
    ``'brewer_lagace'`` and ``'ye'``). Each takes the calibrated factor of
    its own mode (:func:`empirical_strength_factor`) whatever strength
    fills it: ``Z_t`` the interlaminar-tension law
    (:attr:`Calibration.JUDD_WRIGHT_ALPHA_INTERLAMINAR_TENSION`), ``S_13`` the
    interlaminar-shear law. So the ``13`` shear follows the law fitted to
    short-beam tests whether or not the material sets ``tau_13``, and
    under every criterion; ``porosity_degradation`` changes no strength
    then.

    With ``strength_degradation='stiffness'`` and a ``porosity_degradation``
    other than ``'directional'``:
    ``MaterialProperties.sigma_3t`` and ``tau_13`` scaled by the same
    matrix ratio ``r_m`` as the matrix strengths of
    :func:`degraded_strengths`, and floored the same way. A slot is
    ``None`` when the material leaves that strength unset, and every
    criterion then keeps its historical stand-in: ``Z_t = Y_t``
    (``sigma_2t``) everywhere; ``S_13 = S_12`` (``tau_12``) for Tsai-Wu and
    maximum stress, ``S_13 = S_23`` (``tau_ilss``) for Hashin's delamination
    mode and the interface onset criteria. ``criterion`` is ignored.

    With ``'stiffness'`` and ``'directional'`` both slots are always set, with
    the stand-ins above, so that the criteria use the direction-aware ratios of
    :func:`_interlaminar_strength_ratios` for the through-thickness
    quantities: ``Z_t`` is scaled by ``r_Zt`` and ``S_13`` by ``r_S13``. For
    spherical voids both ratios equal ``r_m`` and the criteria give what they
    give without the override.

    Both slots are set too for a material with in-situ strengths, from its
    own ``sigma_2t`` and ``tau_12`` or ``tau_ilss``: neighbouring plies do not
    hold a crack between the plies closed.

    Parameters
    ----------
    material : MaterialProperties
        Pristine ply properties.
    void_shape_radii : tuple
        Void shape of the Mori-Tanaka degradation of ``'stiffness'``.
    elem_Vp : float
        Void volume fraction in [0, 1].
    porosity_degradation : {'long_voids', 'diluted', 'isotropic', 'directional'}
        Keyword-only; see :data:`porosity_fe.PorosityDegradation`. Read with
        ``'stiffness'`` only.
    criterion : str, optional
        Keyword-only. The criterion the strengths are for, needed with
        ``'directional'`` or ``'empirical'`` when ``tau_13`` is ``None`` to
        pick the ``S_13`` stand-in.
    strength_degradation : {'empirical', 'stiffness'}
        Keyword-only; see :func:`degraded_strengths`.

    Returns
    -------
    (Zt_s, S13_s) : tuple of float or None
        Degraded strengths in MPa, ``None`` where the material leaves the
        strength unset (only with ``'stiffness'``, a ``porosity_degradation``
        other than ``'directional'`` and no in-situ strengths).

    Raises
    ------
    ValueError
        On an unknown ``porosity_degradation`` or ``strength_degradation``,
        or with ``'directional'`` or ``'empirical'`` when ``tau_13`` is
        ``None`` and ``criterion`` is not one of :data:`_S13_STAND_IN`.
    """
    _check_porosity_degradation(porosity_degradation)
    _check_strength_degradation(strength_degradation)
    directional = porosity_degradation == 'directional'
    empirical = strength_degradation == 'empirical'
    if not (directional or empirical) and not _has_interlaminar(material):
        return None, None
    floor = Calibration.STRENGTH_FLOOR_MPA
    Zt0 = material.sigma_3t
    S13_0 = material.tau_13
    in_situ = _has_in_situ(material)
    if directional or empirical or in_situ:
        if Zt0 is None:
            Zt0 = material.sigma_2t
        if S13_0 is None:
            if criterion not in _S13_STAND_IN:
                option = ("strength_degradation='empirical'" if empirical
                          else "porosity_degradation='directional'" if directional
                          else "A material with in-situ strengths")
                raise ValueError(
                    f"{option} needs the criterion "
                    f"to pick the S_13 stand-in when material.tau_13 is None; "
                    f"got criterion={criterion!r}, expected one of "
                    f"{list(_S13_STAND_IN)}.")
            S13_0 = getattr(material, _S13_STAND_IN[criterion])
    if empirical:
        # The factor of the slot, not of the strength standing in for it.
        r_Zt = empirical_strength_factor('sigma_3t', elem_Vp)
        r_S13 = empirical_strength_factor('tau_13', elem_Vp)
    else:
        r_Zt, r_S13, _ = _interlaminar_strength_ratios(
            material, void_shape_radii, elem_Vp,
            porosity_degradation=porosity_degradation)
    Zt = None if Zt0 is None else max(float(Zt0) * r_Zt, floor)
    S13 = None if S13_0 is None else max(float(S13_0) * r_S13, floor)
    return Zt, S13


def _has_in_situ(material: MaterialProperties) -> bool:
    """Whether the material sets an in-situ strength."""
    return material.sigma_2t_in_situ is not None or material.tau_12_in_situ is not None


def _has_interlaminar(material: MaterialProperties) -> bool:
    """Whether the criteria need the interlaminar strengths passed to them: the
    material sets ``sigma_3t`` or ``tau_13``, or in-situ strengths, which must
    not stand in for them."""
    return (material.sigma_3t is not None or material.tau_13 is not None
            or _has_in_situ(material))


def _in_plane_matrix_strengths(material: MaterialProperties) -> tuple[float, float]:
    """``(Y_t, S_12)`` of the pristine ply where it is: in situ where set."""
    return (material.sigma_2t if material.sigma_2t_in_situ is None
            else material.sigma_2t_in_situ,
            material.tau_12 if material.tau_12_in_situ is None else material.tau_12_in_situ)


def degraded_strengths(material: MaterialProperties, void_shape_radii: tuple | None,
                       elem_Vp: float, *,
                       porosity_degradation: PorosityDegradation =
                       _DEFAULT_POROSITY_DEGRADATION,
                       strength_degradation: StrengthDegradation =
                       _DEFAULT_STRENGTH_DEGRADATION,
                       ) -> tuple[float, float, float, float, float, float]:
    """Return per-element porosity-degraded ply strengths.

    Implements the strength-degradation block shared by all failure
    criteria, by either rule of ``strength_degradation``. Strengths are clamped
    to a small numerical floor so the per-criterion polynomial cannot divide by
    zero.

    Calibrated rule (``'empirical'``, the default)
    ----------------------------------------------
    Each strength takes the calibrated Judd-Wright law of its mode at the
    element's void content, ``exp(-alpha Vp)``
    (:func:`empirical_strength_factor`, :data:`EMPIRICAL_STRENGTH_MODES`):
    ``Xt`` the tension coefficient, ``Xc`` compression, ``Yt`` transverse
    tension, ``S12`` and ``Yc`` in-plane shear, ``S23`` interlaminar shear.
    The void shape and ``porosity_degradation`` do not enter. On the
    validation database the FE first-ply-failure strengths have a mean
    absolute error of 13.0 % with it and of 21.2 % with ``'stiffness'``
    (``validate_porosity --fe --fe-first-ply``; 39 sets of tests); the
    ultimate loads, which are what the coupon tests measure, 12.4 % and
    21.4 %, against 12.8 % for the empirical solver, whose coefficients these
    are. The coefficients are fitted to laminate coupons up to 5 % voids and
    applied here to a ply at the local void content, an assumption; and a
    first-ply failure is not a laminate's strength.

    Stiffness heuristic (``'stiffness'``)
    -------------------------------------
    Per-component strengths are scaled by the square root of a stiffness
    retention ratio. Fiber-direction strengths (``Xt``, ``Xc``) follow the
    rule-of-mixtures fiber ratio (matrix porosity has only a weak indirect
    effect via ``E_m_eff``); transverse and shear strengths (``Yt``, ``Yc``,
    ``S12``, ``S23``) follow the Mori-Tanaka matrix stiffness ratio::

        r_matrix = sqrt(C_eff[0, 0] / C_pristine[0, 0])
        Yt  = sigma_2t  * r_matrix
        Yc  = sigma_2c  * r_matrix
        S12 = tau_12    * r_matrix
        S23 = tau_ilss  * r_matrix

    and analogously for the fiber-direction components via a rule-of-
    mixtures effective-modulus ratio (also taken under a square root).

    With ``porosity_degradation='directional'`` (keyword-only; the others
    follow the rule above) the interlaminar shear strength takes
    its own direction's ratio, ``S23 = tau_ilss * r_S23`` with ``r_S23 =
    r_matrix sqrt(rho_44 / rho_66)`` of :func:`_interlaminar_strength_ratios`,
    and :func:`degraded_interlaminar_strengths` always supplies ``Z_t`` and
    ``S_13`` (from the set strengths or their stand-ins) scaled by ``r_Zt``
    and ``r_S13``. The in-plane and fibre strengths keep the rule above.
    For spherical voids every ratio is ``r_matrix`` and nothing changes.

    Loosely motivated by Puck-style strength-stiffness coupling (Puck &
    Schurmann 2002), but not directly derived from a published model.
    Alternative scalings exist in the literature -- e.g. linear (``r``),
    quadratic (``r**2``), and Davila-style critical-element forms.

    In-situ strengths
    -----------------
    Under either rule ``Yt`` and ``S12`` start from the material's in-situ
    strengths (``sigma_2t_in_situ``, ``tau_12_in_situ``) where it sets them, and
    take the same factor.

    FE vs. empirical divergence
    ---------------------------
    The empirical solver applies a knockdown once, to the laminate, at the
    specimen-average void content, with a layup scale and by any of three laws
    (Judd-Wright, power-law, linear). Here a coefficient acts on one ply strength
    at the local void content, and a criterion combines the ply stresses, so FE
    and empirical predictions may diverge for the same ``(layup, Vp)``. This is by
    design -- see the README section on Solver Selection (FE vs.
    empirical) for guidance on which path to trust for which question.

    Parameters
    ----------
    elem_Vp : float
        Element-average void volume fraction in [0, 1].
    porosity_degradation : {'long_voids', 'diluted', 'isotropic', 'directional'}
        Keyword-only; see :data:`porosity_fe.PorosityDegradation`.
    strength_degradation : {'empirical', 'stiffness'}
        Keyword-only; see :data:`porosity_fe.StrengthDegradation`.

    Returns
    -------
    (Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s) : tuple of floats
        Floor-clamped degraded strengths in MPa. The optional interlaminar
        strengths ``sigma_3t`` and ``tau_13`` are degraded by the same
        ``r_matrix`` in :func:`degraded_interlaminar_strengths` (by
        ``r_Zt`` and ``r_S13`` with ``'directional'``).
    """
    _check_porosity_degradation(porosity_degradation)
    _check_strength_degradation(strength_degradation)
    mat = material
    Yt0, S12_0 = _in_plane_matrix_strengths(mat)
    if strength_degradation == 'empirical':
        Xt, Xc, Yt, Yc, S12, S23 = (
            value * empirical_strength_factor(name, elem_Vp)
            for name, value in (('sigma_1t', mat.sigma_1t), ('sigma_1c', mat.sigma_1c),
                                ('sigma_2t', Yt0), ('sigma_2c', mat.sigma_2c),
                                ('tau_12', S12_0), ('tau_ilss', mat.tau_ilss)))
    else:
        r_matrix, r_fiber = _strength_ratios(material, void_shape_radii, elem_Vp)
        r_S23 = r_matrix if porosity_degradation != 'directional' else \
            _interlaminar_strength_ratios(
                material, void_shape_radii, elem_Vp,
                porosity_degradation=porosity_degradation)[2]

        Xt = mat.sigma_1t * r_fiber
        Xc = mat.sigma_1c * r_fiber
        Yt = Yt0 * r_matrix
        Yc = mat.sigma_2c * r_matrix
        S12 = S12_0 * r_matrix
        S23 = mat.tau_ilss * r_S23

    # Strengths approaching zero make the 1/X reciprocals overflow to
    # inf; clamp to a numerical floor so a heavily-degraded element
    # produces a large-but-finite failure index instead of poisoning the
    # global max with inf/NaN. Canonical value in Calibration (#121).
    strength_floor = Calibration.STRENGTH_FLOOR_MPA  # MPa
    return (max(Xt, strength_floor),
            max(Xc, strength_floor),
            max(Yt, strength_floor),
            max(Yc, strength_floor),
            max(S12, strength_floor),
            max(S23, strength_floor))

def evaluate_failure(stress_local: np.ndarray, porosity: np.ndarray,
                     elements: np.ndarray, material: MaterialProperties | PlyStack,
                     void_shape_radii: tuple | None, criterion: str = 'tsai_wu',
                     void_elements=None,
                     mode_fields: dict[str, np.ndarray] | None = None, *,
                     porosity_degradation: PorosityDegradation =
                     _DEFAULT_POROSITY_DEGRADATION,
                     element_material_ids: np.ndarray | None = None,
                     strength_degradation: StrengthDegradation =
                     _DEFAULT_STRENGTH_DEGRADATION,
                     strength_Vp: np.ndarray | None = None,
                     ) -> tuple[float, np.ndarray, dict[str, float]]:
    """Evaluate the chosen failure criterion at every Gauss point.

    Dispatches to :func:`evaluate_tsai_wu`, :func:`evaluate_hashin`,
    or :func:`evaluate_max_stress` element by element, or to
    :func:`porosity_fe.fe.larc.larc04_modes` for all of them. Per-element
    strength degradation is computed once via :func:`degraded_strengths`
    and reused by the per-criterion polynomials.

    Parameters
    ----------
    stress_local : np.ndarray
        Shape (n_elem, n_gp, 6) local stresses.
    porosity : np.ndarray
        Shape (n_nodes,) nodal void volume fraction.
    elements : np.ndarray
        Shape (n_elem, 8) hex connectivity.
    material : MaterialProperties or PlyStack
        Pristine ply properties (strengths, constituents, ``tsai_wu_F12``).
        When it sets the optional ``sigma_3t`` or ``tau_13``, every
        criterion uses them (:func:`degraded_interlaminar_strengths`). A
        :class:`~porosity_fe.PlyStack` takes ``element_material_ids``, and
        every element is checked against its own material.
    void_shape_radii : tuple
        Void shape of the strength degradation; read with
        ``strength_degradation='stiffness'``, and by ``'larc04'`` for the
        shear stiffness.
    criterion : {'tsai_wu', 'hashin', 'max_stress', 'larc04'}
        Failure criterion to apply.
    void_elements : array-like of int, optional
        Geometric void elements (``CompositeMesh.void_elements``). They are
        skipped, as are elements whose mean porosity exceeds
        :data:`~porosity_fe.fe.element.VOID_VP_THRESHOLD`.
    mode_fields : dict, optional
        If given (an empty dict to fill), it receives the per-element
        maximum over the Gauss points of every separate mode, one
        ``(n_elem,)`` array per key of :data:`MODE_KEYS` (0.0 for skipped
        void elements), for ``'hashin'``, ``'max_stress'`` and ``'larc04'``.
        Tsai-Wu does not separate modes and leaves it empty.
    porosity_degradation : {'long_voids', 'diluted', 'isotropic', 'directional'}
        Keyword-only. Changes a strength only with
        ``strength_degradation='stiffness'``, where ``'directional'`` degrades
        ``Z_t``, ``S_13`` and ``S_23`` by their own stiffness ratios
        (:func:`degraded_interlaminar_strengths`,
        :func:`degraded_strengths`); under ``'larc04'`` it also sets the
        porous ply's shear stiffness. Pass the value the solve used.
    element_material_ids : np.ndarray, optional
        Keyword-only ``(n_elem,)`` index of each element's material in
        ``material.materials`` (``CompositeMesh.elem_material_ids``);
        required with a :class:`~porosity_fe.PlyStack`, ignored otherwise.
    strength_degradation : {'empirical', 'stiffness'}
        Keyword-only rule of the degraded strengths
        (:func:`degraded_strengths`); default ``'empirical'``. Pass the
        value the solve used.
    strength_Vp : np.ndarray, optional
        Keyword-only ``(n_elem,)`` void contents the strengths read instead
        of each element's own (:func:`strength_porosity_of`). Which elements
        are skipped still follows ``porosity``.

    Returns
    -------
    max_fi : float
        Overall maximum failure index.
    per_elem_fi : np.ndarray
        Shape (n_elem,) max-over-Gauss-point failure index per element
        (0.0 for skipped void elements).
    mode_indices : dict
        Per-mode breakdown at the element/GP where ``max_fi`` is
        attained. Keys: ``'max_fi'``, ``'fiber_t'``, ``'fiber_c'``,
        ``'matrix_t'``, ``'matrix_c'``, ``'shear'``, ``'delamination'``. For
        Tsai-Wu the per-mode entries are ``NaN`` (the coupled polynomial does
        not separate modes).
    """
    if criterion not in SUPPORTED_FAILURE_CRITERIA:
        raise ValueError(
            f"Unknown failure criterion {criterion!r}. "
            f"Use one of {list(SUPPORTED_FAILURE_CRITERIA)}."
        )
    _check_porosity_degradation(porosity_degradation)
    _check_strength_degradation(strength_degradation)

    n_elem, _, _ = stress_local.shape
    groups = _material_groups(material, n_elem, element_material_ids, void_elements)
    if groups is not None:
        if len(groups) == 1:
            material, void_elements = groups[0][0], void_elements
        else:
            return _evaluate_failure_by_material(
                stress_local, porosity, elements, groups, void_shape_radii,
                criterion, mode_fields, porosity_degradation, strength_degradation, strength_Vp)
    assert isinstance(material, MaterialProperties)
    per_elem_fi = np.zeros(n_elem, dtype=float)
    # Defense in depth: non-finite porosity silently corrupts elem_Vp.
    if not np.all(np.isfinite(porosity)):  # type: ignore[call-overload]
        raise ValueError(
            f"mesh.porosity contains non-finite values; refusing to evaluate "
            f"{criterion} on a corrupted porosity field."
        )

    # #114: hoist the per-element mean computation outside the loop.
    # The old `np.mean(porosity[elements[e]])` per iteration was an
    # O(n_elem) Python loop where O(1) vectorized NumPy works; this gives
    # ~143x on the inner step and ~1-2 s on a typical 5x5 sweep.
    elem_Vp_all, skip = _element_porosity_and_skip(porosity, elements, void_elements)
    elem_Vp_all = _strength_Vp(elem_Vp_all, strength_Vp)

    max_fi = 0.0
    best_mode_indices: dict[str, float] = dict(EMPTY_MODE_FI)
    per_mode = None
    if mode_fields is not None and criterion != 'tsai_wu':
        per_mode = {k: np.zeros(n_elem, dtype=float) for k in MODE_KEYS}
        mode_fields.update(per_mode)
    if criterion == 'tsai_wu':
        # Tsai-Wu polynomial couples all components — per-mode breakdown
        # is undefined. Surface NaN sentinels so downstream consumers see
        # "criterion did not separate modes" rather than spurious zeros.
        best_mode_indices = {
            'max_fi': 0.0,
            'fiber_t': float('nan'),
            'fiber_c': float('nan'),
            'matrix_t': float('nan'),
            'matrix_c': float('nan'),
            'shear': float('nan'),
            'delamination': float('nan'),
        }

    if criterion == 'larc04':
        active = np.flatnonzero(~skip)
        if not active.size:
            return 0.0, per_elem_fi, best_mode_indices
        ply = _larc04_point_ply(material, void_shape_radii, elem_Vp_all[active],
                                stress_local.shape[1], porosity_degradation,
                                strength_degradation)
        modes = larc.larc04_modes(stress_local[active].reshape(-1, 6), ply)
        by_point = {k: v.reshape(active.size, -1) for k, v in modes.items()}
        if not np.all(np.isfinite(by_point['max_fi'])):
            bad = active[int(np.argmax(~np.isfinite(by_point['max_fi']).all(axis=1)))]
            raise ValueError(
                f"larc04 failure index is non-finite at element {bad} "
                f"(Vp={float(elem_Vp_all[bad]):.4f}).")
        per_elem_fi[active] = by_point['max_fi'].max(axis=1)
        if per_mode is not None:
            for k in MODE_KEYS:
                per_mode[k][active] = by_point[k].max(axis=1)
        worst = np.unravel_index(int(np.argmax(by_point['max_fi'])),
                                 by_point['max_fi'].shape)
        max_fi = float(by_point['max_fi'][worst])
        if max_fi > 0.0:
            best_mode_indices = {'max_fi': max_fi,
                                 **{k: float(by_point[k][worst]) for k in MODE_KEYS}}
        return max_fi, per_elem_fi, best_mode_indices

    # The interlaminar strengths reach the criteria when the empirical
    # strength rule (the default) or the directional degradation supplies
    # them with their own ratios, or when the material sets one; otherwise
    # every criterion keeps its stand-in.
    opted_in = (_has_interlaminar(material) or porosity_degradation == 'directional'
                or strength_degradation == 'empirical')
    # The strengths depend on the element only through its porosity, so they
    # are computed once per distinct level (a structured mesh has few).
    strengths_by_vp: dict[float, tuple] = {}
    for e in range(n_elem):
        elem_Vp = float(elem_Vp_all[e])

        # Skip void elements (carry no meaningful load)
        if skip[e]:
            continue

        level = strengths_by_vp.get(elem_Vp)
        if level is None:
            level = strengths_by_vp[elem_Vp] = (
                degraded_strengths(material, void_shape_radii, elem_Vp,
                                   porosity_degradation=porosity_degradation,
                                   strength_degradation=strength_degradation),
                ({'interlaminar': degraded_interlaminar_strengths(
                    material, void_shape_radii, elem_Vp,
                    porosity_degradation=porosity_degradation, criterion=criterion,
                    strength_degradation=strength_degradation)}
                 if opted_in else {}))
        strengths, kw = level
        s_all = stress_local[e]  # (n_gp, 6)

        if criterion == 'tsai_wu':
            fi_per_gp = evaluate_tsai_wu(s_all, strengths, e, elem_Vp,
                                         material.tsai_wu_F12, **kw)
            elem_max = float(fi_per_gp.max())
            per_elem_fi[e] = elem_max
            if elem_max > max_fi:
                max_fi = elem_max
                best_mode_indices['max_fi'] = elem_max
        else:
            if criterion == 'hashin':
                mode_fi_per_gp = evaluate_hashin(s_all, strengths, **kw)
            else:  # 'max_stress'
                mode_fi_per_gp = evaluate_max_stress(s_all, strengths, **kw)
            # mode_fi_per_gp is a dict of arrays, each shape (n_gp,).
            fi_per_gp = mode_fi_per_gp['max_fi']
            if not np.all(np.isfinite(fi_per_gp)):
                bad_g = int(np.argmax(~np.isfinite(fi_per_gp)))
                raise ValueError(
                    f"{criterion} failure index is non-finite at element "
                    f"{e}, Gauss point {bad_g} (Vp={elem_Vp:.4f}, "
                    f"stress={s_all[bad_g].tolist()})."
                )
            elem_max = float(fi_per_gp.max())
            per_elem_fi[e] = elem_max
            if per_mode is not None:
                for k in MODE_KEYS:
                    per_mode[k][e] = float(np.max(mode_fi_per_gp[k]))
            if elem_max > max_fi:
                max_fi = elem_max
                g_max = int(np.argmax(fi_per_gp))
                best_mode_indices = {
                    'max_fi': elem_max,
                    'fiber_t': float(mode_fi_per_gp['fiber_t'][g_max]),
                    'fiber_c': float(mode_fi_per_gp['fiber_c'][g_max]),
                    'matrix_t': float(mode_fi_per_gp['matrix_t'][g_max]),
                    'matrix_c': float(mode_fi_per_gp['matrix_c'][g_max]),
                    'shear': float(mode_fi_per_gp['shear'][g_max]),
                    'delamination': float(mode_fi_per_gp['delamination'][g_max]),
                }

    return float(max_fi), per_elem_fi, best_mode_indices



def _larc04_point_ply(material: MaterialProperties, void_shape_radii: tuple | None,
                      elem_Vp: np.ndarray, n_gp: int,
                      porosity_degradation: PorosityDegradation,
                      strength_degradation: StrengthDegradation) -> larc.Larc04Ply:
    """The LaRC04 properties at every Gauss point of the elements with the
    void contents ``elem_Vp``: the pristine ply's constants, and each
    element's degraded strengths and ``G_12`` (that of its stiffness)."""
    constants = larc.larc04_constants(material)
    vps, inverse = np.unique(elem_Vp, return_inverse=True)
    rows = []
    for v in vps:
        vp = float(v)
        G12 = _degraded_composite_stiffness(
            vp, void_shape_radii, material,
            porosity_degradation=porosity_degradation)[5, 5]
        rows.append(larc.larc04_ply(
            constants,
            degraded_strengths(material, void_shape_radii, vp,
                               porosity_degradation=porosity_degradation,
                               strength_degradation=strength_degradation),
            G12,
            degraded_interlaminar_strengths(
                material, void_shape_radii, vp,
                porosity_degradation=porosity_degradation, criterion='larc04',
                strength_degradation=strength_degradation)))
    table = np.array(rows, dtype=float)[np.asarray(inverse).reshape(-1)]
    return larc.Larc04Ply(*np.repeat(table, n_gp, axis=0).T)


def _larc04_point_load_factors(prestress: np.ndarray, stress: np.ndarray,
                               ply: larc.Larc04Ply, *, minimum_only: bool = False
                               ) -> np.ndarray:
    """LaRC04 load factor of ``(n, 6)`` stresses on a fixed pre-stress: the
    modes with a closed form (fibre tension, matrix tension, delamination)
    by :func:`_piece_load_factor`, then the others below that."""
    shear = 1.0 / ply.SL ** 2
    inter, inter13 = 1.0 / ply.S23 ** 2, 1.0 / ply.S13 ** 2
    pieces: list[tuple[tuple[int, bool], dict, dict]] = [
        ((0, True), {}, {0: 1.0 / ply.Xt}),                                  # fiber_t
        ((1, True), {1: ply.g / ply.Yt ** 2, 3: ply.k23 * shear, 5: shear},  # matrix_t
         {1: (1.0 - ply.g) / ply.Yt}),
        ((2, True), {2: 1.0 / ply.Zt ** 2, 3: inter, 4: inter13}, {}),       # delamination
        ((2, False), {3: inter, 4: inter13}, {}),
    ]
    closed = np.minimum.reduce([
        _piece_load_factor(prestress, stress, cond, quad, lin)
        for cond, quad, lin in pieces])
    return larc.larc04_load_factors(prestress, stress, ply, closed,
                                    minimum_only=minimum_only)


def _evaluate_failure_by_material(
        stress_local: np.ndarray, porosity: np.ndarray, elements: np.ndarray,
        groups: list[tuple[MaterialProperties, object]], void_shape_radii: tuple | None,
        criterion: str, mode_fields: dict[str, np.ndarray] | None,
        porosity_degradation: PorosityDegradation,
        strength_degradation: StrengthDegradation = _DEFAULT_STRENGTH_DEGRADATION,
        strength_Vp: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """:func:`evaluate_failure` of a hybrid stack: each material's elements
    with its own strengths, merged. The mode breakdown is the one of the
    material that holds the overall maximum."""
    per_elem_fi = np.zeros(stress_local.shape[0], dtype=float)
    best: tuple[float, dict[str, float]] | None = None
    for mat, voids in groups:
        fields: dict[str, np.ndarray] | None = {} if mode_fields is not None else None
        max_fi, fi, modes = evaluate_failure(
            stress_local, porosity, elements, mat, void_shape_radii, criterion,
            voids, fields, porosity_degradation=porosity_degradation,
            strength_degradation=strength_degradation, strength_Vp=strength_Vp)
        per_elem_fi += fi
        if best is None or max_fi > best[0]:
            best = (max_fi, modes)
        if mode_fields is not None and fields:
            for k, v in fields.items():
                mode_fields[k] = mode_fields[k] + v if k in mode_fields else v
    assert best is not None
    return best[0], per_elem_fi, best[1]


def _tsai_wu_coefficients(
        strengths: tuple[float, float, float, float, float, float],
        tsai_wu_F12: float | None,
        interlaminar: ScalarInterlaminar | None = None) -> tuple[float, ...]:
    """Tsai-Wu coefficients ``(F1, F2, F3, F11, F22, F33, F44, F55, F66,
    F12, F13, F23)`` for one element's degraded strengths.

    ``interlaminar`` is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths`: a set ``Z_t`` replaces ``Y_t``
    in the direction-3 terms (``F3``, ``F33``, and through them ``F13`` and
    ``F23``; the compressive allowable stays ``Y_c``), a set ``S_13``
    replaces ``S_12`` in ``F55``. ``None`` slots keep the transversely
    isotropic coefficients exactly.
    """
    Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s = strengths
    Zt_o, S13_o = (None, None) if interlaminar is None else interlaminar
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        F1 = 1.0 / Xt_s - 1.0 / Xc_s
        F2 = 1.0 / Yt_s - 1.0 / Yc_s
        F3 = F2 if Zt_o is None else 1.0 / Zt_o - 1.0 / Yc_s
        F11 = 1.0 / (Xt_s * Xc_s)
        F22 = 1.0 / (Yt_s * Yc_s)
        F33 = F22 if Zt_o is None else 1.0 / (Zt_o * Yc_s)
        F44 = 1.0 / S23_s**2
        F55 = 1.0 / S12_s**2 if S13_o is None else 1.0 / S13_o**2
        F66 = 1.0 / S12_s**2
        # F12, F23 use sqrt of a product. Guard against negative
        # products in case future refactors break the F11/F22/F33 sign.
        F11_F22 = max(F11 * F22, 0.0)
        F22_F33 = max(F22 * F33, 0.0)
        # Issue #145: honour a user-supplied interaction coefficient. It is
        # the normalized F*_12 = F_12 / sqrt(F_11 * F_22) (dimensionless,
        # validated to [-0.5, 0] by MaterialProperties.__post_init__), so it
        # scales with this element's degraded strengths like the default.
        F12_star = -0.5 if tsai_wu_F12 is None else float(tsai_wu_F12)
        F12 = F12_star * np.sqrt(F11_F22)
        F13 = F12 if Zt_o is None else \
            F12_star * np.sqrt(np.maximum(F11 * F33, 0.0))
        F23 = -0.5 * np.sqrt(F22_F33)
    return F1, F2, F3, F11, F22, F33, F44, F55, F66, F12, F13, F23


def evaluate_tsai_wu(s_all: np.ndarray,
                     strengths: tuple[float, float, float, float, float, float],
                     e: int, elem_Vp: float,
                     tsai_wu_F12: float | None = None, *,
                     interlaminar: ScalarInterlaminar | None = None) -> np.ndarray:
    """Tsai-Wu polynomial evaluated for one element's Gauss points.

    The diagonal coefficients ``F1, F2, F11, F22, F33, F44, F55, F66``
    follow directly from the lamina strength allowables. The off-
    diagonal interaction coefficient defaults to::

        F_12 = -0.5 * sqrt(F_11 * F_22)

    which is **Tsai's empirical recommendation** (Tsai & Wu 1971), not
    a first-principles derivation: it produces a closed failure
    envelope that reduces to the von Mises-like ellipse in the
    isotropic limit, but the "true" value varies with the material
    system and ideally comes from biaxial coupon calibration. The
    default may be overridden per-material by setting
    :attr:`MaterialProperties.tsai_wu_F12` to the normalized coefficient
    ``F*_12`` in ``[-0.5, 0]`` (below ``-0.5`` the 3-D envelope opens,
    with ``F_13`` mirroring ``F_12`` and ``F*_23 = -0.5``); the solver then uses
    ``F_12 = F*_12 * sqrt(F_11 * F_22)``, so ``-0.5`` reproduces the
    default.
    ``F_13`` continues to mirror ``F_12``, and ``F_23`` retains the
    analogous Tsai recommendation ``-0.5 * sqrt(F_22 * F_33)``.

    Bit-identical to the historical implementation when
    ``material.tsai_wu_F12 is None``. Returns the per-GP failure index
    array (shape ``(n_gp,)``).

    ``interlaminar`` (keyword-only) is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths`; a set ``Z_t`` takes over the
    direction-3 tensile allowable (``F_3``, ``F_33``, and so ``F_13 =
    F*_12 sqrt(F_11 F_33)`` and ``F_23 = -0.5 sqrt(F_22 F_33)``) and a set
    ``S_13`` the ``tau_13`` allowable (``F_55``). ``None`` (default) keeps
    ``Y_t`` and ``S_12``.

    References
    ----------
    Tsai, S. W. & Wu, E. M. (1971). "A General Theory of Strength for
    Anisotropic Materials." *J. Composite Materials* 5(1), 58-80.
    """
    (F1, F2, F3, F11, F22, F33, F44, F55, F66,
     F12, F13, F23) = _tsai_wu_coefficients(strengths, tsai_wu_F12, interlaminar)

    # Vectorize across all Gauss points of this element (#41).
    fi_per_gp = (
        F1 * s_all[:, 0] + F2 * s_all[:, 1] + F3 * s_all[:, 2]
        + F11 * s_all[:, 0]**2 + F22 * s_all[:, 1]**2 + F33 * s_all[:, 2]**2
        + F44 * s_all[:, 3]**2 + F55 * s_all[:, 4]**2 + F66 * s_all[:, 5]**2
        + 2 * F12 * s_all[:, 0] * s_all[:, 1]
        + 2 * F13 * s_all[:, 0] * s_all[:, 2]
        + 2 * F23 * s_all[:, 1] * s_all[:, 2]
    )
    if not np.all(np.isfinite(fi_per_gp)):
        bad_g = int(np.argmax(~np.isfinite(fi_per_gp)))
        raise ValueError(
            f"Tsai-Wu failure index is non-finite at element {e}, "
            f"Gauss point {bad_g} (Vp={elem_Vp:.4f}, "
            f"stress={s_all[bad_g].tolist()}). This usually indicates "
            f"a degenerate stiffness or strength matrix; refine the "
            f"mesh or check input bounds."
        )
    return fi_per_gp

def evaluate_hashin(s_all: np.ndarray,
                    strengths: tuple[float, float, float, float, float, float],
                    *, interlaminar: Interlaminar | None = None
                    ) -> dict[str, np.ndarray]:
    """Hashin failure indices for unidirectional plies, plus delamination.

    The four in-plane modes are the Hashin (1980) 2D criterion with
    separate fiber/matrix tension/compression modes, evaluated per Gauss
    point on ``(σ_11, σ_22, τ_12)``:

        Hashin, Z. (1980). "Failure Criteria for Unidirectional Fiber
        Composites." J. Appl. Mech. 47(2), 329-334.

    Because that form ignores ``σ_33``, ``τ_13`` and ``τ_23``, it is blind
    to the interlaminar stresses that govern e.g. the ILSS short-beam
    test. A fifth ``delamination`` mode adds the Brewer & Lagace quadratic
    delamination-initiation criterion, with the through-thickness tensile
    strength taken as ``Y_t`` (transverse isotropy) and both out-of-plane
    shears against the interlaminar shear strength ``S_23``::

        delamination = (<σ_33>/Y_t)^2 + (τ_13^2 + τ_23^2) / S_23^2

    where ``<σ_33> = max(σ_33, 0)`` (through-thickness compression does not
    open a delamination):

        Brewer, J. C. & Lagace, P. A. (1988). "Quadratic Stress Criterion
        for Initiation of Delamination." J. Compos. Mater. 22(12),
        1141-1155.

    ``max_fi`` is the maximum over the five modes. The ``shear`` slot
    returns the in-plane ``(τ_12 / S_12)^2`` contribution for completeness
    and is not itself a mode.

    Returns a dict of per-GP arrays: ``{'max_fi', 'fiber_t', 'fiber_c',
    'matrix_t', 'matrix_c', 'shear', 'delamination'}``.

    ``interlaminar`` (keyword-only) is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths`. A set ``Z_t`` replaces ``Y_t``
    and a set ``S_13`` replaces ``S_23`` for ``τ_13`` in the delamination
    mode, which becomes
    ``(<σ_33>/Z_t)^2 + (τ_13/S_13)^2 + (τ_23/S_23)^2``. ``None`` (default)
    is the form above, unchanged.

    Notes
    -----
    "Hashin" is a family of criteria rather than a single canonical form.
    Commercial codes (ANSYS, Abaqus's user-material variants, LS-DYNA's
    ``MAT_LAMINATED_COMPOSITE_FABRIC``, etc.) ship slightly different
    variants of the matrix-compression mode in particular. The two most
    common deviations from the 1980 paper are:

    1. **Matrix-compression denominator.** The 1980 paper uses
       ``(2·S_23)^2`` together with the ``((Y_c / (2·S_23))^2 - 1) ·
       (σ_22 / Y_c)`` cross term; some codes substitute plain ``S_23``,
       others reformulate the denominator entirely (e.g. ``(2·S_23)^2 -
       (S_23 - Y_c)^2`` style expressions).
    2. **Shear strength in the matrix-compression term.** The 1980 paper
       uses ``S_12`` (in-plane shear) in the ``(τ_12 / S_12)^2``
       contribution to matrix compression; some commercial implementations
       swap this for ``S_23`` (through-thickness shear), which changes
       predictions for transversely-loaded plies.

    The PorosityFE implementation matches the 1980 paper exactly:
    matrix-compression uses ``(2·S_23)^2`` as the normal-stress denominator
    and ``S_12`` in the shear term. Users comparing PorosityFE indices
    against an external Hashin reference (commercial solver, textbook,
    or another open-source code) should verify the variant convention
    on the other side before treating any divergence as a bug.
    """
    Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s = strengths
    Zt_o, S13_o = (None, None) if interlaminar is None else interlaminar
    sigma_11 = s_all[:, 0]
    sigma_22 = s_all[:, 1]
    tau_12 = s_all[:, 5]

    # Fiber tension: σ_11 >= 0
    ft = (sigma_11 / Xt_s) ** 2 + (tau_12 / S12_s) ** 2
    ft = np.where(sigma_11 >= 0.0, ft, 0.0)

    # Fiber compression: σ_11 < 0
    fc = (sigma_11 / Xc_s) ** 2
    fc = np.where(sigma_11 < 0.0, fc, 0.0)

    # Matrix tension: σ_22 >= 0
    mt = (sigma_22 / Yt_s) ** 2 + (tau_12 / S12_s) ** 2
    mt = np.where(sigma_22 >= 0.0, mt, 0.0)

    # Matrix compression: σ_22 < 0
    mc_term = ((Yc_s / (2.0 * S23_s)) ** 2 - 1.0) * (sigma_22 / Yc_s)
    mc = (sigma_22 / (2.0 * S23_s)) ** 2 + mc_term + (tau_12 / S12_s) ** 2
    mc = np.where(sigma_22 < 0.0, mc, 0.0)

    shear = (tau_12 / S12_s) ** 2

    # Delamination initiation (Brewer & Lagace 1988)
    sigma_33_t = np.maximum(s_all[:, 2], 0.0)
    Zt_s = Yt_s if Zt_o is None else Zt_o
    if S13_o is None:
        delam = (sigma_33_t / Zt_s) ** 2 + (s_all[:, 4] ** 2 + s_all[:, 3] ** 2) / S23_s ** 2
    else:
        delam = ((sigma_33_t / Zt_s) ** 2 + (s_all[:, 4] / S13_o) ** 2
                 + (s_all[:, 3] / S23_s) ** 2)

    max_fi = np.maximum.reduce([ft, fc, mt, mc, delam])
    return {
        'max_fi': max_fi,
        'fiber_t': ft,
        'fiber_c': fc,
        'matrix_t': mt,
        'matrix_c': mc,
        'shear': shear,
        'delamination': delam,
    }

def evaluate_max_stress(s_all: np.ndarray,
                        strengths: tuple[float, float, float, float, float, float],
                        *, interlaminar: Interlaminar | None = None
                        ) -> dict[str, np.ndarray]:
    """Maximum-stress failure indices.

    ``FI_i = |σ_i| / X_i_allowable`` per component (signed split for
    normals: tensile vs compressive allowable). The reported ``max_fi``
    is the maximum across all five mode/component buckets. Returns the
    same per-GP dict shape as :func:`evaluate_hashin`; unused entries
    are zeroed (rather than NaN) since each mode is well-defined for
    max-stress. ``delamination`` is always zero: max-stress already checks
    ``σ_33`` in the matrix buckets and ``τ_13`` / ``τ_23`` in ``shear``.

    ``interlaminar`` (keyword-only) is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths`: a set ``Z_t`` is the allowable
    of ``σ_33`` in tension (instead of ``Y_t``), a set ``S_13`` that of
    ``τ_13`` (instead of ``S_12``). ``None`` (default) keeps both.
    """
    Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s = strengths
    Zt_o, S13_o = (None, None) if interlaminar is None else interlaminar
    Zt_s = Yt_s if Zt_o is None else Zt_o
    S13_s = S12_s if S13_o is None else S13_o
    sigma_11 = s_all[:, 0]
    sigma_22 = s_all[:, 1]
    sigma_33 = s_all[:, 2]
    tau_23 = s_all[:, 3]
    tau_13 = s_all[:, 4]
    tau_12 = s_all[:, 5]

    ft = np.where(sigma_11 >= 0.0, sigma_11 / Xt_s, 0.0)
    fc = np.where(sigma_11 < 0.0, -sigma_11 / Xc_s, 0.0)
    # Matrix uses worst of σ_22 and σ_33 (transverse normals share the
    # same in-plane transverse strength, unless Z_t is set).
    mt_22 = np.where(sigma_22 >= 0.0, sigma_22 / Yt_s, 0.0)
    mt_33 = np.where(sigma_33 >= 0.0, sigma_33 / Zt_s, 0.0)
    mt = np.maximum(mt_22, mt_33)
    mc_22 = np.where(sigma_22 < 0.0, -sigma_22 / Yc_s, 0.0)
    mc_33 = np.where(sigma_33 < 0.0, -sigma_33 / Yc_s, 0.0)
    mc = np.maximum(mc_22, mc_33)
    # Shear: worst of all three engineering shear components against the
    # appropriate allowable (S_23 for the 23 plane, S_12 for 12, and S_12
    # or a set S_13 for 13).
    shear = np.maximum.reduce([
        np.abs(tau_12) / S12_s,
        np.abs(tau_13) / S13_s,
        np.abs(tau_23) / S23_s,
    ])

    max_fi = np.maximum.reduce([ft, fc, mt, mc, shear])
    return {
        'max_fi': max_fi,
        'fiber_t': ft,
        'fiber_c': fc,
        'matrix_t': mt,
        'matrix_c': mc,
        'shear': shear,
        'delamination': np.zeros_like(max_fi),
    }


def _positive_root(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Smallest positive ``lam`` with ``A lam**2 + B lam = 1``, else ``inf``.

    Written as ``2 / (B + sqrt(B**2 + 4A))`` (the rationalized root), which
    is stable when ``A`` is tiny and reduces to ``1/B`` for ``A = 0``.
    """
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        denom = B + np.sqrt(B * B + 4.0 * A)
        return np.where(denom > 0.0, 2.0 / denom, np.inf)


def _point_load_factors(s_all: np.ndarray,
                        strengths: tuple[float, float, float, float, float, float],
                        criterion: str,
                        tsai_wu_F12: float | None,
                        interlaminar: Interlaminar | None = None) -> np.ndarray:
    """Per-Gauss-point load factor at which ``criterion`` reaches 1.

    ``interlaminar`` is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths`, used as in the criteria.
    """
    s0, s1, s2, s3, s4, s5 = (s_all[:, k] for k in range(6))
    Zt_o, S13_o = (None, None) if interlaminar is None else interlaminar
    if criterion == 'tsai_wu':
        (F1, F2, F3, F11, F22, F33, F44, F55, F66,
         F12, F13, F23) = _tsai_wu_coefficients(
            strengths, tsai_wu_F12, cast('ScalarInterlaminar | None', interlaminar))
        B = F1 * s0 + F2 * s1 + F3 * s2
        A = (F11 * s0**2 + F22 * s1**2 + F33 * s2**2
             + F44 * s3**2 + F55 * s4**2 + F66 * s5**2
             + 2 * F12 * s0 * s1 + 2 * F13 * s0 * s2 + 2 * F23 * s1 * s2)
        return _positive_root(A, B)
    if criterion == 'hashin':
        Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s = strengths
        zero = np.zeros_like(s0)
        shear = (s5 / S12_s) ** 2
        # Each mode's active branch depends only on stress signs, which a
        # positive load factor preserves.
        modes = [
            np.where(s0 >= 0.0, _positive_root((s0 / Xt_s) ** 2 + shear, zero), np.inf),
            np.where(s0 < 0.0, _positive_root((s0 / Xc_s) ** 2, zero), np.inf),
            np.where(s1 >= 0.0, _positive_root((s1 / Yt_s) ** 2 + shear, zero), np.inf),
            np.where(s1 < 0.0, _positive_root(
                (s1 / (2.0 * S23_s)) ** 2 + shear,
                ((Yc_s / (2.0 * S23_s)) ** 2 - 1.0) * (s1 / Yc_s)), np.inf),
            _positive_root(
                (np.maximum(s2, 0.0) / (Yt_s if Zt_o is None else Zt_o)) ** 2
                + ((s4 ** 2 + s3 ** 2) / S23_s ** 2 if S13_o is None
                   else (s4 / S13_o) ** 2 + (s3 / S23_s) ** 2), zero),
        ]
        return np.minimum.reduce(modes)
    fi = evaluate_max_stress(
        s_all, strengths,
        **({} if interlaminar is None else {'interlaminar': interlaminar}))['max_fi']
    with np.errstate(divide='ignore'):
        return np.where(fi > 0.0, 1.0 / fi, np.inf)


def _positive_root_offset(A: np.ndarray, B: np.ndarray,
                          c: np.ndarray | float) -> np.ndarray:
    """Smallest positive ``lam`` with ``A lam**2 + B lam = c`` (``c > 0``), else ``inf``.

    The rationalized root ``2 c / (B + sqrt(B**2 + 4 A c))``, stable for
    tiny ``A``; :func:`_positive_root` is the case ``c = 1``. With
    ``c > 0`` it is the smallest positive root for either sign of ``A``,
    and ``inf`` when there is none (negative discriminant, or ``A <= 0``
    with ``B <= 0``).
    """
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        disc = B * B + 4.0 * A * c
        denom = B + np.sqrt(np.maximum(disc, 0.0))
        return np.where((disc >= 0.0) & (denom > 0.0), 2.0 * c / denom, np.inf)


def _tsai_wu_forms(sa: np.ndarray, sb: np.ndarray, co: tuple
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Linear form ``F . sa`` and bilinear form ``sa^T F sb`` of Tsai-Wu.

    ``sa``, ``sb`` are ``(..., 6)``; the coefficients in ``co`` (the
    :func:`_tsai_wu_coefficients` tuple) are scalars or arrays that
    broadcast against ``sa[..., 0]``.
    """
    F1, F2, F3, F11, F22, F33, F44, F55, F66, F12, F13, F23 = co
    a = [sa[..., k] for k in range(6)]
    b = [sb[..., k] for k in range(6)]
    lin = F1 * a[0] + F2 * a[1] + F3 * a[2]
    bil = (F11 * a[0] * b[0] + F22 * a[1] * b[1] + F33 * a[2] * b[2]
           + F44 * a[3] * b[3] + F55 * a[4] * b[4] + F66 * a[5] * b[5]
           + F12 * (a[0] * b[1] + a[1] * b[0])
           + F13 * (a[0] * b[2] + a[2] * b[0])
           + F23 * (a[1] * b[2] + a[2] * b[1]))
    return lin, bil


def _piece_load_factor(s_th: np.ndarray, s_m: np.ndarray,
                       cond: tuple[int, bool] | None,
                       quad: dict, lin: dict) -> np.ndarray:
    """First ``lam >= 0`` at which one branch of a failure mode reaches 1.

    The branch value is ``sum_k quad[k] s_k**2 + sum_k lin[k] s_k`` at
    ``s = s_th + lam s_m``, convex in ``lam`` (every ``quad[k] >= 0``), and
    the branch is active only while its sign condition ``cond = (k,
    tensile)`` holds (``s_k >= 0`` when ``tensile``, ``s_k < 0``
    otherwise; ``None`` means always), i.e. on an interval
    ``[lo, hi]`` of ``lam``. If the branch is already at 1 at ``lo`` (the
    pre-stress alone, or a mode that switches on with a jump at a sign
    change) the answer is ``lo``; otherwise it is the root of the
    quadratic beyond ``lo`` if that lies in the interval, else ``inf``.
    """
    shape = s_th.shape[:-1]
    lo = np.zeros(shape)
    hi = np.full(shape, np.inf)
    empty = np.zeros(shape, dtype=bool)
    if cond is not None:
        k, tensile = cond
        a, b = s_th[..., k], s_m[..., k]
        with np.errstate(divide='ignore', invalid='ignore'):
            cross = -a / b                       # lam where s_k changes sign
        if tensile:   # a + b lam >= 0
            lo = np.where(b > 0.0, np.maximum(cross, 0.0), lo)
            hi = np.where(b < 0.0, cross, hi)
            empty = ((b < 0.0) & (cross < 0.0)) | ((b == 0.0) & (a < 0.0))
        else:         # a + b lam < 0
            lo = np.where(b < 0.0, np.maximum(cross, 0.0), lo)
            hi = np.where(b > 0.0, cross, hi)
            empty = ((b > 0.0) & (cross <= 0.0)) | ((b == 0.0) & (a >= 0.0))
        lo = np.where(empty, 0.0, lo)
    s0 = s_th + lo[..., None] * s_m
    q0 = np.zeros(shape)
    A = np.zeros(shape)
    Bp = np.zeros(shape)
    for k, w in quad.items():
        q0 = q0 + w * s0[..., k] ** 2
        A = A + w * s_m[..., k] ** 2
        Bp = Bp + 2.0 * w * s0[..., k] * s_m[..., k]
    for k, w in lin.items():
        q0 = q0 + w * s0[..., k]
        Bp = Bp + w * s_m[..., k]
    lam = lo + _positive_root_offset(A, Bp, 1.0 - q0)
    lam = np.where(lam <= hi, lam, np.inf)
    lam = np.where(q0 >= 1.0, lo, lam)
    return np.where(empty, np.inf, lam)


def _point_load_factors_prestressed(
        s_th: np.ndarray, s_m: np.ndarray, strengths: tuple,
        criterion: str, tsai_wu_F12: float | None,
        tsai_wu_coefficients: tuple | None = None,
        interlaminar: Interlaminar | None = None) -> np.ndarray:
    """Load factor on ``s_m`` with a fixed pre-stress ``s_th``.

    Smallest ``lam >= 0`` at which ``criterion`` evaluated on
    ``s_th + lam * s_m`` reaches 1: ``0`` where ``s_th`` alone has reached
    it, ``inf`` where it is never reached. ``s_th`` and ``s_m`` are
    ``(..., 6)`` ply-local stresses; ``strengths`` is the
    :func:`degraded_strengths` tuple (scalars, or arrays broadcasting
    against ``s_th[..., 0]``). ``tsai_wu_coefficients`` may pass the
    matching :func:`_tsai_wu_coefficients` tuple precomputed.

    - Tsai-Wu: ``FI = F.s + s^T F s`` gives
      ``A lam^2 + B lam = 1 - FI_th`` with ``A = s_m^T F s_m`` and
      ``B = F.s_m + 2 s_th^T F s_m``.
    - Max-stress: each component ``s_th,i + lam s_m,i`` meets the
      allowable on the side it moves towards (linear, with offset).
    - Hashin: a pre-stress can change a stress sign as ``lam`` grows, so
      each mode branch (fiber and matrix, tension and compression, and the
      two branches of ``<sigma_33>`` in delamination) is solved on the
      interval of ``lam`` where its sign condition holds, including onset
      at a sign switch with the branch already at 1.

    ``interlaminar`` is the optional ``(Z_t, S_13)`` pair of
    :func:`degraded_interlaminar_strengths` (scalars or arrays like
    ``strengths``), used as in the criteria; for Tsai-Wu it is ignored when
    ``tsai_wu_coefficients`` is given.
    """
    Zt_o, S13_o = (None, None) if interlaminar is None else interlaminar
    if criterion == 'tsai_wu':
        # Computed here only for scalar strengths; the vectorized caller
        # passes the coefficients precomputed per porosity level.
        co = tsai_wu_coefficients if tsai_wu_coefficients is not None \
            else _tsai_wu_coefficients(strengths, tsai_wu_F12,
                                       cast('ScalarInterlaminar | None', interlaminar))
        lin_th, quad_th = _tsai_wu_forms(s_th, s_th, co)
        lin_m, A = _tsai_wu_forms(s_m, s_m, co)
        _, cross = _tsai_wu_forms(s_th, s_m, co)
        c = 1.0 - (lin_th + quad_th)
        lam = _positive_root_offset(A, lin_m + 2.0 * cross, c)
        return np.where(c <= 0.0, 0.0, lam)

    Xt_s, Xc_s, Yt_s, Yc_s, S12_s, S23_s = strengths
    Zt_s = Yt_s if Zt_o is None else Zt_o
    if criterion == 'max_stress':
        S13_s = S12_s if S13_o is None else S13_o
        # (component, tensile allowable, compressive allowable)
        bounds = ((0, Xt_s, Xc_s), (1, Yt_s, Yc_s), (2, Zt_s, Yc_s),
                  (3, S23_s, S23_s), (4, S13_s, S13_s), (5, S12_s, S12_s))
        lam = np.full(s_th.shape[:-1], np.inf)
        for k, upper, lower in bounds:
            a, b = s_th[..., k], s_m[..., k]
            with np.errstate(divide='ignore', invalid='ignore'):
                lam_k = np.where(b > 0.0, (upper - a) / b,
                                 np.where(b < 0.0, (-lower - a) / b, np.inf))
            lam_k = np.where((a >= upper) | (a <= -lower), 0.0, lam_k)
            lam = np.minimum(lam, lam_k)
        return lam

    if criterion != 'hashin':
        raise ValueError(
            f"Unknown failure criterion {criterion!r}. "
            f"Use one of {list(SUPPORTED_FAILURE_CRITERIA)}.")
    shear12 = 1.0 / S12_s ** 2
    inter = 1.0 / S23_s ** 2
    inter13 = inter if S13_o is None else 1.0 / S13_o ** 2
    pieces: list[tuple[tuple[int, bool], dict, dict]] = [
        ((0, True), {0: 1.0 / Xt_s ** 2, 5: shear12}, {}),            # fiber_t
        ((0, False), {0: 1.0 / Xc_s ** 2}, {}),                       # fiber_c
        ((1, True), {1: 1.0 / Yt_s ** 2, 5: shear12}, {}),            # matrix_t
        ((1, False), {1: 1.0 / (2.0 * S23_s) ** 2, 5: shear12},       # matrix_c
         {1: ((Yc_s / (2.0 * S23_s)) ** 2 - 1.0) / Yc_s}),
        ((2, True), {2: 1.0 / Zt_s ** 2, 3: inter, 4: inter13}, {}),  # delam, s33 >= 0
        ((2, False), {3: inter, 4: inter13}, {}),                     # delam, s33 < 0
    ]
    return np.minimum.reduce([
        _piece_load_factor(s_th, s_m, cond, quad, lin)
        for cond, quad, lin in pieces])


def _element_load_factors(stress_local: np.ndarray, porosity: np.ndarray,
                          elements: np.ndarray, material: MaterialProperties | PlyStack,
                          void_shape_radii: tuple | None,
                          criterion: str = 'tsai_wu',
                          void_elements=None, *,
                          prestress_local: np.ndarray | None = None,
                          porosity_degradation: PorosityDegradation =
                          _DEFAULT_POROSITY_DEGRADATION,
                          element_material_ids: np.ndarray | None = None,
                          strength_degradation: StrengthDegradation =
                          _DEFAULT_STRENGTH_DEGRADATION,
                          minimum_only: bool = False,
                          strength_Vp: np.ndarray | None = None,
                          ) -> np.ndarray:
    """Per-element first-failure load factor ``(n_elem,)``, ``inf`` where skipped.

    See :func:`first_ply_failure_load_factor`, which returns the minimum.
    ``minimum_only`` lets a criterion solved numerically (LaRC04) stop once
    the smallest entry and its element are known: every other entry is then
    an upper bound of that element's own load factor. The closed-form
    criteria ignore it.
    """
    if criterion not in SUPPORTED_FAILURE_CRITERIA:
        raise ValueError(
            f"Unknown failure criterion {criterion!r}. "
            f"Use one of {list(SUPPORTED_FAILURE_CRITERIA)}."
        )
    _check_porosity_degradation(porosity_degradation)
    _check_strength_degradation(strength_degradation)
    groups = _material_groups(material, stress_local.shape[0], element_material_ids,
                              void_elements)
    if groups is not None:
        if len(groups) > 1:
            return np.minimum.reduce([
                _element_load_factors(
                    stress_local, porosity, elements, mat, void_shape_radii,
                    criterion, voids, prestress_local=prestress_local,
                    porosity_degradation=porosity_degradation,
                    strength_degradation=strength_degradation,
                    minimum_only=minimum_only, strength_Vp=strength_Vp)
                for mat, voids in groups])
        material = groups[0][0]
    assert isinstance(material, MaterialProperties)
    elem_Vp_all, skip = _element_porosity_and_skip(porosity, elements, void_elements)
    elem_Vp_all = _strength_Vp(elem_Vp_all, strength_Vp)
    lam_e = np.full(stress_local.shape[0], np.inf)
    active = np.flatnonzero(~skip)
    if criterion == 'larc04':
        if not active.size:
            return lam_e
        n_gp = stress_local.shape[1]
        ply = _larc04_point_ply(material, void_shape_radii, elem_Vp_all[active], n_gp,
                                porosity_degradation, strength_degradation)
        load = np.asarray(stress_local, dtype=float)[active].reshape(-1, 6)
        if prestress_local is None:
            pre = np.zeros_like(load)
        else:
            fixed = np.asarray(prestress_local, dtype=float)
            if fixed.shape != stress_local.shape:
                raise ValueError(
                    f"prestress_local has shape {fixed.shape}, expected "
                    f"{stress_local.shape} (the shape of stress_local).")
            pre = fixed[active].reshape(-1, 6)
        lam_e[active] = _larc04_point_load_factors(
            pre, load, ply, minimum_only=minimum_only).reshape(
            active.size, n_gp).min(axis=1)
        return lam_e
    strengths_by_vp: dict[float, tuple[float, float, float, float, float, float]] = {}

    def strengths_of(vp: float) -> tuple[float, float, float, float, float, float]:
        st = strengths_by_vp.get(vp)
        if st is None:
            st = degraded_strengths(material, void_shape_radii, vp,
                                    porosity_degradation=porosity_degradation,
                                    strength_degradation=strength_degradation)
            strengths_by_vp[vp] = st
        return st

    opted_in = (_has_interlaminar(material) or porosity_degradation == 'directional'
                or strength_degradation == 'empirical')

    def interlaminar_of(vp: float) -> tuple[float | None, float | None]:
        return degraded_interlaminar_strengths(
            material, void_shape_radii, vp,
            porosity_degradation=porosity_degradation, criterion=criterion,
            strength_degradation=strength_degradation)

    if prestress_local is None:
        for e in active:
            vp = float(elem_Vp_all[e])
            lam = _point_load_factors(stress_local[e], strengths_of(vp),
                                      criterion, material.tsai_wu_F12,
                                      interlaminar_of(vp) if opted_in else None)
            lam_e[e] = float(lam.min())
        return lam_e

    prestress_local = np.asarray(prestress_local, dtype=float)
    if prestress_local.shape != stress_local.shape:
        raise ValueError(
            f"prestress_local has shape {prestress_local.shape}, expected "
            f"{stress_local.shape} (the shape of stress_local).")
    if active.size == 0:
        return lam_e
    # Vectorized over the active elements: per-element strengths (and
    # Tsai-Wu coefficients) gathered from the distinct porosity levels.
    vps, inverse = np.unique(elem_Vp_all[active], return_inverse=True)
    inverse = inverse.reshape(-1)
    table = np.array([strengths_of(float(v)) for v in vps])          # (n_vp, 6)
    strengths = tuple(table[inverse, j][:, None] for j in range(6))
    # The optional (Z_t, S_13) per distinct porosity level; a slot the
    # material leaves unset is None at every level.
    inter_rows = [interlaminar_of(float(v)) for v in vps] if opted_in else None
    interlaminar: Interlaminar | None = None
    if inter_rows is not None:
        def column(j: int) -> np.ndarray | None:
            if inter_rows[0][j] is None:
                return None
            return np.array([r[j] for r in inter_rows], dtype=float)[inverse][:, None]
        interlaminar = (column(0), column(1))
    co = None
    if criterion == 'tsai_wu':
        co_table = np.array([
            _tsai_wu_coefficients(tuple(row), material.tsai_wu_F12,
                                  None if inter_rows is None else inter_rows[i])
            for i, row in enumerate(table)])                         # (n_vp, 12)
        co = tuple(co_table[inverse, j][:, None] for j in range(co_table.shape[1]))
    lam = _point_load_factors_prestressed(
        prestress_local[active], stress_local[active], strengths, criterion,
        material.tsai_wu_F12, tsai_wu_coefficients=co,
        interlaminar=interlaminar)
    lam_e[active] = lam.min(axis=1)
    return lam_e


def first_ply_failure_load_factor(stress_local: np.ndarray, porosity: np.ndarray,
                                  elements: np.ndarray,
                                  material: MaterialProperties | PlyStack,
                                  void_shape_radii: tuple | None,
                                  criterion: str = 'tsai_wu',
                                  void_elements=None, *,
                                  prestress_local: np.ndarray | None = None,
                                  porosity_degradation: PorosityDegradation =
                                  _DEFAULT_POROSITY_DEGRADATION,
                                  element_material_ids: np.ndarray | None = None,
                                  strength_degradation: StrengthDegradation =
                                  _DEFAULT_STRENGTH_DEGRADATION,
                                  strength_Vp: np.ndarray | None = None,
                                  ) -> float:
    """Load multiplier at which ``criterion`` first reaches 1 anywhere.

    The analysis is linear, so every stress scales with the applied load
    factor ``lam``. Per Gauss point the failure index is then a polynomial
    in ``lam`` (degree 1 for max-stress, degree 2 for Tsai-Wu and the
    Hashin modes), and the returned value is the smallest positive ``lam``
    at which any point of any non-void element reaches an index of 1 (the
    same elements :func:`evaluate_failure` checks). The margin of safety
    is ``lam - 1``. Returns ``inf`` if no point is stressed.

    Parameters
    ----------
    stress_local : np.ndarray
        ``(n_elem, n_gp, 6)`` ply-local stress that ``lam`` scales.
    porosity, elements, material, void_shape_radii, criterion, void_elements
        As for :func:`evaluate_failure`.
    prestress_local : np.ndarray, optional
        Keyword-only ``(n_elem, n_gp, 6)`` ply-local stress held fixed
        while ``lam`` scales ``stress_local``, e.g. a thermal residual
        stress: the criterion is evaluated on
        ``prestress_local + lam * stress_local``, and the result is ``0``
        where the pre-stress alone has reached it. Tsai-Wu gains the
        pre-stress terms in closed form, max-stress becomes linear with an
        offset, and Hashin is solved branch by branch, because a
        pre-stress lets a stress change sign (and a mode switch on) as
        ``lam`` grows. ``None`` (default) is the unchanged path.
    porosity_degradation : {'long_voids', 'diluted', 'isotropic', 'directional'}
        Keyword-only, as for :func:`evaluate_failure`; pass the value the
        solve used.
    element_material_ids : np.ndarray, optional
        Keyword-only, as for :func:`evaluate_failure` (required with a
        :class:`~porosity_fe.PlyStack`).
    strength_degradation : {'empirical', 'stiffness'}
        Keyword-only, as for :func:`evaluate_failure`; pass the value the
        solve used.
    strength_Vp : np.ndarray, optional
        Keyword-only, as for :func:`evaluate_failure`.
    """
    lam_e = _element_load_factors(
        stress_local, porosity, elements, material, void_shape_radii,
        criterion, void_elements, prestress_local=prestress_local,
        porosity_degradation=porosity_degradation,
        element_material_ids=element_material_ids,
        strength_degradation=strength_degradation, minimum_only=True,
        strength_Vp=strength_Vp)
    return float(lam_e.min()) if lam_e.size else float('inf')
