"""Post-processing of a solved FE displacement field.

Gauss-point stress and strain recovery in the global and ply frames, nodal
reactions and the effective modulus, and the failure metrics
:class:`~porosity_fe.fe.results.FieldResults` reports (failure indices,
first-ply-failure load factors, residual and interior values). Split out of
``fe/solver.py`` (IMPROVEMENT_PLAN 5.1); :class:`FESolver
<porosity_fe.fe.solver.FESolver>` keeps ``_rotate_to_local`` and
``_reactions_and_modulus`` as thin wrappers.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import scipy.sparse

from .._types import _DEFAULT_STRENGTH_POROSITY, PorosityDegradation, StrengthDegradation
from ..homogenization import _DEFAULT_POROSITY_DEGRADATION
from ..materials import MaterialProperties
from ..mesh import CompositeMesh
from ..ply_stack import PlyStack
from ..transforms import strain_transformation_3d, stress_transformation_3d
from . import failure
from ._load_cases import _FLEXURE_PROCEDURE, _FRACTURE_TESTS
from .assembler import _MESH_TIES, BoundaryHandler, GlobalAssembler, Ties, _fold_tied, _mesh_ties
from .batch import ElementBatch
from .flexure import flexural_modulus

logger = logging.getLogger("porosity_fe_analysis")


def rotate_to_local(ply_angles: np.ndarray, field_global: np.ndarray, *,
                    strain: bool = False) -> np.ndarray:
    """Rotate a ``(n_elem, n_gp, 6)`` global field into the ply axes.

    ``ply_angles`` holds each element's ply angle in degrees. One matrix
    per distinct ply angle. Stress uses ``T_sigma``; engineering strain
    (``strain=True``, with ``gamma_ij = 2 eps_ij`` in slots 3-5) uses
    ``T_epsilon``: ``T_sigma`` applied to engineering strain leaves the
    shear components off by 2x.
    """
    transform = strain_transformation_3d if strain else stress_transformation_3d
    angles, angle_idx = np.unique(
        np.asarray(ply_angles, dtype=float), return_inverse=True)
    T = np.stack([transform(np.radians(a), axis='z')
                  for a in angles])[angle_idx]
    return np.einsum('eij,egj->egi', T, field_global)


def recover_stresses(
    batch: ElementBatch, mesh: CompositeMesh, u: np.ndarray, *,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Element stresses and strains in the global and local frames.

    Evaluates stress/strain at the 8 Gauss points of every element from
    the displacement field ``u``, reusing the ``B`` and ``C`` arrays the
    assembler already computed (``batch``), and rotates each into the
    ply-local frame (stress via ``T_sigma``, engineering strain via
    ``T_epsilon``; :func:`rotate_to_local`).

    Returns
    -------
    (stress_global, stress_local, strain_global, strain_local) :
        tuple of np.ndarray
        Each shape ``(n_elem, n_gp, 6)`` in Voigt order
        ``[11, 22, 33, 23, 13, 12]``.
    """
    strain_global = batch.strains(u)
    stress_global = batch.stresses(strain_global)
    if verbose:
        logger.info("  Post-processed %d elements", mesh.n_elements)

    stress_local = rotate_to_local(mesh.ply_angles, stress_global)
    strain_local = rotate_to_local(mesh.ply_angles, strain_global, strain=True)
    return stress_global, stress_local, strain_global, strain_local


def reactions_and_modulus(
    loading: str, K: scipy.sparse.spmatrix, u: np.ndarray,
    F: np.ndarray, applied_strain: float, constrained: dict[int, float],
    *, applied_load: float, mesh: CompositeMesh, assembler: GlobalAssembler,
    bc_handler: BoundaryHandler, ties: Ties | None | object = _MESH_TIES,
) -> tuple[np.ndarray, float | None]:
    """Nodal reactions and the effective modulus.

    Reactions are ``K u - F`` at the constrained DOFs (including any
    load applied there, which the support carries) and exactly zero at
    the free DOFs, where ``K u - F`` is only the solver residual. On a
    delaminated mesh the residual of each tied duplicate (the force its
    tie carries) is first folded onto its original node, so a supported
    original reports the reaction of the whole bonded node and the
    duplicates none. ``ties`` are those of the solve (by default the
    mesh's bonded ties; a pair in crack-face contact adds a normal tie, whose
    force is folded the same way).

    For the displacement-controlled modes only the prescribed boundary
    moves work through the reactions, so ``u^T K u = sum(R_i u_i)`` is
    twice the strain energy ``0.5 M strain^2 V``, giving ``M``: axial
    ``E_x = P / (A strain)`` for compression/tension, ``G_xy`` for the
    homogeneous pure-shear BCs. For the flexure modes it is the
    shear-corrected flexural modulus from the mid-span deflection under
    ``applied_load`` (:func:`~porosity_fe.fe.flexure.flexural_modulus`);
    ``None`` for ILSS, whose short span makes the deflection about half
    shear (see :attr:`FieldResults.effective_modulus`), and for the
    fracture tests ('dcb', 'enf', 'mmb'), which report the load-point
    compliance instead (:attr:`FieldResults.load_point_compliance`).
    """
    Ku = K @ u
    tie_set = _mesh_ties(mesh) if ties is _MESH_TIES else ties
    assert tie_set is None or isinstance(tie_set, tuple)
    residual = _fold_tied(Ku - F, tie_set)
    is_fixed = np.zeros(residual.size, dtype=bool)
    is_fixed[np.fromiter(constrained.keys(), dtype=np.intp,
                         count=len(constrained))] = True
    if logger.isEnabledFor(logging.DEBUG) and not is_fixed.all():
        logger.debug(
            "Equilibrium residual at free DOFs: max|K u - F| = %.3e",
            float(np.abs(residual[~is_fixed]).max()))
    residual[~is_fixed] = 0.0
    reactions = residual.reshape(-1, 3)
    if loading in _FLEXURE_PROCEDURE:
        return reactions, flexural_modulus(
            mesh, assembler.element_batch(), u, applied_load,
            bc_handler.flexure_geometry(), _FLEXURE_PROCEDURE[loading])
    if loading == 'ilss' or loading in _FRACTURE_TESTS or applied_strain == 0.0:
        return reactions, None
    volume = mesh.L_x * mesh.L_y * mesh.L_z
    modulus = float(u @ Ku) / (applied_strain ** 2 * volume)
    return reactions, modulus


@dataclass(frozen=True)
class FailureMetrics:
    """Failure outputs of one solve (see :class:`FieldResults`)."""

    max_fi: float
    per_element_fi: np.ndarray
    mode_indices: dict[str, float]
    load_factor: float
    residual_max_fi: float | None
    interior_max_fi: float | None
    interior_load_factor: float | None
    mode_maxima: dict[str, float] | None = None
    per_element_mode_fi: dict[str, np.ndarray] | None = None


#: Where the solves of a study put their extrapolation notes
#: (:func:`collect_strength_extrapolation`); ``None``: each solve logs its own.
_EXTRAPOLATION_SINK: contextvars.ContextVar[list[tuple[int, int, float]] | None] = \
    contextvars.ContextVar('_EXTRAPOLATION_SINK', default=None)


@contextlib.contextmanager
def collect_strength_extrapolation() -> Iterator[list[tuple[int, int, float]]]:
    """Collect the extrapolation notes of the ``'empirical'`` solves in the
    block instead of logging one per solve, so that a study of many solves
    reports them once (:func:`log_strength_extrapolation`). Yields the list
    of ``(n_beyond, n_elements, vp_max)``, one entry per solve that read
    the empirical law beyond its calibration."""
    seen: list[tuple[int, int, float]] = []
    token = _EXTRAPOLATION_SINK.set(seen)
    try:
        yield seen
    finally:
        _EXTRAPOLATION_SINK.reset(token)


def log_strength_extrapolation(seen: list[tuple[int, int, float]], n_solves: int,
                               what: str = "solves") -> None:
    """Log once what :func:`collect_strength_extrapolation` collected over
    the ``n_solves`` solves of a study (nothing when no solve extrapolated)."""
    if seen:
        logger.warning(
            "strength_degradation='empirical': %d of %d %s have elements with a "
            "void content above the calibration bound of the empirical law "
            "(Vp <= %g), up to %.4g. Their strengths are extrapolated.",
            len(seen), n_solves, what, failure.EMPIRICAL_STRENGTH_VP_MAX,
            max(vp_max for _, _, vp_max in seen))


def _warn_if_extrapolated(mesh: CompositeMesh, strength_Vp: np.ndarray | None = None) -> None:
    """Log a warning when ``strength_degradation='empirical'`` reads the
    empirical law beyond its calibration: an element (voids excluded)
    whose void content is above
    :data:`~porosity_fe.fe.failure.EMPIRICAL_STRENGTH_VP_MAX`. Inside
    :func:`collect_strength_extrapolation` the note is collected instead."""
    elem_Vp, skip = failure._element_porosity_and_skip(
        mesh.porosity, mesh.elements, mesh.void_elements)
    elem_Vp = failure._strength_Vp(elem_Vp, strength_Vp)
    vp = elem_Vp[~skip]
    bound = failure.EMPIRICAL_STRENGTH_VP_MAX
    beyond = vp > bound * (1.0 + 1e-12)
    if not beyond.any():
        return
    sink = _EXTRAPOLATION_SINK.get()
    if sink is not None:
        sink.append((int(beyond.sum()), int(vp.size), float(vp.max())))
        return
    logger.warning(
        "strength_degradation='empirical': %d of %d elements have a void "
        "content above the calibration bound of the empirical law "
        "(Vp <= %g), up to %.4g. Their strengths are extrapolated.",
        int(beyond.sum()), int(vp.size), bound, float(vp.max()))


def failure_metrics(
    mesh: CompositeMesh, material: MaterialProperties | PlyStack,
    void_shape_radii: tuple | None, criterion: str, *,
    stress_local: np.ndarray, load_stress_local: np.ndarray,
    prestress_local: np.ndarray | None, residual_local: np.ndarray | None,
    interior: np.ndarray, thermal_only: bool, delta_T: float | None,
    porosity_degradation: PorosityDegradation = _DEFAULT_POROSITY_DEGRADATION,
    strength_degradation: StrengthDegradation = failure._DEFAULT_STRENGTH_DEGRADATION,
    strength_porosity: str = _DEFAULT_STRENGTH_POROSITY,
) -> FailureMetrics:
    """Failure indices and first-ply-failure load factors of a solve.

    ``stress_local`` is the total ply-local stress, ``load_stress_local``
    the part the load factor scales (the mechanical stress, or the whole
    thermal stress for ``loading='thermal'``) on top of the fixed
    ``prestress_local`` (the residual stress of a combined solve, else
    ``None``). ``residual_local`` is the residual stress of a combined
    solve, whose own maximum failure index is reported (for
    ``thermal_only`` it is the total one). ``interior`` masks the elements
    of the interior metrics. The strengths are degraded by the rule
    ``strength_degradation`` (:func:`porosity_fe.fe.failure.degraded_strengths`)
    at the void content ``strength_porosity`` says (:data:`porosity_fe.StrengthPorosity`);
    ``porosity_degradation``, the mapping of the solve's stiffness, enters them only
    with ``'stiffness'``.
    With ``'empirical'`` a warning is logged when an element's void content
    is beyond the calibration of the empirical law.

    The per-element failure index is the max over Gauss points (0.0 for
    skipped void elements), ``max_fi`` its overall maximum, and the mode
    breakdown has ``NaN`` entries for Tsai-Wu, which does not separate
    modes (:func:`porosity_fe.fe.failure.evaluate_failure`). For the
    criteria that do, ``per_element_mode_fi`` holds each mode's
    per-element maximum and ``mode_maxima`` its maximum over the model
    (``None`` for Tsai-Wu).
    """
    strength_Vp = failure.strength_porosity_of(mesh, strength_porosity)

    def evaluate(stress: np.ndarray, mode_fields: dict | None = None
                 ) -> tuple[float, np.ndarray, dict[str, float]]:
        return failure.evaluate_failure(
            stress, mesh.porosity, mesh.elements, material, void_shape_radii,
            criterion, void_elements=mesh.void_elements, mode_fields=mode_fields,
            porosity_degradation=porosity_degradation,
            element_material_ids=getattr(mesh, 'elem_material_ids', None),
            strength_degradation=strength_degradation, strength_Vp=strength_Vp)

    if strength_degradation == 'empirical':
        _warn_if_extrapolated(mesh, strength_Vp)
    mode_fields: dict[str, np.ndarray] = {}
    max_fi, per_elem_fi, mode_indices = evaluate(stress_local, mode_fields)
    mode_maxima = ({k: float(v.max()) if v.size else 0.0
                    for k, v in mode_fields.items()} if mode_fields else None)
    lam_elem = failure._element_load_factors(
        load_stress_local, mesh.porosity, mesh.elements, material,
        void_shape_radii, criterion, void_elements=mesh.void_elements,
        prestress_local=prestress_local,
        porosity_degradation=porosity_degradation,
        element_material_ids=getattr(mesh, 'elem_material_ids', None),
        strength_degradation=strength_degradation, strength_Vp=strength_Vp)
    load_factor = float(lam_elem.min()) if lam_elem.size else float('inf')

    residual_max_fi: float | None = None
    if thermal_only:
        residual_max_fi = max_fi
    elif residual_local is not None:
        residual_max_fi = evaluate(residual_local)[0]
    if residual_max_fi is not None and residual_max_fi >= 1.0:
        logger.warning(
            "The thermal residual stress alone reaches the %s criterion "
            "(max failure index %.3f at delta_T=%g K): the laminate "
            "fails on cool-down before any load, so the first-ply-"
            "failure load factor is %s.", criterion, residual_max_fi, delta_T,
            '<= 1' if thermal_only else '0')

    has_interior = bool(interior.any())
    return FailureMetrics(
        max_fi=max_fi, per_element_fi=per_elem_fi, mode_indices=mode_indices,
        load_factor=load_factor, residual_max_fi=residual_max_fi,
        interior_max_fi=float(per_elem_fi[interior].max()) if has_interior else None,
        interior_load_factor=float(lam_elem[interior].min()) if has_interior else None,
        mode_maxima=mode_maxima,
        per_element_mode_fi=mode_fields or None,
    )
