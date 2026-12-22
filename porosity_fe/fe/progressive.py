"""Progressive failure: what a laminate carries after its first ply fails.

First-ply failure is not the strength of a multidirectional laminate: its
transverse plies crack early and its fibres carry on. This module follows
the failures. The model is linear between them, so each step is one solve:

1. solve the coupon with the plies as they are, for a unit strain;
2. scale it to the strain at which the next element fails;
3. cut the stiffness that failure takes away (*ply discount*);
4. repeat, until the laminate has collapsed.

The highest load on the way is the ultimate one. The strain never goes
back: whatever the redistributed stress breaks at the strain already
reached fails there, as in a displacement-controlled test.

**The stiffness a failure takes** is Table 3 of Sleight, *Progressive
Failure Analysis Methodology for Laminated Composite Structures*,
NASA/TP-1999-209107 (1999), for Hashin's criterion, with the third
direction this 3-D model adds:

=============  =======================  ================================
Failure        Sleight (2-D)            Here
=============  =======================  ================================
fibre          E11, G12, nu12           E11, G12, G13, nu12, nu13
matrix         E22, G12, nu12           E22, G12, G23, nu21, nu23
interlaminar   (none)                   E33, G13, G23, nu31, nu32
=============  =======================  ================================

A failed ply keeps the fraction :class:`PlyDiscount` of each. The cut is
made on the diagonal compliances, which scales ``nu_ij`` with ``E_ii`` and
keeps the stiffness symmetric and positive definite. As in Knight, *Factors
Influencing Progressive Failure Analysis Predictions for Laminated Composite
Structure* (NASA, 2008), a mode that has failed in an element is not checked
there again, while the others are: the stresses it carried are left out of
the criterion.

**Which failure it is** follows the criterion's governing mode, with one
rule more. Hashin's fibre-tension mode and LaRC04's kinking mode contain the
in-plane shear and reach 1 in pure shear, which breaks the matrix and not
the fibres (Knight makes the same point). Hashin's counts as fibre failure
only where the fibre stress is the larger of its two terms, LaRC04's where
the fibre stress is at least half its strength, that report's threshold for
kinking; otherwise the matrix has failed.

**The criterion** is maximum stress by default. It says which mode fails
without that ambiguity, and in Knight's Table 1 it is within 2 % of the
measured strength of two open-hole laminates in tension, where Hashin's is
23 to 26 % low: even with the rule above, shear in a 0 degree ply helps
break its fibres. LaRC04 has no shear in fibre tension either, and agrees
with maximum stress to about 2 % where tension leads.

**What it is not.** A failed ply here loses its stiffness at once and
everywhere in the element. A real cracked ply between intact neighbours
keeps carrying load between its cracks, and the neighbours keep it from
cracking early (the in-situ effect); there is no crack density, no
delamination growing from the cracks and no fracture energy. Failure that
starts at a stress concentration (a free edge, a hole) therefore depends on
the element size, and a coupon with free edges on the stiffness a cracked
ply is assumed to keep (:class:`PlyDiscount`). For the strength of an
unnotched laminate use in-plane ``resultants``, which have neither.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..io import (
    _UNITS_PROGRESSIVE_FAILURE,
    FORMAT_PROGRESSIVE_FAILURE,
    _wrap_envelope,
    _write_json,
)
from ..mesh import CompositeMesh
from . import _knockdown, _postprocess, failure
from ._constrained_solve import free_dof_system, solve_constrained
from ._load_cases import apply_boundary_conditions
from .assembler import BoundaryHandler, GlobalAssembler, _mesh_ties
from .in_plane import _MIN_DIRECTIONS, IN_PLANE_RESULTANTS, _plane

if TYPE_CHECKING:
    from .solver import FESolver

logger = logging.getLogger(__name__)

#: Failures an element can have, in the order of the damage arrays.
DAMAGE_MODES: tuple[str, ...] = ('fiber', 'matrix', 'interlaminar')
_FIBER, _MATRIX, _INTERLAMINAR = range(3)

#: The moduli (E11, E22, E33, G23, G13, G12) each failure cuts; the ply
#: stresses of the same places are the ones the failed mode carried.
_LOST = np.array([[1, 0, 0, 0, 1, 1],
                  [0, 1, 0, 1, 0, 1],
                  [0, 0, 1, 1, 1, 0]], dtype=bool)

#: The failure behind each mode of the criteria.
_FAILURE_OF = {'fiber_t': _FIBER, 'fiber_c': _FIBER, 'matrix_t': _MATRIX,
               'matrix_c': _MATRIX, 'shear': _MATRIX, 'delamination': _INTERLAMINAR}

#: Criteria that say which mode fails, the default first.
PROGRESSIVE_CRITERIA: tuple[str, ...] = ('max_stress', 'hashin', 'larc04')

#: Fibre stress over its strength below which a fibre mode at 1 is the
#: shear's doing (see the module docstring).
_FIBER_SHARE = {'max_stress': 0.0, 'hashin': math.sqrt(0.5), 'larc04': 0.5}

_COUPON_LOADINGS = ('tension', 'compression', 'shear')


@dataclass(frozen=True)
class PlyDiscount:
    """Fractions of its stiffness a failed ply keeps (each in ``(0, 1]``).

    Attributes
    ----------
    fiber : float
        After fibre failure (``E11``, ``G12``, ``G13``).
    matrix : float
        After matrix failure (``E22``, ``G12``, ``G23``) and after an
        interlaminar one (``E33``, ``G13``, ``G23``).

    Notes
    -----
    The default, 0.001, all but removes the stiffness, as Sleight's analyses
    do. It is the conservative end: a cracked ply between intact ones keeps
    part of its stiffness. No value is fitted to data.

    With in-plane ``resultants`` (gripped edges) the ultimate load of a
    laminate with fibres along the load hardly depends on it: 831, 836 and
    854 MPa for a T800 quasi-isotropic laminate in tension that keeps 0.001,
    0.05 and 0.2. A coupon with free edges depends on it strongly, 632, 778
    and 825 MPa, because fibres that end at a free edge are loaded through
    the matrix. Run a second value (``PlyDiscount(matrix=0.2)``) to see how
    much a result rests on it.
    """

    fiber: float = 1e-3
    matrix: float = 1e-3

    def __post_init__(self) -> None:
        for name in ('fiber', 'matrix'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not 1e-9 <= value <= 1.0:
                raise ValueError(
                    f"PlyDiscount.{name} is the fraction of its stiffness a "
                    f"failed ply keeps, in [1e-9, 1], got {value!r}.")

    @property
    def _factors(self) -> tuple[float, float, float]:
        return float(self.fiber), float(self.matrix), float(self.matrix)

    def to_dict(self) -> dict[str, float]:
        """The fractions, for a report or an export."""
        return {'fiber': float(self.fiber), 'matrix': float(self.matrix)}


@dataclass(frozen=True, eq=False)
class ProgressiveFailure:
    """The failures of one load path and the load the laminate reached.

    The arrays have one entry per step, the state just before its failures.
    Stresses are laminate averages (MPa) along the load: the coupon's axial
    or shear stress, or the length of ``(N_x, N_y, N_xy) / thickness`` for
    in-plane resultants. Strains are the ones that do work with them, so
    ``stress = modulus * strain``.

    Attributes
    ----------
    loading : str
        ``'tension'``, ``'compression'``, ``'shear'`` or ``'in_plane'``.
    direction : tuple of float or None
        Unit vector ``(N_x, N_y, N_xy)`` of an in-plane path.
    strain, stress, modulus : np.ndarray
        ``(n_steps,)``: strain of the next failure, the load there, and the
        secant modulus with the failures so far. The strain falls from one
        step to the next where a failure sets off others at the strain
        already reached.
    n_failed : np.ndarray
        ``(n_steps, 3)`` elements that fail in each step, by
        :data:`DAMAGE_MODES`.
    mode : tuple of str
        Governing mode of the first element to fail in each step.
    element : np.ndarray
        ``(n_steps,)`` that element.
    ply_angle : np.ndarray
        ``(n_steps,)`` its ply's angle (degrees).
    ultimate_step : int
        Step of the highest load.
    damage : np.ndarray
        ``(n_elem, 3)`` failures when the highest load was reached.
    stop : str
        ``'collapsed'`` (the load at the strain reached fell below
        ``collapse`` times the highest), ``'no_more_failures'``, or
        ``'max_steps'``, where the ultimate load is only a lower bound.
    collapse, load_tolerance : float
        As given to :func:`progressive_failure`.
    discount : PlyDiscount
        The stiffness a failed ply keeps.
    failure_criterion, strength_degradation, porosity_degradation : str
        As in :class:`~porosity_fe.FESolver`.
    thickness : float
        Laminate thickness (mm).
    residual_modulus : float
        Secant modulus with the failures of the last step (MPa).
    pristine : ProgressiveFailure or None
        The same path without porosity, voids or anything else than the
        plies; ``None`` when it was not asked for.
    """

    loading: str
    direction: tuple[float, float, float] | None
    strain: np.ndarray
    stress: np.ndarray
    modulus: np.ndarray
    n_failed: np.ndarray
    mode: tuple[str, ...]
    element: np.ndarray
    ply_angle: np.ndarray
    ultimate_step: int
    damage: np.ndarray = field(repr=False)
    stop: str
    collapse: float
    load_tolerance: float
    discount: PlyDiscount
    failure_criterion: str
    strength_degradation: str
    porosity_degradation: str
    thickness: float
    residual_modulus: float
    pristine: ProgressiveFailure | None = field(default=None, repr=False)

    @property
    def n_steps(self) -> int:
        """Number of steps (solves)."""
        return len(self.strain)

    @property
    def first_ply_stress(self) -> float:
        """Load of the first failure anywhere in the model (MPa)."""
        return float(self.stress[0])

    @property
    def ultimate_stress(self) -> float:
        """The highest load (MPa)."""
        return float(self.stress[self.ultimate_step])

    @property
    def ultimate_strain(self) -> float:
        """Strain at the highest load."""
        return float(self.strain[self.ultimate_step])

    @property
    def ultimate_mode(self) -> str:
        """Mode of the failure the laminate does not survive."""
        return self.mode[self.ultimate_step]

    @property
    def ultimate_resultants(self) -> np.ndarray | None:
        """``(N_x, N_y, N_xy)`` at the highest load (N/mm), in-plane paths."""
        if self.direction is None:
            return None
        return np.asarray(self.direction) * self.ultimate_stress * self.thickness

    @property
    def reserve(self) -> float:
        """Ultimate over first-failure load: what is left after it."""
        return self.ultimate_stress / self.first_ply_stress

    @property
    def retention(self) -> float | None:
        """Ultimate load over the pristine laminate's."""
        return None if self.pristine is None else \
            self.ultimate_stress / self.pristine.ultimate_stress

    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        """Strain and stress of the path a displacement-controlled test
        follows: straight up to each failure, then down at that strain to
        the load the laminate still carries."""
        x, y, held = [0.0], [0.0], 0.0
        for k in range(self.n_steps):
            if not math.isfinite(self.strain[k]) or self.strain[k] <= held:
                continue
            if held > 0.0:
                x.append(held)
                y.append(held * float(self.modulus[k]))
            held = float(self.strain[k])
            x.append(held)
            y.append(float(self.stress[k]))
        if self.stop == 'collapsed':
            x.append(held)
            y.append(held * self.residual_modulus)
        return np.array(x), np.array(y)

    def summary(self) -> dict[str, Any]:
        """The result as plain Python values, for a report or an export."""
        out: dict[str, Any] = {
            'loading': self.loading,
            'direction': None if self.direction is None else list(self.direction),
            'failure_criterion': self.failure_criterion,
            'strength_degradation': self.strength_degradation,
            'porosity_degradation': self.porosity_degradation,
            'discount': self.discount.to_dict(),
            'collapse': self.collapse, 'load_tolerance': self.load_tolerance,
            'thickness': self.thickness,
            'n_steps': self.n_steps, 'stop': self.stop,
            'first_ply_stress': self.first_ply_stress,
            'ultimate_stress': self.ultimate_stress,
            'ultimate_strain': self.ultimate_strain,
            'ultimate_mode': self.ultimate_mode,
            'reserve': self.reserve,
            'steps': {
                'strain': self.strain.tolist(), 'stress': self.stress.tolist(),
                'modulus': self.modulus.tolist(), 'mode': list(self.mode),
                'ply_angle': self.ply_angle.tolist(),
                'n_failed': {name: self.n_failed[:, k].tolist()
                             for k, name in enumerate(DAMAGE_MODES)},
            },
            'retention': self.retention,
            'pristine': None if self.pristine is None else self.pristine.summary(),
        }
        return out


# ----------------------------------------------------------------------
# The model with failed plies
# ----------------------------------------------------------------------

class _DamagedModel:
    """Solves a mesh with failed plies, one factorization alive at a time."""

    def __init__(self, fe_solver: FESolver, mesh: CompositeMesh, discount: PlyDiscount,
                 solver: Literal['direct', 'cg', 'minres'], rtol: float) -> None:
        self.mesh = mesh
        self.laminate = fe_solver._laminate
        self.radii = fe_solver.porosity_field.void_shape_radii
        self.porosity_degradation = fe_solver.porosity_degradation
        self.strength_degradation = fe_solver.strength_degradation
        self._factors = discount._factors
        self._assembler = GlobalAssembler(
            mesh, self.laminate, fe_solver.porosity_field,
            formulation=fe_solver.formulation,
            porosity_degradation=fe_solver.porosity_degradation)
        self._bcs = BoundaryHandler(mesh)
        self._cache: OrderedDict[bytes, tuple] = OrderedDict()
        system = functools.partial(
            free_dof_system, self._cache, max_entries=1,
            memory_budget=fe_solver._memory_budget(), held_bytes=fe_solver._held_bytes(),
            evictable=(fe_solver._lu_cache, fe_solver._contact_lu_cache))
        self._solve = functools.partial(solve_constrained, system=system,
                                        ties=_mesh_ties(mesh), solver=solver, rtol=rtol)

    def _apply(self, damage: np.ndarray) -> None:
        kept = np.ones((self.mesh.n_elements, 6))
        for k, factor in enumerate(self._factors):
            cut = damage[:, k, None] & _LOST[k]
            kept[cut] = np.minimum(kept[cut], factor)
        self._assembler._ply_retention = kept if damage.any() else None

    def _field(self, constrained: dict[int, float], F: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        K = self._assembler.stiffness()
        u, _ = self._solve(K, F, constrained)
        stress = _postprocess.recover_stresses(self._assembler.element_batch(),
                                               self.mesh, u)[1]
        return u, stress

    def coupon(self, loading: str, damage: np.ndarray) -> tuple[np.ndarray, float]:
        """Ply stresses at a unit applied strain, and the modulus."""
        self._apply(damage)
        strain = -1.0 if loading == 'compression' else 1.0
        constrained, F = apply_boundary_conditions(self._bcs, loading, strain, 0.0)
        u, stress = self._field(constrained, F)
        volume = float(self.mesh.L_x * self.mesh.L_y * self.mesh.L_z)
        return stress, float(u @ (self._assembler.stiffness() @ u)) / volume

    def in_plane(self, damage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ply stresses of the three unit laminate strains, and ``A``."""
        self._apply(damage)
        u, stress = [], []
        for strain in np.eye(3):
            solved = self._field(*self._bcs.in_plane_bcs(strain))
            u.append(solved[0])
            stress.append(solved[1])
        states = np.stack(u)
        A = states @ (self._assembler.stiffness() @ states.T) \
            / float(self.mesh.L_x * self.mesh.L_y)
        return np.stack(stress), 0.5 * (A + A.T)


#: Ply stresses for a unit strain along the load, and the modulus, of the
#: failures given as an ``(n_elem, 3)`` boolean array.
_State = Callable[[np.ndarray], tuple[np.ndarray, float]]


def _failures(model: _DamagedModel, stress: np.ndarray, damage: np.ndarray,
              criterion: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Which elements reach the criterion at ``stress``, the failure each
    one has there (index into :data:`DAMAGE_MODES`), its index, and the
    names of the governing modes."""
    mesh = model.mesh
    options: dict[str, Any] = {
        'porosity_degradation': model.porosity_degradation,
        'element_material_ids': getattr(mesh, 'elem_material_ids', None),
        'strength_degradation': model.strength_degradation}
    args = (mesh.porosity, mesh.elements, model.laminate, model.radii)
    fields: dict[str, np.ndarray] = {}
    failure.evaluate_failure(stress, *args, criterion, mesh.void_elements, fields, **options)
    # Hashin's shear slot is reported for information and is not part of the
    # criterion.
    keys = [key for key in failure.MODE_KEYS
            if not (criterion == 'hashin' and key == 'shear')]
    table = np.stack([fields[key] for key in keys])
    governing, index = table.argmax(axis=0), table.max(axis=0)
    kind = np.array([_FAILURE_OF[key] for key in keys])[governing]
    hit = index >= 1.0
    share = _FIBER_SHARE[criterion]
    if share and np.any(hit & (kind == _FIBER)):
        # Shear alone can take a fibre mode to 1: that breaks the matrix.
        ratio: dict[str, np.ndarray] = {}
        failure.evaluate_failure(stress, *args, 'max_stress', mesh.void_elements,
                                 ratio, **options)
        fibre = np.maximum(ratio['fiber_t'], ratio['fiber_c'])
        # At the level the failure sits at, not beyond it.
        kind = np.where((kind == _FIBER) & (fibre < share * np.sqrt(index)), _MATRIX, kind)
    # A failure an element already has is not it: sigma_33 enters the
    # matrix mode of maximum stress, so what is left is interlaminar.
    rows = np.arange(len(kind))
    for other in (_INTERLAMINAR, _MATRIX, _FIBER):
        kind = np.where(damage[rows, kind], other, kind)
    return hit, kind, index, [keys[k] for k in governing]


def _follow(model: _DamagedModel, state: _State, *, criterion: str, collapse: float,
            tolerance: float, max_steps: int) -> dict[str, Any]:
    """The load path of ``state``: solve, scale to the next failure, cut the
    stiffness it takes, repeat."""
    mesh = model.mesh
    n = mesh.n_elements
    damage = np.zeros((n, 3), dtype=bool)
    rows: dict[str, list] = {key: [] for key in (
        'strain', 'stress', 'modulus', 'n_failed', 'mode', 'element')}
    held = peak = 0.0
    at_peak, best, stop = damage, 0, 'max_steps'
    modulus = float('nan')
    for step in range(max_steps + 1):
        stress, modulus = state(damage)
        if step and held * modulus < collapse * peak:
            stop = 'collapsed'
            break
        if step == max_steps:
            break
        lost = (damage[:, :, None] & _LOST[None]).any(axis=1)
        carried = np.where(lost[:, None, :], 0.0, stress)
        # Round-off in what carries no load would otherwise fail at some
        # astronomical strain.
        carried[np.abs(carried) < 1e-9 * np.abs(stress).max()] = 0.0
        factors = failure._element_load_factors(
            carried, mesh.porosity, mesh.elements, model.laminate, model.radii,
            criterion, mesh.void_elements,
            porosity_degradation=model.porosity_degradation,
            element_material_ids=getattr(mesh, 'elem_material_ids', None),
            strength_degradation=model.strength_degradation, minimum_only=True)
        strain = float(factors.min())
        if not math.isfinite(strain):
            stop = 'no_more_failures'
            break
        if strain * modulus > peak:
            peak, best, at_peak = strain * modulus, step, damage.copy()
        level = max(held, strain) * (1.0 + tolerance)
        hit, kind, index, modes = _failures(model, level * carried, damage, criterion)
        first = int(np.argmin(factors))
        hit[first] = True
        rows['strain'].append(strain)
        rows['stress'].append(strain * modulus)
        rows['modulus'].append(modulus)
        rows['n_failed'].append([int(np.count_nonzero(hit & (kind == k)))
                                 for k in range(3)])
        rows['mode'].append(modes[first])
        rows['element'].append(first)
        where = np.flatnonzero(hit)
        damage = damage.copy()
        damage[where, kind[where]] = True
        held = max(held, strain)
        logger.debug("Progressive failure step %d: strain %.4g, stress %.4g MPa, "
                     "%d element(s) fail (%s).", step, strain, strain * modulus,
                     where.size, modes[first])
    if not rows['strain']:
        raise ValueError(
            "Nothing in the model can fail under this load: every element is a "
            "void or carries no stress the criterion checks.")
    if stop == 'max_steps':
        logger.warning(
            "Progressive failure stopped after %d steps before the laminate "
            "collapsed: the ultimate load is a lower bound. Raise max_steps, or "
            "load_tolerance to fail more elements per step.", max_steps)
    element = np.array(rows['element'], dtype=np.intp)
    return {
        'strain': np.array(rows['strain']), 'stress': np.array(rows['stress']),
        'modulus': np.array(rows['modulus']),
        'n_failed': np.array(rows['n_failed'], dtype=int),
        'mode': tuple(rows['mode']), 'element': element,
        'ply_angle': np.asarray(mesh.ply_angles, dtype=float)[element],
        'ultimate_step': best, 'damage': at_peak, 'stop': stop,
        'residual_modulus': float(modulus)}


def _check_options(fe_solver: FESolver, criterion: str, discount: PlyDiscount | None,
                   collapse: float, load_tolerance: float, max_steps: int) -> PlyDiscount:
    """Refuse options (or a model) the analysis cannot use; the discount."""
    if criterion not in PROGRESSIVE_CRITERIA:
        raise ValueError(
            f"Progressive failure needs a criterion that says which mode fails: "
            f"one of {list(PROGRESSIVE_CRITERIA)}, got {criterion!r}.")
    failure._check_criterion_material(criterion, fe_solver._laminate)
    if not 0.0 < collapse < 1.0:
        raise ValueError(f"collapse must be in (0, 1), got {collapse!r}.")
    if not 1e-9 <= load_tolerance <= 0.2:
        raise ValueError(f"load_tolerance must be in [1e-9, 0.2], got {load_tolerance!r}.")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) \
            or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}.")
    discount = PlyDiscount() if discount is None else discount
    if max(discount.fiber, discount.matrix) >= collapse:
        raise ValueError(
            f"A failed ply that keeps {max(discount.fiber, discount.matrix):g} of its "
            f"stiffness would never let a laminate that fails as a whole drop below "
            f"collapse={collapse:g} of its load, and the leftover stiffness would carry "
            f"it to any load. Keep the fractions of PlyDiscount below collapse.")
    fe_solver.mesh._require_current()
    if _knockdown._is_delaminated(fe_solver.mesh):
        raise ValueError(
            "Progressive failure does not follow a delamination; use a mesh "
            "without delaminations, or FESolver.delamination_growth.")
    return discount


def _column(mesh: CompositeMesh) -> CompositeMesh | None:
    """One column of elements that stands for ``mesh`` under in-plane
    resultants, or ``None`` where porosity, voids or plies vary in the plane.

    The laminate strain is then the solution of every element, so the column
    gives the same stresses to round-off at a fraction of the work.
    """
    per_layer = int(mesh.nx) * int(mesh.ny)
    if type(mesh) is not CompositeMesh or per_layer == 1 \
            or np.size(mesh.void_elements) or mesh.delaminations:
        return None
    layers = int(mesh.nz)
    porosity = np.asarray(mesh.porosity, dtype=float).reshape(layers + 1, -1)
    angles = np.asarray(mesh.ply_angles, dtype=float).reshape(layers, -1)
    if np.any(np.ptp(porosity, axis=1) > 1e-14) or np.any(np.ptp(angles, axis=1)):
        return None
    with warnings.catch_warnings():
        # Of its shape and sampling, which are the mesh's own.
        warnings.simplefilter('ignore')
        column = CompositeMesh(
            mesh.porosity_field, mesh.material if mesh.ply_stack is None else mesh.ply_stack,
            nx=1, ny=1, nz=layers, ply_angles=list(mesh._input_ply_angles),
            length=float(mesh.L_x), width=float(mesh.L_y))
    column.nodes[:, 2] = np.repeat(mesh.nodes.reshape(layers + 1, -1, 3)[:, 0, 2], 4)
    column.porosity = np.repeat(porosity[:, 0], 4)
    column.ply_angles = angles[:, 0].copy()  # type: ignore[assignment]
    return column


def _checked_direction(resultants: Sequence[float]) -> np.ndarray:
    try:
        n = np.asarray(resultants, dtype=float)
    except (TypeError, ValueError):
        n = np.empty(0)
    if n.shape != (3,) or not np.all(np.isfinite(n)) or not np.any(n):
        raise ValueError(
            f"resultants must be three finite numbers (N_x, N_y, N_xy), not all "
            f"zero, got {resultants!r}.")
    return n / np.linalg.norm(n)


def progressive_failure(
        fe_solver: FESolver, /, loading: str | None = None, *,
        resultants: Sequence[float] | None = None,
        failure_criterion: Literal['max_stress', 'hashin', 'larc04'] = 'max_stress',
        discount: PlyDiscount | None = None, reference: bool = True,
        collapse: float = 0.5, load_tolerance: float = 0.02, max_steps: int = 300,
        solver: Literal['direct', 'cg', 'minres'] = 'direct', rtol: float = 1e-9,
) -> ProgressiveFailure:
    """Follow the failures of ``fe_solver``'s model to its ultimate load.

    See the module docstring for the model and its limits. The solver, its
    caches and its mesh are left as they were.

    Parameters
    ----------
    fe_solver : FESolver
        The model, open-hole coupons and hybrid stacks included. Its
        ``strength_degradation`` sets the ply strengths of the porous
        elements; its default hardly lowers them, so use
        ``strength_degradation='empirical'`` for the effect of porosity.
    loading : {'tension', 'compression', 'shear'}, optional
        A coupon load case of :meth:`~porosity_fe.FESolver.solve`, with its
        free edges. Give this or ``resultants``.
    resultants : sequence of three floats, optional
        Direction ``(N_x, N_y, N_xy)`` of a proportional in-plane load on a
        laminate whose four edges follow the laminate strain
        (:meth:`~porosity_fe.FESolver.in_plane`): no free edge, and
        lamination theory where porosity does not vary in the plane.
    failure_criterion : {'max_stress', 'hashin', 'larc04'}
        Has to say which mode fails, so Tsai-Wu is refused; the module
        docstring says why maximum stress is the default.
    discount : PlyDiscount, optional
        The stiffness a failed ply keeps (default: a thousandth).
    reference : bool
        Follow the pristine laminate too, for
        :attr:`ProgressiveFailure.retention` (doubles the work).
    collapse : float
        The analysis ends when the load at the strain reached is below this
        fraction of the highest one.
    load_tolerance : float
        Elements this close (relatively) above the next failure fail with
        it. Fewer solves, at about that relative error in the load.
    max_steps : int
        Solves allowed per path.
    solver, rtol
        Linear solver, as in :meth:`~porosity_fe.FESolver.solve`.

    Raises
    ------
    ValueError
        For a mesh with a delamination, an unknown option, a discount that
        keeps at least the ``collapse`` fraction, or a model in which
        nothing can fail.
    """
    if (loading is None) == (resultants is None):
        raise ValueError("Give either loading= (a coupon load case) or "
                         "resultants= (an in-plane load direction).")
    if loading is not None and loading not in _COUPON_LOADINGS:
        raise ValueError(
            f"Progressive failure follows the load cases {list(_COUPON_LOADINGS)}, "
            f"got {loading!r}.")
    direction = None if resultants is None else _checked_direction(resultants)
    discount = _check_options(fe_solver, failure_criterion, discount, collapse,
                              load_tolerance, max_steps)
    mesh = fe_solver.mesh
    column = _column(mesh) if direction is not None else None
    per_layer = 1 if column is None else int(mesh.nx) * int(mesh.ny)
    mesh = mesh if column is None else column

    def path(on: CompositeMesh, pristine: ProgressiveFailure | None) -> ProgressiveFailure:
        model = _DamagedModel(fe_solver, on, discount, solver, rtol)
        thickness = float(on.L_z)

        def state(damage: np.ndarray) -> tuple[np.ndarray, float]:
            if direction is None:
                assert loading is not None
                return model.coupon(loading, damage)
            units, A = model.in_plane(damage)
            strain = np.linalg.solve(A, direction)
            # The strain that works with the load: N = L n, so e = n . strain.
            compliance = float(direction @ strain)
            return (np.tensordot(strain / compliance, units, axes=1),
                    1.0 / (compliance * thickness))

        found = _follow(model, state, criterion=failure_criterion, collapse=collapse,
                        tolerance=load_tolerance, max_steps=int(max_steps))
        # A column stands for every element of its layers.
        found['n_failed'] = found['n_failed'] * per_layer
        found['element'] = found['element'] * per_layer
        found['damage'] = np.repeat(found['damage'], per_layer, axis=0)
        return ProgressiveFailure(
            loading='in_plane' if loading is None else loading,
            direction=None if direction is None else (
                float(direction[0]), float(direction[1]), float(direction[2])),
            collapse=float(collapse), load_tolerance=float(load_tolerance),
            discount=discount, failure_criterion=failure_criterion,
            strength_degradation=fe_solver.strength_degradation,
            porosity_degradation=fe_solver.porosity_degradation,
            thickness=thickness, pristine=pristine, **found)

    plain = not np.any(np.asarray(mesh.porosity, dtype=float) > 0.0) \
        and np.size(mesh.void_elements) == 0
    if not reference:
        return path(mesh, None)
    if plain:
        result = path(mesh, None)
        return replace(result, pristine=result)
    return path(mesh, path(_knockdown._pristine_mesh(mesh), None))


# ----------------------------------------------------------------------
# Ultimate-load envelope
# ----------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class UltimateEnvelope:
    """Ultimate in-plane loads around a plane of resultants, with the
    first-ply-failure loads on the way.

    Every array has one entry per load direction; a load is the length of
    the resultant vector, N/mm.

    Attributes
    ----------
    plane : tuple of str
        The two resultants of the envelope, e.g. ``('Nx', 'Ny')``; the third
        is zero.
    angles : np.ndarray
        Direction of each ray in the plane, radians from the first axis in
        ``[0, 2 pi)``, ascending, the four uniaxial ones among them.
    load_factors, pristine_load_factors : np.ndarray
        Ultimate load along each direction.
    first_ply_load_factors, pristine_first_ply_load_factors : np.ndarray
        Load of the first failure anywhere in the model.
    mode : tuple of str
        The failure the laminate does not survive, along each direction.
    stop : tuple of str
        How each path ended (:attr:`ProgressiveFailure.stop`).
    discount : PlyDiscount
        The stiffness a failed ply keeps.
    collapse, load_tolerance : float
        As given to :func:`ultimate_envelope`.
    failure_criterion, strength_degradation, porosity_degradation : str
        As in :class:`~porosity_fe.FESolver`.
    thickness : float
        Laminate thickness (mm), to turn a resultant into an average stress.
    """

    plane: tuple[str, str]
    angles: np.ndarray
    load_factors: np.ndarray
    pristine_load_factors: np.ndarray
    first_ply_load_factors: np.ndarray
    pristine_first_ply_load_factors: np.ndarray
    mode: tuple[str, ...]
    stop: tuple[str, ...]
    discount: PlyDiscount
    collapse: float
    load_tolerance: float
    failure_criterion: str
    strength_degradation: str
    porosity_degradation: str
    thickness: float

    def _points(self, factors: np.ndarray) -> np.ndarray:
        return factors[:, None] * _unit(self.angles)

    @property
    def points(self) -> np.ndarray:
        """``(n, 2)`` ultimate loads in the axes of :attr:`plane` (N/mm)."""
        return self._points(self.load_factors)

    @property
    def pristine_points(self) -> np.ndarray:
        """``(n, 2)`` ultimate loads of the pristine laminate (N/mm)."""
        return self._points(self.pristine_load_factors)

    @property
    def first_ply_points(self) -> np.ndarray:
        """``(n, 2)`` first-ply-failure loads (N/mm)."""
        return self._points(self.first_ply_load_factors)

    @property
    def retention(self) -> np.ndarray:
        """Ultimate load over the pristine laminate's, along each direction."""
        return self.load_factors / self.pristine_load_factors

    @property
    def reserve(self) -> np.ndarray:
        """Ultimate over first-ply-failure load, along each direction."""
        return self.load_factors / self.first_ply_load_factors

    @property
    def axes(self) -> dict[str, dict[str, float]]:
        """The four uniaxial loads, ``'+Nx'``, ``'-Nx'``, ...: ``load``,
        ``pristine_load`` and ``first_ply_load`` (N/mm) and ``retention``."""
        out = {}
        for name, angle in ((f'+{self.plane[0]}', 0.0), (f'-{self.plane[0]}', np.pi),
                            (f'+{self.plane[1]}', 0.5 * np.pi),
                            (f'-{self.plane[1]}', 1.5 * np.pi)):
            k = int(np.argmin(np.abs(self.angles - angle)))
            out[name] = {'load': float(self.load_factors[k]),
                         'pristine_load': float(self.pristine_load_factors[k]),
                         'first_ply_load': float(self.first_ply_load_factors[k]),
                         'retention': float(self.retention[k])}
        return out

    def min_retention(self) -> tuple[float, float]:
        """The lowest :attr:`retention` and its direction in degrees."""
        k = int(np.argmin(self.retention))
        return float(self.retention[k]), float(np.degrees(self.angles[k]))

    def summary(self) -> dict[str, Any]:
        """The envelope as plain Python values, for a report or an export."""
        lowest, direction = self.min_retention()
        return {
            'plane': list(self.plane),
            'failure_criterion': self.failure_criterion,
            'strength_degradation': self.strength_degradation,
            'porosity_degradation': self.porosity_degradation,
            'discount': self.discount.to_dict(),
            'collapse': self.collapse, 'load_tolerance': self.load_tolerance,
            'thickness': self.thickness,
            'angles_deg': np.degrees(self.angles).tolist(),
            'load_factors': self.load_factors.tolist(),
            'pristine_load_factors': self.pristine_load_factors.tolist(),
            'first_ply_load_factors': self.first_ply_load_factors.tolist(),
            'pristine_first_ply_load_factors':
                self.pristine_first_ply_load_factors.tolist(),
            'retention': self.retention.tolist(), 'reserve': self.reserve.tolist(),
            'mode': list(self.mode), 'stop': list(self.stop), 'axes': self.axes,
            'min_retention': {'value': lowest, 'angle_deg': direction},
        }


def _unit(angles: np.ndarray) -> np.ndarray:
    """``(n, 2)`` unit vectors, with exact zeros on the axes."""
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    unit[np.abs(unit) < 1e-15] = 0.0
    return unit


def save_progressive_failure_to_json(result: ProgressiveFailure | UltimateEnvelope,
                                     filename: str | os.PathLike) -> None:
    """Write a :class:`ProgressiveFailure` or an :class:`UltimateEnvelope` as
    a ``porosity-fe.progressive-failure`` JSON
    (:data:`~porosity_fe.FORMAT_PROGRESSIVE_FAILURE`): its ``summary()``
    under ``progressive_failure`` or ``ultimate_envelope``."""
    key = 'progressive_failure' if isinstance(result, ProgressiveFailure) \
        else 'ultimate_envelope'
    _write_json(_wrap_envelope(FORMAT_PROGRESSIVE_FAILURE, dict(_UNITS_PROGRESSIVE_FAILURE),
                               {key: result.summary()}), Path(filename))


def ultimate_envelope(
        fe_solver: FESolver, /, plane: Sequence[str] | str = ('Nx', 'Ny'),
        n_directions: int = 36, *,
        failure_criterion: Literal['max_stress', 'hashin', 'larc04'] = 'max_stress',
        discount: PlyDiscount | None = None, collapse: float = 0.5,
        load_tolerance: float = 0.02, max_steps: int = 300,
        solver: Literal['direct', 'cg', 'minres'] = 'direct', rtol: float = 1e-9,
) -> UltimateEnvelope:
    """:func:`progressive_failure` along every direction of a plane of
    in-plane resultants, for the model and for the pristine laminate.

    The four uniaxial directions come first; the others go where the drawn
    outline has its longest chords. Every direction is two load paths of
    several solves each: seconds in all where porosity does not vary in the
    plane (one column of elements is then exact), but a long run on a fine
    mesh with a porosity map. ``plane`` is as in
    :meth:`~porosity_fe.fe.in_plane.InPlaneResponse.failure_envelope`,
    ``n_directions`` at least 8, and the other parameters are those of
    :func:`progressive_failure`.
    """
    pair = _plane(plane)
    if isinstance(n_directions, bool) or not isinstance(n_directions, (int, np.integer)) \
            or n_directions < _MIN_DIRECTIONS:
        raise ValueError(f"n_directions must be an integer >= {_MIN_DIRECTIONS}, "
                         f"got {n_directions!r}.")
    columns = [IN_PLANE_RESULTANTS.index(name) for name in pair]

    def follow(angle: float) -> ProgressiveFailure:
        n = np.zeros(3)
        n[columns] = _unit(np.array([angle]))[0]
        return progressive_failure(
            fe_solver, resultants=n, failure_criterion=failure_criterion,
            discount=discount, collapse=collapse, load_tolerance=load_tolerance,
            max_steps=max_steps, solver=solver, rtol=rtol)

    # Work in the plane scaled by the loads on the axes, in which the outline
    # is about as wide as it is high: a direction is its phase there.
    axes = [follow(angle) for angle in 0.5 * np.pi * np.arange(4)]
    size = [0.5 * (axes[k].ultimate_stress + axes[k + 2].ultimate_stress) for k in (0, 1)]
    paths = dict(zip(0.5 * np.pi * np.arange(4), axes, strict=True))

    def angle_of(phase: float) -> float:
        return float(np.arctan2(size[1] * np.sin(phase), size[0] * np.cos(phase))
                     % (2.0 * np.pi))

    # A jump of the outline would draw every direction to itself.
    closest = 0.5 * np.pi / int(n_directions)
    while len(paths) < n_directions:
        phase = np.array(sorted(paths))
        load = np.array([paths[k].ultimate_stress for k in phase])
        angles = np.array([angle_of(k) for k in phase])
        outline = load[:, None] * _unit(angles) / size
        gap = np.diff(np.append(phase, 2.0 * np.pi))
        chord = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
        k = int(np.argmax(np.where(gap > closest, chord, -1.0)))
        new = float(phase[k] + 0.5 * gap[k])
        paths[new] = follow(angle_of(new))
    ordered = sorted(paths.items(), key=lambda item: angle_of(item[0]))
    found = [path for _, path in ordered]
    thickness = found[0].thickness

    def loads(name: str, pristine: bool = False) -> np.ndarray:
        rows = [path.pristine if pristine else path for path in found]
        return np.array([getattr(row, name) for row in rows]) * thickness

    return UltimateEnvelope(
        plane=pair, angles=np.array([angle_of(phase) for phase, _ in ordered]),
        load_factors=loads('ultimate_stress'),
        pristine_load_factors=loads('ultimate_stress', True),
        first_ply_load_factors=loads('first_ply_stress'),
        pristine_first_ply_load_factors=loads('first_ply_stress', True),
        mode=tuple(p.ultimate_mode for p in found), stop=tuple(p.stop for p in found),
        discount=found[0].discount, collapse=float(collapse),
        load_tolerance=float(load_tolerance), failure_criterion=failure_criterion,
        strength_degradation=fe_solver.strength_degradation,
        porosity_degradation=fe_solver.porosity_degradation, thickness=thickness)
