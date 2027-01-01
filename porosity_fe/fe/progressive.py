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

**What a cracked ply keeps.** By default the fraction of
:class:`PlyDiscount`, from the first crack on. A real cracked ply between
intact neighbours keeps carrying load between its cracks and cracks further
as the strain grows; ``matrix_cracking='density'`` follows that
(:mod:`porosity_fe.fe.ply_cracking`), and needs no fraction.

**What it is not.** Neighbours also keep a thin ply from cracking early, which
is in neither unless the laminate comes from
:func:`~porosity_fe.in_situ_stack`. There is no delamination growing from
the cracks. Without a fracture energy, failure that starts at a stress
concentration (a free edge, a hole) depends on the element size; for the
fibres of an open-hole coupon ``fiber_fracture_energy=`` gives one
(:mod:`porosity_fe.fe.fiber_fracture`). A coupon with free edges depends on the
stiffness a cracked ply is assumed to keep, which is what the crack density is
for. For the strength of an unnotched laminate use in-plane ``resultants``,
which have neither problem.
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

from .._types import _DEFAULT_STRENGTH_POROSITY, recorded_strength_porosity, recorded_void_shape
from ..homogenization import _degraded_composite_stiffness
from ..io import (
    _UNITS_PROGRESSIVE_FAILURE,
    FORMAT_PROGRESSIVE_FAILURE,
    _wrap_envelope,
    _write_json,
)
from ..mesh import CompositeMesh
from ..ply_stack import element_materials
from . import _knockdown, _postprocess, _thermal, failure
from ._constrained_solve import free_dof_system, solve_constrained
from ._load_cases import _check_delta_T, apply_boundary_conditions
from .assembler import BoundaryHandler, GlobalAssembler, _mesh_ties
from .batch import assemble_load_vector, thermal_stress_moduli
from .fiber_fracture import FRACTURE_LOADINGS, FiberBand
from .in_plane import (
    _MIN_DIRECTIONS,
    IN_PLANE_RESULTANTS,
    _finite,
    _plane,
    lamina_cte,
    thermal_state,
)
from .ply_cracking import N_LEVELS, PlyCracks, next_level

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

#: What matrix cracks cost a ply, the default first.
MATRIX_CRACKING: tuple[str, ...] = ('discount', 'density')

#: Places of the ply stresses (s11, s22, s33, t23, t13, t12) that open or
#: slide cracks across the ply, and of those that split it from the next.
_ACROSS, _THROUGH = [1, 3, 5], [2, 4]

#: Extra solves per step to find which cracks the load holds closed (more
#: move the ultimate load of an open-hole coupon by 1 %), and the stress
#: across a crack, over the highest in the model, that is too small to say.
_MAX_CLOSURE = 1
_NEITHER = 0.01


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
    laminate with fibres along the load hardly depends on it: 831, 837 and
    855 MPa for an 8-ply T800 quasi-isotropic laminate with 3 % voids in
    tension that keeps 0.001, 0.05 and 0.2. A coupon with free edges (20 mm
    wide, 8 x 4 elements) depends on it more, 664, 781
    and 826 MPa, because fibres that end at a free edge are loaded through
    the matrix. Run a second value (``PlyDiscount(matrix=0.2)``) to see how
    much a result rests on it, or ``matrix_cracking='density'``, which works
    the fraction out.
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
    ``stress = modulus * strain`` (less :attr:`released_strain` with a
    ``delta_T``).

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
        :data:`DAMAGE_MODES`. With ``matrix_cracking='density'`` a ply
        counts again each time it cracks further.
    mode : tuple of str
        Governing mode of the first element to fail in each step, other than
        by cracking further.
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
    matrix_cracking : str
        ``'discount'`` or ``'density'``, as given.
    crack_density : np.ndarray or None
        ``(n_elem,)`` matrix cracks per mm across the fibres of each ply at
        the highest load, with ``matrix_cracking='density'``.
    fiber_fracture_energy : float or None
        N/mm, as given.
    delta_T : float or None
        Temperature change (K) whose residual stress is under the load.
    released_strain : np.ndarray or None
        ``(n_steps + 1,)`` how far the unloaded laminate has moved along the
        load at each step (and after the last), its failed plies having let
        go of their share of the residual stress. ``stress = modulus *
        (strain - released_strain)``; zeros without a ``delta_T``.
    failure_criterion, strength_degradation, porosity_degradation, strength_porosity : str
        As in :class:`~porosity_fe.FESolver`.
    void_shape_radii : tuple of 3 float, or None
        The void shape the porosity field was given, if any.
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
    matrix_cracking: str = 'discount'
    crack_density: np.ndarray | None = field(default=None, repr=False)
    fiber_fracture_energy: float | None = None
    delta_T: float | None = None
    released_strain: np.ndarray | None = field(default=None, repr=False)
    strength_porosity: str = _DEFAULT_STRENGTH_POROSITY
    void_shape_radii: tuple[float, float, float] | None = None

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
        """Ultimate over first-failure load: what is left after it
        (``inf`` where a residual stress causes the first failure at no
        load, 1 where it leaves nothing either)."""
        if self.first_ply_stress == 0.0:
            return math.inf if self.ultimate_stress > 0.0 else 1.0
        return self.ultimate_stress / self.first_ply_stress

    @property
    def retention(self) -> float | None:
        """Ultimate load over the pristine laminate's (``nan`` where a
        residual stress leaves that one none)."""
        if self.pristine is None:
            return None
        reference = self.pristine.ultimate_stress
        return self.ultimate_stress / reference if reference > 0.0 else math.nan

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
                y.append((held - self._released(k)) * float(self.modulus[k]))
            held = float(self.strain[k])
            x.append(held)
            y.append(float(self.stress[k]))
        if self.stop == 'collapsed':
            x.append(held)
            y.append((held - self._released(self.n_steps)) * self.residual_modulus)
        return np.array(x), np.array(y)

    def _released(self, step: int) -> float:
        return 0.0 if self.released_strain is None else float(self.released_strain[step])

    def summary(self) -> dict[str, Any]:
        """The result as plain Python values, for a report or an export."""
        out: dict[str, Any] = {
            'loading': self.loading,
            'direction': None if self.direction is None else list(self.direction),
            'failure_criterion': self.failure_criterion,
            'strength_degradation': self.strength_degradation,
            'porosity_degradation': self.porosity_degradation,
            **recorded_strength_porosity(self.strength_porosity),
            **recorded_void_shape(self.void_shape_radii),
            'discount': self.discount.to_dict(),
            'matrix_cracking': self.matrix_cracking,
            'max_crack_density': None if self.crack_density is None
            else float(self.crack_density.max()),
            'fiber_fracture_energy': self.fiber_fracture_energy,
            'delta_T_K': self.delta_T,
            'collapse': self.collapse, 'load_tolerance': self.load_tolerance,
            'thickness': self.thickness,
            'n_steps': self.n_steps, 'stop': self.stop,
            'first_ply_stress': self.first_ply_stress,
            'ultimate_stress': self.ultimate_stress,
            'ultimate_strain': self.ultimate_strain,
            'ultimate_mode': self.ultimate_mode,
            'reserve': _finite(self.reserve),
            'steps': {
                'strain': self.strain.tolist(), 'stress': self.stress.tolist(),
                'modulus': self.modulus.tolist(), 'mode': list(self.mode),
                'ply_angle': self.ply_angle.tolist(),
                'released_strain': [self._released(k) for k in range(self.n_steps)],
                'n_failed': {name: self.n_failed[:, k].tolist()
                             for k, name in enumerate(DAMAGE_MODES)},
            },
            'retention': None if self.retention is None
            or not math.isfinite(self.retention) else self.retention,
            'pristine': None if self.pristine is None else self.pristine.summary(),
        }
        return out


# ----------------------------------------------------------------------
# The model with failed plies
# ----------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class _Damage:
    """``failed`` is ``(n_elem, 3)`` by :data:`DAMAGE_MODES`; ``level`` the
    crack level of each element (:class:`PlyCracks`, 0 with ply discount),
    ``closed`` whether its cracks are held closed, and ``fiber`` the softening
    level of its fibres (:class:`FiberBand`, 0 without a fracture energy)."""

    failed: np.ndarray
    level: np.ndarray
    closed: np.ndarray
    fiber: np.ndarray

    @classmethod
    def none(cls, n: int) -> _Damage:
        return cls(np.zeros((n, 3), dtype=bool), np.zeros(n, dtype=np.intp),
                   np.zeros(n, dtype=bool), np.zeros(n, dtype=np.intp))

    @property
    def lost(self) -> np.ndarray:
        """``(n_elem, 6)`` ply stresses the failed modes carried."""
        return (self.failed[:, :, None] & _LOST[None]).any(axis=1)

    @property
    def modes(self) -> np.ndarray:
        """``(n_elem, 3)`` failures, a cracked matrix and softened fibres
        among them."""
        modes = self.failed.copy()
        modes[:, _MATRIX] |= self.level > 0
        modes[:, _FIBER] |= self.fiber > 0
        return modes


class _DamagedModel:
    """Solves a mesh with failed plies, one factorization alive at a time."""

    def __init__(self, fe_solver: FESolver, mesh: CompositeMesh, discount: PlyDiscount,
                 solver: Literal['direct', 'cg', 'minres'], rtol: float,
                 matrix_cracking: str = 'discount', loading: str | None = None,
                 fiber_fracture_energy: float | None = None,
                 delta_T: float | None = None) -> None:
        self.mesh = mesh
        self.cracks = PlyCracks(mesh, fe_solver._laminate) \
            if matrix_cracking == 'density' else None
        self.laminate = fe_solver._laminate
        self.radii = fe_solver.porosity_field.void_shape_radii
        self.porosity_degradation = fe_solver.porosity_degradation
        self.strength_degradation = fe_solver.strength_degradation
        self.strength_Vp = failure.strength_porosity_of(mesh, fe_solver.strength_porosity)
        #: The temperature change and the lamina CTEs of its residual stress.
        self.delta_T = delta_T
        self._alpha = None if delta_T is None else lamina_cte(fe_solver)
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
        self.band = None if fiber_fracture_energy is None else FiberBand(
            mesh, fiber_fracture_energy, *self._along_the_fibers(  # type: ignore[arg-type]
                -1.0 if loading == 'compression' else 1.0), float(discount.fiber))

    def _along_the_fibers(self, sign: float) -> tuple[np.ndarray, np.ndarray]:
        """Strength (tensile, or compressive for ``sign=-1``) and modulus of
        every element along its fibres, at its porosity."""
        mesh = self.mesh
        unit = np.zeros((mesh.n_elements, 1, 6))
        unit[..., 0] = sign
        index = self.indices(unit, 'max_stress')['fiber_t' if sign > 0 else 'fiber_c']
        # A void element has no index and nothing to break.
        strength = 1.0 / np.where(index > 0.0, index, index.max())
        materials, ids = element_materials(mesh, self.laminate)
        porosity = np.mean(np.asarray(mesh.porosity, dtype=float)[mesh.elements], axis=1)
        cases, inverse = np.unique(np.column_stack((ids, porosity)), axis=0, return_inverse=True)
        modulus = np.array([1.0 / np.linalg.inv(_degraded_composite_stiffness(
            float(Vp), self.radii, materials[int(k)],
            porosity_degradation=self.porosity_degradation))[0, 0] for k, Vp in cases])
        return strength, modulus[inverse.reshape(-1)]

    def _apply(self, damage: _Damage) -> None:
        kept = np.ones((self.mesh.n_elements, 6))
        if self.cracks is not None:
            kept = self.cracks.state(damage.level, damage.closed)[0]
        if self.band is not None:
            kept[:, _LOST[_FIBER]] *= self.band.state(damage.fiber)[0][:, None]
            kept = np.maximum(kept, 1e-9)
        for k, factor in enumerate(self._factors):
            cut = damage.failed[:, k, None] & _LOST[k]
            kept[cut] = np.minimum(kept[cut], factor)
        self._assembler._ply_retention = kept if damage.modes.any() else None

    def carried(self, stress: np.ndarray, damage: _Damage) -> np.ndarray:
        """The ply stresses the criterion sees: none in the modes that have
        failed, those midway between the cracks in a cracked ply, and in the
        fibres of the band the stress over what is left of their strength."""
        out = np.where(damage.lost[:, None, :], 0.0, stress)
        if self.cracks is not None:
            out *= self.cracks.state(damage.level, damage.closed)[1][:, None, :]
        if self.band is not None:
            # The law spreads one crack over the element: it sees the element's
            # mean stress, not the highest at its integration points.
            out[..., 0] = (out[..., 0].mean(axis=1) * self.band.state(damage.fiber)[1])[:, None]
        # Round-off in what carries no load would otherwise fail at some
        # astronomical strain.
        out[np.abs(out) < 1e-9 * np.abs(stress).max()] = 0.0
        return out

    def indices(self, stress: np.ndarray, criterion: str) -> dict[str, np.ndarray]:
        """Failure index of each mode of ``criterion`` in every element."""
        mesh = self.mesh
        out: dict[str, np.ndarray] = {}
        failure.evaluate_failure(
            stress, mesh.porosity, mesh.elements, self.laminate, self.radii, criterion,
            mesh.void_elements, out, porosity_degradation=self.porosity_degradation,
            element_material_ids=getattr(mesh, 'elem_material_ids', None),
            strength_degradation=self.strength_degradation, strength_Vp=self.strength_Vp)
        return out

    def ratios(self, stress: np.ndarray, places: list[int]) -> dict[str, np.ndarray]:
        """Maximum-stress ratios with only the ply stresses at ``places``."""
        only = np.zeros_like(stress)
        only[..., places] = stress[..., places]
        return self.indices(only, 'max_stress')

    def _field(self, constrained: dict[int, float], F: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        K = self._assembler.stiffness()
        u, _ = self._solve(K, F, constrained)
        stress = _postprocess.recover_stresses(self._assembler.element_batch(),
                                               self.mesh, u)[1]
        return u, stress

    def coupon(self, loading: str, damage: _Damage
               ) -> tuple[np.ndarray, float, np.ndarray | None, float]:
        """Ply stresses at a unit applied strain, the modulus, and of
        ``delta_T`` the residual stress and the strain along the load: those of
        the coupon standing free with its failed plies, as in
        :meth:`FESolver.solve`."""
        self._apply(damage)
        strain = -1.0 if loading == 'compression' else 1.0
        constrained, F = apply_boundary_conditions(self._bcs, loading, strain, 0.0)
        u, stress = self._field(constrained, F)
        volume = float(self.mesh.L_x * self.mesh.L_y * self.mesh.L_z)
        modulus = float(u @ (self._assembler.stiffness() @ u)) / volume
        if self.delta_T is None:
            return stress, modulus, None, 0.0
        assert self._alpha is not None
        batch = self._assembler.element_batch()
        solved = _thermal.unit_solution(
            self._assembler.stiffness(), batch, self.mesh, self._bcs.free_bcs(),
            self._alpha, solve=self._solve)
        # The free strain that works with the load, by reciprocity: the work
        # of the thermal load through the displacement the load causes.
        thermal_load = assemble_load_vector(batch, batch.thermal_loads(
            thermal_stress_moduli(batch, self.mesh, self._alpha)), len(u))
        return (stress, modulus,
                self.delta_T * _postprocess.rotate_to_local(self.mesh.ply_angles,
                                                            solved.stress_global),
                self.delta_T * float(u @ thermal_load) / (modulus * volume))

    def in_plane(self, damage: _Damage
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        """Ply stresses of the three unit laminate strains, ``A``, and of
        ``delta_T`` the residual stress and the laminate strain: those of the
        laminate held flat and free of resultants, with its failed plies."""
        self._apply(damage)
        u, stress = [], []
        for strain in np.eye(3):
            solved = self._field(*self._bcs.in_plane_bcs(strain))
            u.append(solved[0])
            stress.append(solved[1])
        states = np.stack(u)
        A = states @ (self._assembler.stiffness() @ states.T) \
            / float(self.mesh.L_x * self.mesh.L_y)
        A = 0.5 * (A + A.T)
        if self.delta_T is None:
            return np.stack(stress), A, None, np.zeros(3)
        assert self._alpha is not None
        free = thermal_state(
            self._assembler.stiffness(), self._assembler.element_batch(), self.mesh,
            self._bcs, self._solve, states, A, self._alpha)
        return (np.stack(stress), A, self.delta_T * free.stress_local,
                self.delta_T * free.expansion)


#: Of a damaged model: ply stresses for a unit strain along the load, the
#: modulus, and the residual stress and strain along the load of ``delta_T``
#: (``None`` and 0 without one).
_State = Callable[[_Damage], tuple[np.ndarray, float, np.ndarray | None, float]]


def _failures(model: _DamagedModel, stress: np.ndarray, damage: _Damage,
              criterion: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Which elements reach the criterion at ``stress``, the failure each
    one has there (index into :data:`DAMAGE_MODES`), its index, and the
    names of the governing modes."""
    fields = model.indices(stress, criterion)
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
        ratio = model.ratios(stress, [0])
        fibre = np.maximum(ratio['fiber_t'], ratio['fiber_c'])
        # At the level the failure sits at, not beyond it.
        kind = np.where((kind == _FIBER) & (fibre < share * np.sqrt(index)), _MATRIX, kind)
    # A failure an element already has is not it: sigma_33 enters the
    # matrix mode of maximum stress, so what is left is interlaminar.
    rows = np.arange(len(kind))
    for other in (_INTERLAMINAR, _MATRIX, _FIBER):
        kind = np.where(damage.failed[rows, kind], other, kind)
    return hit, kind, index, [keys[k] for k in governing]


def _advance(model: _DamagedModel, damage: _Damage, stress: np.ndarray,
             hit: np.ndarray, kind: np.ndarray) -> tuple[_Damage, np.ndarray]:
    """``damage`` with the failures of ``kind`` at the elements ``hit``, and
    the kinds as they were booked.

    With ply discount a failure is final. With crack densities a matrix
    failure that opens or slides cracks takes the ply to the crack level of
    the strain it is at; it is final where the ply is crushed, has no
    neighbour to load it again, or is out of levels. One that splits the ply
    from the next is an interlaminar failure.
    """
    failed, level, closed, fiber = (damage.failed.copy(), damage.level, damage.closed,
                                    damage.fiber)
    if model.band is not None and np.any(hit & (kind == _FIBER)):
        # The two elements of a pair are one crack: the further one leads.
        band, along = model.band, model.ratios(stress, [0])
        breaks = hit & (kind == _FIBER)
        wanted = np.where(breaks, next_level(
            fiber, np.maximum(along['fiber_t'], along['fiber_c']), len(band.levels)), fiber)
        on = band.elements
        wanted[on] = np.maximum(wanted[on], wanted[band.partner[on]])
        gone = wanted > band.last
        failed[gone, _FIBER] = True
        fiber = np.minimum(wanted, band.last)
        hit = hit & ~breaks
    if model.cracks is not None and np.any(hit & (kind == _MATRIX)):
        across, through = model.ratios(stress, _ACROSS), model.ratios(stress, _THROUGH)
        cracking = np.maximum(across['matrix_t'], across['shear'])
        crushing = across['matrix_c']
        splitting = np.maximum.reduce([through[key] for key in
                                       ('matrix_t', 'matrix_c', 'shear')])
        splits = (kind == _MATRIX) & (splitting > np.maximum(cracking, crushing))
        kind = np.where(splits, _INTERLAMINAR, kind)
        cracks = hit & (kind == _MATRIX) & (cracking >= crushing) \
            & model.cracks.supported & (level < N_LEVELS)
        # The sign of s22 says whether a crack that has just formed is open.
        closed = np.where(cracks & (level == 0), stress[:, :, 1].mean(axis=1) < 0.0, closed)
        level = np.where(cracks, next_level(level, cracking), level)
        hit = hit & ~cracks
    where = np.flatnonzero(hit)
    failed[where, kind[where]] = True
    return _Damage(failed, level, closed, fiber), kind


def _solve_state(state: _State, damage: _Damage, held: float = 0.0
                 ) -> tuple[np.ndarray, float, np.ndarray | None, float, _Damage]:
    """``state(damage)`` with the cracks closed that the load holds closed:
    the load alone, or with a residual stress the two at ``held``, the strain
    reached less the unloaded, undamaged laminate's."""
    stress, modulus, residual, free = state(damage)
    if not damage.level.any():
        return stress, modulus, residual, free, damage
    for _ in range(_MAX_CLOSURE):
        total = stress if residual is None else \
            residual + max(held - free, 0.0) * stress
        across = total[:, :, 1].mean(axis=1)
        clear = (damage.level > 0) & (np.abs(across) > _NEITHER * np.abs(across).max())
        closed = np.where(clear, across < 0.0, damage.closed)
        if np.array_equal(closed, damage.closed):
            break
        damage = replace(damage, closed=closed)
        stress, modulus, residual, free = state(damage)
    return stress, modulus, residual, free, damage


def _follow(model: _DamagedModel, state: _State, *, criterion: str, collapse: float,
            tolerance: float, max_steps: int) -> dict[str, Any]:
    """The load path of ``state``: solve, scale to the next failure, cut the
    stiffness it takes, repeat."""
    mesh = model.mesh
    n = mesh.n_elements
    damage = _Damage.none(n)
    rows: dict[str, list] = {key: [] for key in (
        'strain', 'stress', 'modulus', 'released_strain', 'n_failed', 'mode', 'element')}
    held = peak = cooled = shift = 0.0
    at_peak, best, stop = damage, 0, 'max_steps'
    modulus = float('nan')
    for step in range(max_steps + 1):
        stress, modulus, residual, free, damage = _solve_state(state, damage, held + cooled)
        if not step:
            cooled = free
        # Failed plies let go of their share of the residual stress, which
        # moves the unloaded laminate: ``shift`` along the load. The load
        # is on what is left of the strain reached.
        shift = free - cooled
        if peak > 0.0 and (held - shift) * modulus < collapse * peak:
            stop = 'collapsed'
            break
        if step == max_steps:
            break
        carried = model.carried(stress, damage)
        # The residual stress stays as the load grows on top of it.
        prestress = None if residual is None else model.carried(residual, damage)
        factors = failure._element_load_factors(
            carried, mesh.porosity, mesh.elements, model.laminate, model.radii,
            criterion, mesh.void_elements, prestress_local=prestress,
            porosity_degradation=model.porosity_degradation,
            element_material_ids=getattr(mesh, 'elem_material_ids', None),
            strength_degradation=model.strength_degradation, minimum_only=True,
            strength_Vp=model.strength_Vp)
        strain = float(factors.min())
        if not math.isfinite(strain):
            stop = 'no_more_failures'
            break
        if strain * modulus > peak:
            peak, best, at_peak = strain * modulus, step, damage
        level = max(held - shift, strain) * (1.0 + tolerance)
        reached = level * carried if prestress is None else prestress + level * carried
        hit, kind, index, modes = _failures(model, reached, damage, criterion)
        first = int(np.argmin(factors))
        hit[first] = True
        before = damage
        damage, kind = _advance(model, damage, reached, hit, kind)
        # Name the step after a failure that is final, if there is one, not
        # after a ply that cracks a little further.
        if model.cracks is not None or model.band is not None:
            final = np.flatnonzero((damage.failed & ~before.failed).any(axis=1)
                                   | (damage.fiber > before.fiber) & hit)
            if final.size and first not in final:
                first = int(final[np.argmax(index[final])])
        rows['strain'].append(strain + shift)
        rows['stress'].append(strain * modulus)
        rows['modulus'].append(modulus)
        rows['released_strain'].append(shift)
        rows['n_failed'].append([int(np.count_nonzero(hit & (kind == k)))
                                 for k in range(3)])
        rows['mode'].append(modes[first])
        rows['element'].append(first)
        held = max(held, strain + shift)
        logger.debug("Progressive failure step %d: strain %.4g, stress %.4g MPa, "
                     "%d element(s) fail (%s).", step, strain, strain * modulus,
                     np.count_nonzero(hit), modes[first])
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
        'released_strain': np.append(rows['released_strain'], shift),
        'n_failed': np.array(rows['n_failed'], dtype=int),
        'mode': tuple(rows['mode']), 'element': element,
        'ply_angle': np.asarray(mesh.ply_angles, dtype=float)[element],
        'ultimate_step': best, 'damage': at_peak.modes, 'stop': stop,
        'crack_density': None if model.cracks is None
        else model.cracks.density(at_peak.level),
        'residual_modulus': float(modulus)}


def _check_options(fe_solver: FESolver, criterion: str, discount: PlyDiscount | None,
                   matrix_cracking: str, collapse: float, load_tolerance: float,
                   max_steps: int) -> PlyDiscount:
    """Refuse options (or a model) the analysis cannot use; the discount."""
    if matrix_cracking not in MATRIX_CRACKING:
        raise ValueError(f"matrix_cracking must be one of {list(MATRIX_CRACKING)}, "
                         f"got {matrix_cracking!r}.")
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


def _check_fiber_fracture(mesh: CompositeMesh, energy: float | None, loading: str | None,
                          criterion: str) -> None:
    """Refuse a fibre fracture energy where there is no net section to break."""
    if energy is None:
        return
    if isinstance(energy, bool) or not isinstance(energy, (int, float, np.number)) \
            or not math.isfinite(float(energy)) or float(energy) <= 0.0:
        raise ValueError(f"fiber_fracture_energy must be a positive energy per area in "
                         f"N/mm (kJ/m2), got {energy!r}.")
    if not hasattr(mesh, 'net_section_nodes') or loading not in FRACTURE_LOADINGS:
        raise ValueError(
            f"fiber_fracture_energy breaks the fibres across the net section of an open-hole "
            f"coupon: build the mesh with CompositeMesh.for_open_hole and give "
            f"loading={' or '.join(map(repr, FRACTURE_LOADINGS))}. Without a hole the strength "
            f"of the fibres decides, not their energy.")
    if criterion != 'max_stress':
        raise ValueError(f"fiber_fracture_energy needs failure_criterion='max_stress', whose "
                         f"fibre modes hold no shear, got {criterion!r}.")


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
        discount: PlyDiscount | None = None,
        matrix_cracking: Literal['discount', 'density'] = 'discount',
        fiber_fracture_energy: float | None = None, delta_T: float | None = None,
        reference: bool = True, collapse: float = 0.5, load_tolerance: float = 0.02,
        max_steps: int = 300,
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
        elements (``'stiffness'`` hardly lowers them).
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
    matrix_cracking : {'discount', 'density'}
        What matrix cracks cost a ply. ``'discount'`` (default): all its
        transverse and shear stiffness but the ``discount`` fraction, at the
        first crack. ``'density'``: the ply keeps carrying load between its
        cracks and cracks further as the strain grows
        (:mod:`porosity_fe.fe.ply_cracking`), with no fraction to choose;
        ``discount`` is then left for the plies that are crushed, split from
        the next, or have no neighbour of another angle. Takes several times
        the solves.
    fiber_fracture_energy : float, optional
        Energy to break the fibres (N/mm, which is kJ/m2), in the sense of
        the load: the notched strength of an open-hole coupon in tension or
        compression that does not fall with the element size
        (:mod:`porosity_fe.fe.fiber_fracture`). The fibres then break only
        across the net section, and soften instead of letting go. It is a
        measured property and has no default: for IM7/8552 81.5 in tension
        (Camanho, Maimi and Davila, 2007), and in compression 106.3 (the same)
        or 61 (NASA/TM-20205009618), which is closer to the open-hole tests.
    delta_T : float, optional
        Temperature change from the stress-free state in K, negative for a
        cool-down. Its residual stress is then under every load, and is
        solved again as plies fail, since a cracked ply lets go of its share
        of it. With ``resultants`` it is that of the laminate held flat; with
        ``loading`` that of the coupon standing free, as in
        :meth:`~porosity_fe.FESolver.solve`, which doubles the work. Strains
        and stresses are the load's, from the cooled laminate, and a failure
        at no load is one the residual stress causes by itself. Needs the
        lamina CTEs and one element layer per ply. Never inferred.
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
    _check_fiber_fracture(fe_solver.mesh, fiber_fracture_energy, loading, failure_criterion)
    dT = _check_delta_T('progressive failure', delta_T, fe_solver._laminate)
    if dT is not None:
        _thermal.check_layup_for_thermal(fe_solver.mesh, fe_solver.material,
                                         fe_solver.formulation, False,
                                         held_flat=direction is not None)
    discount = _check_options(fe_solver, failure_criterion, discount, matrix_cracking,
                              collapse, load_tolerance, max_steps)
    mesh = fe_solver.mesh
    column = _column(mesh) if direction is not None else None
    per_layer = 1 if column is None else int(mesh.nx) * int(mesh.ny)
    mesh = mesh if column is None else column

    def path(on: CompositeMesh, pristine: ProgressiveFailure | None) -> ProgressiveFailure:
        model = _DamagedModel(fe_solver, on, discount, solver, rtol, matrix_cracking,
                              loading, fiber_fracture_energy, dT)
        thickness = float(on.L_z)

        def state(damage: _Damage) -> tuple[np.ndarray, float, np.ndarray | None, float]:
            if direction is None:
                assert loading is not None
                return model.coupon(loading, damage)
            units, A, residual, free = model.in_plane(damage)
            strain = np.linalg.solve(A, direction)
            # The strain that works with the load: N = L n, so e = n . strain.
            compliance = float(direction @ strain)
            return (np.tensordot(strain / compliance, units, axes=1),
                    1.0 / (compliance * thickness), residual, float(direction @ free))

        found = _follow(model, state, criterion=failure_criterion, collapse=collapse,
                        tolerance=load_tolerance, max_steps=int(max_steps))
        # A column stands for every element of its layers.
        found['n_failed'] = found['n_failed'] * per_layer
        found['element'] = found['element'] * per_layer
        for name in ('damage', 'crack_density'):
            if found[name] is not None:
                found[name] = np.repeat(found[name], per_layer, axis=0)
        return ProgressiveFailure(
            loading='in_plane' if loading is None else loading,
            direction=None if direction is None else (
                float(direction[0]), float(direction[1]), float(direction[2])),
            collapse=float(collapse), load_tolerance=float(load_tolerance),
            discount=discount, matrix_cracking=matrix_cracking,
            fiber_fracture_energy=None if fiber_fracture_energy is None
            else float(fiber_fracture_energy), delta_T=dT,
            failure_criterion=failure_criterion,
            strength_degradation=fe_solver.strength_degradation,
            porosity_degradation=fe_solver.porosity_degradation,
            strength_porosity=fe_solver.strength_porosity,
            void_shape_radii=fe_solver.porosity_field.void_shape_radii,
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
    matrix_cracking : str
        ``'discount'`` or ``'density'``, as given.
    delta_T : float or None
        Temperature change (K) whose residual stress is under every load.
    collapse, load_tolerance : float
        As given to :func:`ultimate_envelope`.
    failure_criterion, strength_degradation, porosity_degradation, strength_porosity : str
        As in :class:`~porosity_fe.FESolver`.
    void_shape_radii : tuple of 3 float, or None
        The void shape the porosity field was given, if any.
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
    matrix_cracking: str = 'discount'
    delta_T: float | None = None
    strength_porosity: str = _DEFAULT_STRENGTH_POROSITY
    void_shape_radii: tuple[float, float, float] | None = None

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
        """Ultimate load over the pristine laminate's, along each direction
        (``nan`` where a residual stress leaves that one none)."""
        reference = self.pristine_load_factors
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(reference > 0.0, self.load_factors / reference, np.nan)

    @property
    def reserve(self) -> np.ndarray:
        """Ultimate over first-ply-failure load, along each direction
        (``inf`` where a residual stress causes the first failure at no
        load, 1 where it leaves nothing either)."""
        first, load = self.first_ply_load_factors, self.load_factors
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(first > 0.0, load / first, np.where(load > 0.0, np.inf, 1.0))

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
        retention = self.retention
        if np.all(np.isnan(retention)):
            return math.nan, math.nan
        k = int(np.nanargmin(retention))
        return float(retention[k]), float(np.degrees(self.angles[k]))

    def summary(self) -> dict[str, Any]:
        """The envelope as plain Python values, for a report or an export."""
        lowest, direction = self.min_retention()
        return {
            'plane': list(self.plane),
            'failure_criterion': self.failure_criterion,
            'strength_degradation': self.strength_degradation,
            'porosity_degradation': self.porosity_degradation,
            **recorded_strength_porosity(self.strength_porosity),
            **recorded_void_shape(self.void_shape_radii),
            'discount': self.discount.to_dict(),
            'matrix_cracking': self.matrix_cracking,
            'delta_T_K': self.delta_T,
            'collapse': self.collapse, 'load_tolerance': self.load_tolerance,
            'thickness': self.thickness,
            'angles_deg': np.degrees(self.angles).tolist(),
            'load_factors': self.load_factors.tolist(),
            'pristine_load_factors': self.pristine_load_factors.tolist(),
            'first_ply_load_factors': self.first_ply_load_factors.tolist(),
            'pristine_first_ply_load_factors':
                self.pristine_first_ply_load_factors.tolist(),
            'retention': [_finite(v) for v in self.retention],
            'reserve': [_finite(v) for v in self.reserve],
            'mode': list(self.mode), 'stop': list(self.stop),
            'axes': {name: {key: _finite(v) for key, v in point.items()}
                     for name, point in self.axes.items()},
            'min_retention': {'value': _finite(lowest), 'angle_deg': _finite(direction)},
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
        discount: PlyDiscount | None = None,
        matrix_cracking: Literal['discount', 'density'] = 'discount',
        delta_T: float | None = None,
        collapse: float = 0.5, load_tolerance: float = 0.02, max_steps: int = 300,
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
            discount=discount, matrix_cracking=matrix_cracking, delta_T=delta_T,
            collapse=collapse, load_tolerance=load_tolerance, max_steps=max_steps,
            solver=solver, rtol=rtol)

    # Work in the plane scaled by the loads on the axes, in which the outline
    # is about as wide as it is high: a direction is its phase there.
    axes = [follow(angle) for angle in 0.5 * np.pi * np.arange(4)]
    size = [0.5 * (axes[k].ultimate_stress + axes[k + 2].ultimate_stress) for k in (0, 1)]
    # A residual stress can leave no strength along an axis.
    size = [value if value > 0.0 else max(*size, 1.0) for value in size]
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
        porosity_degradation=fe_solver.porosity_degradation, thickness=thickness,
        matrix_cracking=matrix_cracking, delta_T=found[0].delta_T,
        strength_porosity=fe_solver.strength_porosity,
        void_shape_radii=fe_solver.porosity_field.void_shape_radii)
