"""Combined in-plane loading of the FE model, and first-ply-failure envelopes.

:meth:`FESolver.solve <porosity_fe.fe.solver.FESolver.solve>` loads the
coupon one way at a time. Here the laminate is strained in its plane by any
combination of ``(eps_x, eps_y, gamma_xy)``: the nodes of the four lateral
faces follow the affine displacement of that laminate strain through the
thickness (:meth:`BoundaryHandler.in_plane_bcs
<porosity_fe.fe.assembler.BoundaryHandler.in_plane_bcs>`), and the top and
bottom faces are free.

The problem is linear, and the three strain components prescribe the same
degrees of freedom, so three solves on one factorization give every
combination by superposition:

- the in-plane stiffness ``A`` of the model, ``N = A eps`` with the stress
  resultants ``N = (N_x, N_y, N_xy)`` in N/mm, from the strain energy of the
  unit solutions, and with it the strain of any combination of resultants;
- the stress field of a combination (:meth:`InPlaneResponse.results`);
- the first-ply-failure envelope over a plane of resultants
  (:meth:`InPlaneResponse.failure_envelope`), beside the envelope of the
  same laminate without porosity.

What the model is: a piece of laminate under a uniform in-plane strain,
held flat at its edges. When the porosity does not vary in the plane the FE
solution is the uniform strain itself, i.e. lamination theory with every
ply's degraded stiffness, and the FE path adds nothing to it but its 3-D
failure criteria. It adds the in-plane variation of the porosity (a
:class:`~porosity_fe.PorosityMap`, a random field, discrete voids). It has
no free edge, so no free-edge interlaminar stress, and no delamination.

The envelope is of *first-ply failure*: the load at which the criterion is
first met at one point. A multidirectional laminate carries more after its
first ply cracks, so this is not its strength.

With ``delta_T`` the residual stress of the temperature change is in every
state. It is that of the same piece of laminate, held flat and free of
resultants: one more solve on the same factorization, with the lateral faces
held, plus the laminate strain that takes its resultants away. That strain
per kelvin is the laminate's thermal expansion
(:meth:`InPlaneResponse.thermal_expansion`). A load then acts on top of the
residual stress, and a strain is measured from the cooled, unloaded laminate.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import scipy.sparse

from .._types import (
    _DEFAULT_STRENGTH_POROSITY,
    StrengthDegradation,
    recorded_strength_porosity,
    recorded_void_shape,
)
from ..io import (
    _UNITS_FAILURE_ENVELOPE,
    FORMAT_FAILURE_ENVELOPE,
    _wrap_envelope,
    _write_json,
)
from . import _knockdown, _postprocess, _thermal, failure
from ._constrained_solve import free_dof_system, solve_constrained
from ._load_cases import _check_delta_T, _interior_element_mask
from .assembler import BoundaryHandler, GlobalAssembler, Ties, _fold_tied, _mesh_ties
from .batch import ElementBatch, assemble_load_vector, thermal_stress_moduli
from .results import FieldResults

if TYPE_CHECKING:
    from ..materials import MaterialProperties
    from ..mesh import CompositeMesh
    from ..ply_stack import PlyStack
    from .solver import FESolver

logger = logging.getLogger("porosity_fe_analysis")

#: The in-plane stress resultants, in the order of every 3-vector here
#: (N/mm; ``Nxy`` the shear resultant), conjugate to the laminate strain
#: ``(eps_x, eps_y, gamma_xy)``.
IN_PLANE_RESULTANTS: tuple[str, str, str] = ('Nx', 'Ny', 'Nxy')

#: Planes of resultants a failure envelope is drawn in.
ENVELOPE_PLANES: tuple[tuple[str, str], ...] = (
    ('Nx', 'Ny'), ('Nx', 'Nxy'), ('Ny', 'Nxy'))

#: Elements an envelope takes its first failure over.
ENVELOPE_REGIONS: tuple[str, str] = ('interior', 'all')

#: Fewest load directions of an envelope.
_MIN_DIRECTIONS = 8


def _vector3(value: Any, name: str) -> np.ndarray:
    """``value`` as three finite floats."""
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        out = np.empty(0)
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        raise ValueError(
            f"{name} must be three finite numbers, got {value!r}.")
    return out


def _plane(plane: Sequence[str] | str) -> tuple[str, str]:
    """``plane`` as a pair of :data:`ENVELOPE_PLANES`; ``'Nx-Ny'`` is
    accepted for ``('Nx', 'Ny')``."""
    pair = tuple(plane.split('-')) if isinstance(plane, str) else tuple(plane)
    if pair not in ENVELOPE_PLANES:
        raise ValueError(
            f"Unknown envelope plane {plane!r}. Use one of "
            f"{['-'.join(p) for p in ENVELOPE_PLANES]}.")
    return pair  # type: ignore[return-value]


def _finite(value: float) -> float | None:
    """``value`` for JSON: ``None`` when it is not finite."""
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True, eq=False)
class _ThermalState:
    """The laminate one kelvin warmer, held flat and free of resultants."""

    u: np.ndarray                 # (n_dof,)
    stress_global: np.ndarray     # (n_elem, n_gp, 6), MPa/K
    stress_local: np.ndarray
    strain_global: np.ndarray     # total strain, 1/K
    strain_local: np.ndarray
    expansion: np.ndarray         # (3,) laminate strain, 1/K
    alpha_local: np.ndarray


@dataclass(frozen=True, eq=False)
class _UnitStates:
    """FE solutions of the three unit laminate strains (index 0: ``eps_x``,
    1: ``eps_y``, 2: ``gamma_xy``), and of a unit temperature change where
    one was asked for."""

    u: np.ndarray                 # (3, n_dof)
    reactions: np.ndarray         # (3, n_dof), zero at the free DOFs
    stress_global: np.ndarray     # (3, n_elem, n_gp, 6)
    stress_local: np.ndarray
    strain_global: np.ndarray
    strain_local: np.ndarray
    stiffness: np.ndarray         # (3, 3), N/mm
    thermal: _ThermalState | None = None


def thermal_state(K: scipy.sparse.spmatrix, batch: ElementBatch, mesh: CompositeMesh,
                  bc_handler: BoundaryHandler,
                  solve: Callable[..., tuple[np.ndarray, float]],
                  u: np.ndarray, stiffness: np.ndarray,
                  alpha_local: np.ndarray) -> _ThermalState:
    """The residual state per kelvin of a laminate whose unit strains ``u``
    (``(3, n_dof)``) and in-plane ``stiffness`` are known.

    With the lateral faces held, the thermal load ``F`` leaves the resultants
    ``-u F / (L_x L_y)`` on them (the work of the face forces through each
    unit strain). The laminate strain that takes them away is its thermal
    expansion, and the residual state is the held one plus that strain.
    """
    beta = thermal_stress_moduli(batch, mesh, alpha_local)
    load = assemble_load_vector(batch, batch.thermal_loads(beta), K.shape[0])
    constrained, F = bc_handler.in_plane_bcs(np.zeros(3))
    held, _ = solve(K, F + load, constrained)
    area = float(mesh.L_x) * float(mesh.L_y)
    expansion = np.linalg.solve(stiffness, u @ load / area)
    free = held + expansion @ u
    strain = batch.strains(free) + batch.incompatible_mode_strains(beta)
    stress = batch.stresses(strain) - beta
    return _ThermalState(
        u=free, stress_global=stress,
        stress_local=_postprocess.rotate_to_local(mesh.ply_angles, stress),
        strain_global=strain,
        strain_local=_postprocess.rotate_to_local(mesh.ply_angles, strain, strain=True),
        expansion=expansion, alpha_local=alpha_local)


def _unit_states(K: scipy.sparse.spmatrix, batch: ElementBatch, mesh: CompositeMesh,
                 bc_handler: BoundaryHandler,
                 solve: Callable[..., tuple[np.ndarray, float]],
                 ties: Ties | None, alpha_local: np.ndarray | None = None) -> _UnitStates:
    """Solve the three unit strains on ``mesh`` and recover their fields;
    with ``alpha_local`` (the lamina CTEs) the residual state per kelvin too.

    The stiffness is ``A_ij = u_i^T K u_j / (L_x L_y)``: twice the strain
    energy of the strains ``i`` and ``j`` per unit area, exact for
    prescribed boundary displacements and symmetric by construction.
    """
    n_dof = K.shape[0]
    u = np.empty((3, n_dof))
    reactions = np.zeros((3, n_dof))
    fields: list[list[np.ndarray]] = [[], [], [], []]
    for i in range(3):
        strain = np.zeros(3)
        strain[i] = 1.0
        constrained, F = bc_handler.in_plane_bcs(strain)
        u[i], _ = solve(K, F, constrained)
        recovered = _postprocess.recover_stresses(batch, mesh, u[i])
        for store, values in zip(fields, recovered, strict=True):
            store.append(values)
        residual = _fold_tied(K @ u[i], ties)
        fixed = np.fromiter(constrained.keys(), dtype=np.intp, count=len(constrained))
        reactions[i, fixed] = residual[fixed]
    area = float(mesh.L_x) * float(mesh.L_y)
    stiffness = u @ (K @ u.T) / area
    stiffness = 0.5 * (stiffness + stiffness.T)
    return _UnitStates(
        u=u, reactions=reactions,
        stress_global=np.stack(fields[0]), stress_local=np.stack(fields[1]),
        strain_global=np.stack(fields[2]), strain_local=np.stack(fields[3]),
        stiffness=stiffness,
        thermal=None if alpha_local is None else thermal_state(
            K, batch, mesh, bc_handler, solve, u, stiffness, alpha_local))


@dataclass(frozen=True, eq=False)
class _Model:
    """What an :class:`InPlaneResponse` evaluates its combinations on."""

    mesh: CompositeMesh
    pristine_mesh: CompositeMesh
    laminate: MaterialProperties | PlyStack
    void_shape_radii: tuple | None
    units: _UnitStates
    pristine_units: _UnitStates
    is_pristine: bool


@dataclass(frozen=True, eq=False)
class FailureEnvelope:
    """First-ply-failure envelope of an FE model in a plane of resultants.

    Every array has one entry per load direction. A direction is a ray from
    the point of the fixed resultant: the two resultants of :attr:`plane`
    grow in the ratio ``cos(angle) : sin(angle)`` until the criterion is
    first met somewhere in :attr:`region`.

    Attributes
    ----------
    plane : tuple of str
        The two resultants of the envelope, e.g. ``('Nx', 'Ny')``.
    fixed : float
        The third resultant, held constant (N/mm).
    angles : numpy.ndarray
        Direction of each ray in the plane, radians from the first axis in
        ``[0, 2 pi)``, ascending. The four uniaxial directions are among
        them; the others are spaced along the outline, not evenly by angle
        (see :meth:`InPlaneResponse.failure_envelope`).
    resultants : numpy.ndarray
        ``(n, 3)`` envelope points ``(N_x, N_y, N_xy)`` in N/mm.
    pristine_resultants : numpy.ndarray
        The same for the laminate without porosity or voids.
    load_factors, pristine_load_factors : numpy.ndarray
        Length of each ray at first failure, N/mm (the multiple of a unit
        resultant in its direction); ``0`` where the fixed resultant or the
        residual stress alone has already met the criterion.
    strains : numpy.ndarray
        ``(n, 3)`` laminate strain ``(eps_x, eps_y, gamma_xy)`` at the
        envelope points, from the unloaded laminate (cooled, with a
        ``delta_T``).
    governing_element : numpy.ndarray
        Element that fails first along each ray.
    governing_ply : numpy.ndarray
        Its ply (0 at the bottom), and :attr:`governing_ply_angle` that
        ply's angle in degrees.
    governing_mode : tuple of (str or None)
        The failure mode with the highest index there for the criteria
        that separate modes (Hashin, maximum stress); ``None`` for Tsai-Wu.
    axes : dict
        The four uniaxial points of the plane, ``'+Nx'``, ``'-Nx'``, ...:
        ``{'load': N/mm, 'pristine_load': N/mm, 'retention': ratio}``.
    criterion, strength_degradation, porosity_degradation : str
        The failure criterion and the rules behind the strengths.
    strength_porosity : str
        Which void content the strengths read (:data:`porosity_fe.StrengthPorosity`).
    void_shape_radii : tuple of 3 float, or None
        The void shape the porosity field was given, if any.
    region : str
        ``'interior'`` or ``'all'``: the elements the first failure is
        taken over.
    thickness : float
        Laminate thickness in mm, to turn a resultant into an average
        stress.
    delta_T : float or None
        Temperature change (K) whose residual stress is in the envelope.
    residual_failure_index, pristine_residual_failure_index : float or None
        Highest failure index of that residual stress alone over
        :attr:`region`; at 1 or more the laminate has failed before any
        load and the envelope is a point.
    """

    plane: tuple[str, str]
    fixed: float
    angles: np.ndarray
    resultants: np.ndarray
    pristine_resultants: np.ndarray
    load_factors: np.ndarray
    pristine_load_factors: np.ndarray
    strains: np.ndarray
    governing_element: np.ndarray
    governing_ply: np.ndarray
    governing_ply_angle: np.ndarray
    governing_mode: tuple[str | None, ...]
    axes: dict[str, dict[str, float]]
    criterion: str
    strength_degradation: str
    porosity_degradation: str
    region: str
    thickness: float
    delta_T: float | None = None
    residual_failure_index: float | None = None
    pristine_residual_failure_index: float | None = None
    strength_porosity: str = _DEFAULT_STRENGTH_POROSITY
    void_shape_radii: tuple[float, float, float] | None = None

    @property
    def fixed_resultant(self) -> str:
        """Name of the resultant held at :attr:`fixed`."""
        return next(n for n in IN_PLANE_RESULTANTS if n not in self.plane)

    @property
    def retention(self) -> np.ndarray:
        """First-ply-failure load of the porous model over the pristine
        laminate's, along each direction (``nan`` where the pristine ray has
        no length)."""
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = self.load_factors / self.pristine_load_factors
        return np.where(np.isfinite(ratio), ratio, np.nan)

    @property
    def stresses(self) -> np.ndarray:
        """Envelope points as laminate-average stresses in MPa
        (:attr:`resultants` over :attr:`thickness`)."""
        return self.resultants / self.thickness

    @property
    def points(self) -> np.ndarray:
        """``(n, 2)`` envelope points in the axes of :attr:`plane` (N/mm)."""
        return self.resultants[:, self._columns]

    @property
    def pristine_points(self) -> np.ndarray:
        """``(n, 2)`` pristine envelope points in the axes of :attr:`plane`."""
        return self.pristine_resultants[:, self._columns]

    @property
    def _columns(self) -> list[int]:
        return [IN_PLANE_RESULTANTS.index(name) for name in self.plane]

    def min_retention(self) -> tuple[float, float]:
        """The lowest :attr:`retention` and its direction in degrees."""
        retention = self.retention
        if not np.any(np.isfinite(retention)):
            return float('nan'), float('nan')
        k = int(np.nanargmin(retention))
        return float(retention[k]), float(np.degrees(self.angles[k]))

    def summary(self) -> dict[str, Any]:
        """The envelope as a JSON-ready dict (lists, ``None`` for a value
        that is not finite)."""
        lowest, direction = self.min_retention()
        return {
            'plane': list(self.plane),
            'fixed': {self.fixed_resultant: float(self.fixed)},
            'criterion': self.criterion,
            'strength_degradation': self.strength_degradation,
            'porosity_degradation': self.porosity_degradation,
            **recorded_strength_porosity(self.strength_porosity),
            **recorded_void_shape(self.void_shape_radii),
            'region': self.region,
            'thickness_mm': float(self.thickness),
            'delta_T_K': self.delta_T,
            'residual_failure_index': self.residual_failure_index,
            'pristine_residual_failure_index': self.pristine_residual_failure_index,
            'n_directions': int(self.angles.size),
            'angles_deg': [float(a) for a in np.degrees(self.angles)],
            'resultants': [[_finite(v) for v in row] for row in self.resultants],
            'pristine_resultants': [[_finite(v) for v in row]
                                    for row in self.pristine_resultants],
            'strains': [[_finite(v) for v in row] for row in self.strains],
            'retention': [_finite(v) for v in self.retention],
            'governing_ply': [int(p) for p in self.governing_ply],
            'governing_ply_angle_deg': [float(a) for a in self.governing_ply_angle],
            'governing_mode': list(self.governing_mode),
            'axes': {name: {k: _finite(v) for k, v in point.items()}
                     for name, point in self.axes.items()},
            'min_retention': {'value': _finite(lowest),
                              'angle_deg': _finite(direction)},
        }


@dataclass(frozen=True, eq=False)
class InPlaneResponse:
    """Response of an FE model to in-plane laminate strains.

    Built by :meth:`FESolver.in_plane <porosity_fe.fe.solver.FESolver.in_plane>`
    from three solves; every method after that is a superposition. It is a
    snapshot of the solver's model when it was built.

    Attributes
    ----------
    stiffness : numpy.ndarray
        ``(3, 3)`` in-plane stiffness ``A`` of the model in N/mm:
        ``(N_x, N_y, N_xy) = A (eps_x, eps_y, gamma_xy)``, per unit width of
        the gross section, with the laminate held flat.
    pristine_stiffness : numpy.ndarray
        The same for the laminate without porosity or voids.
    thickness, length, width : float
        Of the model, mm.
    failure_criterion : str
        Default criterion of :meth:`results` and :meth:`failure_envelope`
        (the solver's).
    strength_degradation, porosity_degradation : str
        The solver's rules for the degraded strengths and stiffness.
    strength_porosity : str
        Which void content the strengths read, the solver's.
    formulation : str
        Element formulation of the solves.
    delta_T : float or None
        Temperature change from the stress-free state (K) whose residual
        stress every state carries; ``None`` without one.
    """

    stiffness: np.ndarray
    pristine_stiffness: np.ndarray
    thickness: float
    length: float
    width: float
    failure_criterion: str
    strength_degradation: str
    porosity_degradation: str
    formulation: str
    _model: _Model = field(repr=False)
    delta_T: float | None = None
    strength_porosity: str = _DEFAULT_STRENGTH_POROSITY

    # ------------------------------------------------------------------
    # Stiffness
    # ------------------------------------------------------------------

    def _matrix(self, pristine: bool) -> np.ndarray:
        return self.pristine_stiffness if pristine else self.stiffness

    def resultants(self, strain: Sequence[float], *, pristine: bool = False) -> np.ndarray:
        """Stress resultants ``(N_x, N_y, N_xy)`` in N/mm of the laminate
        strain ``(eps_x, eps_y, gamma_xy)``; of the pristine laminate with
        ``pristine``."""
        return self._matrix(pristine) @ _vector3(strain, 'strain')

    def strain(self, resultants: Sequence[float], *, pristine: bool = False) -> np.ndarray:
        """Laminate strain ``(eps_x, eps_y, gamma_xy)`` under the stress
        resultants ``(N_x, N_y, N_xy)`` in N/mm; of the pristine laminate
        with ``pristine``."""
        return np.linalg.solve(self._matrix(pristine), _vector3(resultants, 'resultants'))

    def engineering_constants(self, *, pristine: bool = False) -> dict[str, float]:
        """Effective in-plane constants of the laminate held flat: ``Ex``,
        ``Ey`` and ``Gxy`` in MPa and ``nu_xy``, from the compliance
        ``A^-1`` times the thickness."""
        a = np.linalg.inv(self._matrix(pristine))
        h = self.thickness
        return {'Ex': float(1.0 / (a[0, 0] * h)), 'Ey': float(1.0 / (a[1, 1] * h)),
                'Gxy': float(1.0 / (a[2, 2] * h)), 'nu_xy': float(-a[0, 1] / a[0, 0])}

    def thermal_expansion(self, *, pristine: bool = False) -> np.ndarray:
        """Thermal expansion of the laminate held flat, ``(alpha_x, alpha_y,
        alpha_xy)`` in 1/K (``alpha_xy`` of the engineering shear strain): its
        strain per kelvin when free of resultants. Needs a ``delta_T``."""
        units = self._model.pristine_units if pristine else self._model.units
        if units.thermal is None:
            raise ValueError("The thermal expansion needs the thermal solve: build the "
                             "response with FESolver.in_plane(delta_T=...).")
        return units.thermal.expansion.copy()

    def _state(self, strain: Sequence[float] | None,
               resultants: Sequence[float] | None) -> tuple[np.ndarray, bool]:
        """The laminate strain of a state given by its strain or by its
        resultants, and whether it was given by resultants."""
        if (strain is None) == (resultants is None):
            raise ValueError("Give the state by strain= or by resultants=, one of them.")
        if strain is not None:
            return _vector3(strain, 'strain'), False
        assert resultants is not None
        return self.strain(resultants), True

    def knockdown(self, *, strain: Sequence[float] | None = None,
                  resultants: Sequence[float] | None = None) -> float:
        """Stiffness of the porous model over the pristine laminate's in
        one state.

        At a given ``strain``, the ratio of the strain energies (for one
        strain component, of the moduli). Under given ``resultants``, the
        ratio of the compliances, pristine over porous. ``nan`` for the
        zero state.
        """
        e, by_load = self._state(strain, resultants)
        if not by_load:
            energy = e @ self.stiffness @ e
            reference = e @ self.pristine_stiffness @ e
            return float(energy / reference) if reference != 0.0 else float('nan')
        # Under a given load the porous laminate stretches more: the ratio
        # of the compliances, pristine over porous.
        n = _vector3(resultants, 'resultants')
        compliance = n @ e
        reference = n @ np.linalg.solve(self.pristine_stiffness, n)
        return float(reference / compliance) if compliance != 0.0 else float('nan')

    def summary(self) -> dict[str, Any]:
        """The stiffness as a JSON-ready dict: ``A`` and the engineering
        constants, porous and pristine, and their retention."""
        porous = self.engineering_constants()
        pristine = self.engineering_constants(pristine=True)
        return {
            'thickness_mm': float(self.thickness),
            'plate_mm': [float(self.length), float(self.width)],
            'stiffness': self.stiffness.tolist(),
            'pristine_stiffness': self.pristine_stiffness.tolist(),
            'engineering_constants': porous,
            'pristine_engineering_constants': pristine,
            'retention': {k: porous[k] / pristine[k] for k in ('Ex', 'Ey', 'Gxy')},
            'delta_T_K': self.delta_T,
            'thermal_expansion': None if self.delta_T is None
            else self.thermal_expansion().tolist(),
            'pristine_thermal_expansion': None if self.delta_T is None
            else self.thermal_expansion(pristine=True).tolist(),
        }

    # ------------------------------------------------------------------
    # One combination
    # ------------------------------------------------------------------

    def _rules(self, failure_criterion: str | None,
               strength_degradation: str | None) -> tuple[str, StrengthDegradation]:
        criterion = self.failure_criterion if failure_criterion is None \
            else failure_criterion
        if criterion not in failure.SUPPORTED_FAILURE_CRITERIA:
            raise ValueError(
                f"Unknown failure_criterion {criterion!r}. "
                f"Use one of {list(failure.SUPPORTED_FAILURE_CRITERIA)}.")
        failure._check_criterion_material(criterion, self._model.laminate)
        rule = failure._check_strength_degradation(
            self.strength_degradation if strength_degradation is None
            else strength_degradation)
        return criterion, rule  # type: ignore[return-value]

    def results(self, *, strain: Sequence[float] | None = None,
                resultants: Sequence[float] | None = None,
                failure_criterion: str | None = None,
                strength_degradation: StrengthDegradation | None = None,
                interior_margin: float | None = None) -> FieldResults:
        """The solution of one in-plane state, as :meth:`FESolver.solve
        <porosity_fe.fe.solver.FESolver.solve>` returns one.

        Parameters
        ----------
        strain : sequence of three floats, optional
            The laminate strain ``(eps_x, eps_y, gamma_xy)``, from the
            unloaded laminate (cooled, with a ``delta_T``).
        resultants : sequence of three floats, optional
            The stress resultants ``(N_x, N_y, N_xy)`` in N/mm, instead of
            the strain: the strain that gives them on this model is solved
            for. Uniaxial stress along ``x`` is ``(N_x, 0, 0)``.
        failure_criterion, strength_degradation : str, optional
            Default to the solver's.
        interior_margin : float, optional
            Margin (mm) of the interior failure metrics; the default of
            :meth:`FESolver.solve`.

        Returns
        -------
        FieldResults
            Displacement, stresses, strains and failure metrics of the
            state. ``knockdown`` is :meth:`knockdown` of it,
            ``reaction_forces`` the forces on the gripped faces, and
            ``effective_modulus`` is ``None`` (a combined state has no one
            modulus; see :meth:`engineering_constants`). With a ``delta_T``
            the fields are the total ones, the residual stress is in
            ``residual_stress_local``, and the load factor scales the load
            on top of it, as in :meth:`FESolver.solve`.

        Raises
        ------
        ValueError
            Without exactly one of ``strain`` and ``resultants``, or for a
            value that is not three finite numbers.
        """
        e, _ = self._state(strain, resultants)
        criterion, rule = self._rules(failure_criterion, strength_degradation)
        model = self._model
        units = model.units
        load_stress = np.tensordot(e, units.stress_local, axes=1)
        fields = {'displacement': e @ units.u,
                  'stress_global': np.tensordot(e, units.stress_global, axes=1),
                  'stress_local': load_stress,
                  'strain_global': np.tensordot(e, units.strain_global, axes=1),
                  'strain_local': np.tensordot(e, units.strain_local, axes=1)}
        thermal, dT = units.thermal, self.delta_T
        residual: np.ndarray | None = None
        if thermal is not None:
            assert dT is not None
            residual = dT * thermal.stress_local
            fields = {'displacement': fields['displacement'] + dT * thermal.u,
                      **{name: fields[name] + dT * getattr(thermal, name)
                         for name in fields if name != 'displacement'}}
        stress_local = fields['stress_local']
        metrics = _postprocess.failure_metrics(
            model.mesh, model.laminate, model.void_shape_radii, criterion,
            stress_local=stress_local, load_stress_local=load_stress,
            prestress_local=residual, residual_local=residual,
            interior=_interior_element_mask(model.mesh, interior_margin),
            thermal_only=False, delta_T=dT,
            porosity_degradation=self.porosity_degradation,  # type: ignore[arg-type]
            strength_degradation=rule, strength_porosity=self.strength_porosity)
        return FieldResults(
            displacement=fields['displacement'].reshape(-1, 3),
            stress_global=fields['stress_global'],
            stress_local=stress_local,
            strain_global=fields['strain_global'],
            strain_local=fields['strain_local'],
            delta_T=dT, residual_stress_local=residual,
            residual_max_failure_index=metrics.residual_max_fi,
            cte_local=None if thermal is None else _cte_triple(thermal.alpha_local),
            max_failure_index=metrics.max_fi,
            knockdown=self.knockdown(strain=strain, resultants=resultants),
            per_element_failure_index=metrics.per_element_fi,
            failure_criterion=criterion,
            failure_mode_indices=metrics.mode_indices,
            reaction_forces=(e @ units.reactions).reshape(-1, 3),
            effective_modulus=None,
            first_ply_failure_load_factor=metrics.load_factor,
            formulation=self.formulation,  # type: ignore[arg-type]
            interior_max_failure_index=metrics.interior_max_fi,
            interior_first_ply_failure_load_factor=metrics.interior_load_factor,
            load_factor_basis='mechanical' if thermal is None
            else 'mechanical_with_residual',
            failure_mode_maxima=metrics.mode_maxima,
            per_element_mode_failure_index=metrics.per_element_mode_fi,
            porosity_degradation=self.porosity_degradation,  # type: ignore[arg-type]
            strength_degradation=rule,
            strength_porosity=self.strength_porosity,  # type: ignore[arg-type]
            void_shape_radii=model.void_shape_radii,  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------
    # Envelope
    # ------------------------------------------------------------------

    def _ray_factors(self, pristine: bool, directions: np.ndarray, fixed: np.ndarray,
                     mask: np.ndarray, criterion: str, rule: StrengthDegradation
                     ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Length of each ray of ``directions`` (unit resultants, ``(m, 3)``)
        from the point ``fixed`` at first failure over ``mask``; the
        element that fails; and the ply-local stress there at failure."""
        model = self._model
        mesh = model.pristine_mesh if pristine else model.mesh
        units = model.pristine_units if pristine else model.units
        inverse = np.linalg.inv(self._matrix(pristine))
        ids = getattr(mesh, 'elem_material_ids', None)
        prestress = np.tensordot(inverse @ fixed, units.stress_local, axes=1)
        if units.thermal is not None:
            assert self.delta_T is not None
            prestress = prestress + self.delta_T * units.thermal.stress_local
        # Only the first failure of each ray matters: leave out the elements
        # outside the region.
        outside = np.union1d(np.asarray(mesh.void_elements, dtype=np.intp),
                             np.flatnonzero(~mask))
        strength_Vp = failure.strength_porosity_of(mesh, self.strength_porosity)
        lam = np.empty(len(directions))
        element = np.empty(len(directions), dtype=np.intp)
        states: list[np.ndarray] = []
        for k, direction in enumerate(directions):
            stress = np.tensordot(inverse @ direction, units.stress_local, axes=1)
            lam_e = failure._element_load_factors(
                stress, mesh.porosity, mesh.elements, model.laminate,
                model.void_shape_radii, criterion, outside,
                prestress_local=prestress, minimum_only=True,
                porosity_degradation=self.porosity_degradation,  # type: ignore[arg-type]
                element_material_ids=ids, strength_degradation=rule,
                strength_Vp=strength_Vp)
            lam_e = np.where(mask, lam_e, np.inf)
            element[k] = int(np.argmin(lam_e))
            lam[k] = float(lam_e[element[k]])
            scale = lam[k] if math.isfinite(lam[k]) else 0.0
            states.append(prestress[element[k]] + scale * stress[element[k]])
        return lam, element, states

    def _residual_index(self, pristine: bool, mask: np.ndarray, criterion: str,
                        rule: StrengthDegradation) -> float | None:
        """Highest failure index of the residual stress alone over ``mask``."""
        model = self._model
        mesh = model.pristine_mesh if pristine else model.mesh
        units = model.pristine_units if pristine else model.units
        if units.thermal is None:
            return None
        assert self.delta_T is not None
        index = failure.evaluate_failure(
            self.delta_T * units.thermal.stress_local, mesh.porosity, mesh.elements,
            model.laminate, model.void_shape_radii, criterion, mesh.void_elements,
            porosity_degradation=self.porosity_degradation,  # type: ignore[arg-type]
            element_material_ids=getattr(mesh, 'elem_material_ids', None),
            strength_degradation=rule,
            strength_Vp=failure.strength_porosity_of(mesh, self.strength_porosity))[1]
        return float(np.max(index[mask])) if mask.any() else 0.0

    def _mode(self, element: int, stress_local: np.ndarray, criterion: str,
              rule: StrengthDegradation) -> str | None:
        """Failure mode with the highest index in ``element`` under
        ``stress_local`` (its Gauss-point stresses); ``None`` for a
        criterion that does not separate modes."""
        if criterion == 'tsai_wu':
            return None
        mesh = self._model.mesh
        ids = getattr(mesh, 'elem_material_ids', None)
        strength_Vp = failure.strength_porosity_of(mesh, self.strength_porosity)
        _, _, modes = failure.evaluate_failure(
            stress_local[None], mesh.porosity, mesh.elements[element:element + 1],
            self._model.laminate, self._model.void_shape_radii, criterion,
            porosity_degradation=self.porosity_degradation,  # type: ignore[arg-type]
            element_material_ids=None if ids is None else ids[element:element + 1],
            strength_degradation=rule,
            strength_Vp=None if strength_Vp is None else strength_Vp[element:element + 1])
        named = {k: v for k, v in modes.items()
                 if k != 'max_fi' and v is not None and math.isfinite(v)}
        return max(named, key=named.__getitem__) if named else None

    def failure_envelope(self, plane: Sequence[str] | str = ('Nx', 'Ny'),
                         n_directions: int = 72, *, fixed: float = 0.0,
                         failure_criterion: str | None = None,
                         strength_degradation: StrengthDegradation | None = None,
                         region: Literal['interior', 'all'] = 'interior',
                         interior_margin: float | None = None) -> FailureEnvelope:
        """First-ply-failure envelope over a plane of stress resultants.

        Along each of ``n_directions`` directions of the plane the two
        resultants grow in proportion until the criterion is first met; the
        same is done for the laminate without porosity. The directions are
        the four uniaxial ones and ``n_directions - 4`` spaced evenly along
        the pristine outline (from a coarse first pass), so a long thin
        envelope has points along its whole length. No solve: every
        direction is a superposition of the three unit solutions.

        Parameters
        ----------
        plane : pair of str, or str
            ``('Nx', 'Ny')`` (default), ``('Nx', 'Nxy')`` or
            ``('Ny', 'Nxy')``; also as ``'Nx-Ny'``.
        n_directions : int
            Directions around the plane, at least 8, the four uniaxial ones
            included.
        fixed : float
            Keyword-only. The third resultant, held constant in N/mm while
            the two of the plane grow (default 0).
        failure_criterion, strength_degradation : str, optional
            Default to the solver's.
        region : {'interior', 'all'}
            Elements the first failure is taken over: those at least
            ``interior_margin`` from the lateral faces (default, the rule
            of the interior metrics of :meth:`FESolver.solve`) or every
            element. A mesh without interior elements uses every element,
            and the envelope says so in :attr:`FailureEnvelope.region`.
        interior_margin : float, optional
            Margin in mm of ``'interior'``.

        Returns
        -------
        FailureEnvelope

        Raises
        ------
        ValueError
            For an unknown plane, criterion, rule or region, fewer than 8
            directions, or a ``fixed`` that is not a finite number.
        """
        pair = _plane(plane)
        if isinstance(n_directions, bool) or not isinstance(n_directions, (int, np.integer)) \
                or n_directions < _MIN_DIRECTIONS:
            raise ValueError(
                f"n_directions must be an integer >= {_MIN_DIRECTIONS}, "
                f"got {n_directions!r}.")
        if isinstance(fixed, bool) or not isinstance(fixed, (int, float, np.number)) \
                or not math.isfinite(float(fixed)):
            raise ValueError(f"fixed must be a finite resultant in N/mm, got {fixed!r}.")
        if region not in ENVELOPE_REGIONS:
            raise ValueError(
                f"Unknown region {region!r}. Use one of {list(ENVELOPE_REGIONS)}.")
        criterion, rule = self._rules(failure_criterion, strength_degradation)
        model = self._model
        mesh = model.mesh

        mask = np.ones(mesh.n_elements, dtype=bool)
        used: str = 'all'
        if region == 'interior':
            interior = _interior_element_mask(mesh, interior_margin)
            if interior.any():
                mask, used = interior, 'interior'

        columns = [IN_PLANE_RESULTANTS.index(name) for name in pair]
        third = next(i for i in range(3) if i not in columns)
        offset = np.zeros(3)
        offset[third] = float(fixed)

        def rays(angle: np.ndarray) -> np.ndarray:
            unit = np.zeros((angle.size, 3))
            unit[:, columns[0]] = np.cos(angle)
            unit[:, columns[1]] = np.sin(angle)
            # Exact zeros on the axes, not cos(pi / 2).
            unit[np.abs(unit) < 1e-15] = 0.0
            return unit

        def factors(pristine: bool, unit: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
            return self._ray_factors(pristine, unit, offset, mask, criterion, rule)

        if rule == 'empirical':
            _postprocess._warn_if_extrapolated(mesh)
        # The four uniaxial rays first: the axis points, and the size of the
        # envelope along each axis, which spaces the other directions.
        axis_names = [f"{sign}{name}" for name in pair for sign in '+-']
        axis_rays = rays(np.array([0.0, np.pi, 0.5 * np.pi, 1.5 * np.pi]))
        axis_lam, _, _ = factors(False, axis_rays)
        axis_lam0 = axis_lam.copy() if model.is_pristine else factors(True, axis_rays)[0]
        axes: dict[str, dict[str, float]] = {}
        for j, name in enumerate(axis_names):
            load, load0 = float(axis_lam[j]), float(axis_lam0[j])
            axes[name] = {
                'load': load, 'pristine_load': load0,
                'retention': load / load0 if math.isfinite(load) and load0 > 0.0
                and math.isfinite(load0) else float('nan')}

        def extent(pair_of_rays: np.ndarray) -> float:
            size = pair_of_rays[np.isfinite(pair_of_rays) & (pair_of_rays > 0.0)]
            return float(size.mean()) if size.size else 1.0

        # Directions spaced evenly along the outline, not by angle: evenly
        # spaced angles leave a long thin envelope (a unidirectional ply's,
        # or a laminate's along Nx = Ny) with hardly a point along its
        # length, and the drawn outline then cuts its corners. A coarse
        # pass on the pristine laminate, in the plane scaled by the
        # envelope's extent along each axis, gives the outline to space
        # them on; the four uniaxial directions are always among them.
        size = np.array([extent(axis_lam0[:2]), extent(axis_lam0[2:])])
        n_spaced = int(n_directions) - 4
        coarse_phase = 2.0 * np.pi * np.arange(max(n_spaced, 16)) / max(n_spaced, 16)
        coarse_angle = np.arctan2(size[1] * np.sin(coarse_phase),
                                  size[0] * np.cos(coarse_phase))
        coarse_rays = rays(coarse_angle)
        coarse_lam = factors(True, coarse_rays)[0]
        outline = np.where(np.isfinite(coarse_lam), coarse_lam, 0.0)[:, None] \
            * coarse_rays[:, columns] / size
        closed = np.vstack([outline, outline[:1]])
        chord = np.hypot(*np.diff(closed, axis=0).T)
        if chord.sum() > 0.0:
            along = np.concatenate([[0.0], np.cumsum(chord)])
            target = along[-1] * (np.arange(n_spaced) + 0.5) / n_spaced
            spaced = np.column_stack([np.interp(target, along, closed[:, j])
                                      for j in range(2)]) * size
            spaced_angle = np.arctan2(spaced[:, 1], spaced[:, 0])
        else:
            # No outline to follow (the fixed resultant alone fails it):
            # evenly around the plane, between the axes.
            spaced_angle = 2.0 * np.pi * (np.arange(n_spaced) + 0.5) / n_spaced
        angles = np.unique(np.round(np.concatenate([
            spaced_angle % (2.0 * np.pi),
            [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]]), 12))
        directions = rays(angles)

        lam, element, states = factors(False, directions)
        lam0 = lam.copy() if model.is_pristine else factors(True, directions)[0]
        residual_index = [self._residual_index(pristine, mask, criterion, rule)
                          for pristine in (False, True)]
        if residual_index[0] is not None and residual_index[0] >= 1.0:
            logger.warning(
                "The residual stress of delta_T = %g K alone meets the %s criterion "
                "(failure index %.3g): the envelope is a point.", self.delta_T,
                criterion, residual_index[0])
        finite = np.where(np.isfinite(lam), lam, np.nan)
        finite0 = np.where(np.isfinite(lam0), lam0, np.nan)
        points = offset + finite[:, None] * directions
        points0 = offset + finite0[:, None] * directions
        return FailureEnvelope(
            plane=pair, fixed=float(fixed), angles=angles,
            resultants=points, pristine_resultants=points0,
            load_factors=lam, pristine_load_factors=lam0,
            strains=np.linalg.solve(self.stiffness, points.T).T,
            governing_element=element,
            governing_ply=np.asarray(mesh.elem_ply_ids)[element],
            governing_ply_angle=np.asarray(mesh.ply_angles, dtype=float)[element],
            governing_mode=tuple(self._mode(int(element[k]), states[k], criterion, rule)
                                 for k in range(angles.size)),
            axes=axes, criterion=criterion, strength_degradation=rule,
            strength_porosity=self.strength_porosity,
            void_shape_radii=self._model.void_shape_radii,  # type: ignore[arg-type]
            porosity_degradation=self.porosity_degradation, region=used,
            thickness=self.thickness, delta_T=self.delta_T,
            residual_failure_index=residual_index[0],
            pristine_residual_failure_index=residual_index[1])


def lamina_cte(fe_solver: FESolver) -> np.ndarray:
    """The lamina CTE vector of the solver's material, or one row per
    material of its ply stack."""
    if fe_solver.ply_stack is None:
        return fe_solver.material.cte_vector()
    return np.stack([m.cte_vector() for m in fe_solver.ply_stack.materials])


def _cte_triple(alpha_local: np.ndarray) -> tuple[float, float, float] | None:
    """``FieldResults.cte_local``: the lamina CTEs, ``None`` for a ply stack
    whose materials' CTEs differ."""
    alpha = np.atleast_2d(np.asarray(alpha_local, dtype=float))
    if not np.all(alpha == alpha[0]):
        return None
    return float(alpha[0, 0]), float(alpha[0, 1]), float(alpha[0, 2])


def in_plane_response(fe_solver: FESolver, /, *, delta_T: float | None = None,
                      solver: Literal['direct', 'cg', 'minres'] = 'direct',
                      rtol: float = 1e-9) -> InPlaneResponse:
    """The response of ``fe_solver``'s model to in-plane laminate strains.

    Solves the three unit strains on the model and on the same laminate
    without porosity or voids (the reference of the knockdown and of the
    pristine envelope), each set on one factorization; the pristine one is
    freed before the porous one is built. See :class:`InPlaneResponse` and
    the module docstring for what the model is.

    Parameters
    ----------
    fe_solver : FESolver
        The model: any coupon mesh, a hybrid
        :class:`~porosity_fe.PlyStack` included.
    delta_T : float, optional
        Temperature change from the stress-free state in K, negative for a
        cool-down: its residual stress is then in every result and envelope
        (see the module docstring). Needs the lamina CTEs and one element
        layer per ply, as in :meth:`FESolver.solve`. Never inferred.
    solver : {'direct', 'cg', 'minres'}
        Linear solver, as in :meth:`FESolver.solve`.
    rtol : float
        Tolerance of an iterative solver.

    Raises
    ------
    ValueError
        For a mesh with a delamination (the in-plane model has no crack
        faces to open or close); with ``delta_T``, for a material without
        CTEs or element layers that merge plies.
    """
    mesh = fe_solver.mesh
    mesh._require_current()
    if _knockdown._is_delaminated(mesh):
        raise ValueError(
            "The in-plane response has no delamination: a crack between "
            "plies does not change a flat laminate's in-plane response, and "
            "this model cannot open or close it. Use a mesh without "
            "delaminations.")
    laminate = fe_solver._laminate
    dT = _check_delta_T('in_plane', delta_T, laminate)
    alpha_local: np.ndarray | None = None
    if dT is not None:
        _thermal.check_layup_for_thermal(mesh, fe_solver.material, fe_solver.formulation,
                                         False, held_flat=True)
        alpha_local = lamina_cte(fe_solver)
    is_pristine = not np.any(np.asarray(mesh.porosity, dtype=float) > 0.0) \
        and np.size(mesh.void_elements) == 0

    pristine_mesh = mesh if is_pristine else _knockdown._pristine_mesh(mesh)
    pristine_units: _UnitStates | None = None
    if not is_pristine:
        # Before the porous model is factorized, so one factorization is
        # alive at a time; the solver's own cached ones give way to it.
        assembler = GlobalAssembler(pristine_mesh, laminate, fe_solver.porosity_field,
                                    formulation=fe_solver.formulation,
                                    porosity_degradation=fe_solver.porosity_degradation)
        cache: OrderedDict[bytes, tuple] = OrderedDict()
        system = functools.partial(
            free_dof_system, cache, max_entries=1,
            memory_budget=fe_solver._memory_budget(),
            held_bytes=fe_solver._held_bytes(),
            evictable=(fe_solver._lu_cache, fe_solver._contact_lu_cache))
        ties0 = _mesh_ties(pristine_mesh)
        pristine_units = _unit_states(
            assembler.stiffness(), assembler.element_batch(), pristine_mesh,
            BoundaryHandler(pristine_mesh),
            functools.partial(solve_constrained, system=system, ties=ties0,
                              solver=solver, rtol=rtol), ties0, alpha_local)
        cache.clear()
        del assembler, system

    units = _unit_states(
        fe_solver.assembler.stiffness(), fe_solver.assembler.element_batch(), mesh,
        fe_solver.bc_handler,
        functools.partial(fe_solver._solve_constrained, solver=solver, rtol=rtol),
        _mesh_ties(mesh), alpha_local)
    if pristine_units is None:
        pristine_units = units
    return InPlaneResponse(
        stiffness=units.stiffness, pristine_stiffness=pristine_units.stiffness,
        thickness=float(mesh.L_z), length=float(mesh.L_x), width=float(mesh.L_y),
        failure_criterion=fe_solver.failure_criterion,
        strength_degradation=fe_solver.strength_degradation,
        porosity_degradation=fe_solver.porosity_degradation,
        formulation=fe_solver.formulation,
        _model=_Model(
            mesh=mesh, pristine_mesh=pristine_mesh, laminate=laminate,
            void_shape_radii=fe_solver.porosity_field.void_shape_radii,
            units=units, pristine_units=pristine_units, is_pristine=is_pristine),
        delta_T=dT, strength_porosity=fe_solver.strength_porosity)


def save_failure_envelope_to_json(envelope: FailureEnvelope,
                                  filename: str | os.PathLike, *,
                                  response: InPlaneResponse | None = None) -> None:
    """Write a :class:`FailureEnvelope` as a ``porosity-fe.failure-envelope``
    JSON (:data:`~porosity_fe.FORMAT_FAILURE_ENVELOPE`): its
    :meth:`~FailureEnvelope.summary` under ``failure_envelope`` and, with
    ``response``, the in-plane stiffness it came from
    (:meth:`InPlaneResponse.summary`) under ``in_plane``. Standard JSON: a
    value that is not finite is written as ``null``.
    """
    payload: dict[str, Any] = {'failure_envelope': envelope.summary()}
    if response is not None:
        payload['in_plane'] = response.summary()
    _write_json(_wrap_envelope(FORMAT_FAILURE_ENVELOPE, dict(_UNITS_FAILURE_ENVELOPE),
                               payload), Path(filename))
