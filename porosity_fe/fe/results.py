"""FE field results: the :class:`FieldResults` dataclass.

:meth:`FESolver.solve <porosity_fe.fe.solver.FESolver.solve>` returns one.
Split out of ``fe/solver.py`` (IMPROVEMENT_PLAN 5.1);
:mod:`porosity_fe.fe.solver` re-exports it, so
``from porosity_fe.fe.solver import FieldResults`` keeps working.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .._types import (
    _DEFAULT_STRENGTH_DEGRADATION,
    _DEFAULT_STRENGTH_POROSITY,
    PorosityDegradation,
    StrengthDegradation,
    StrengthPorosity,
)
from ..homogenization import _DEFAULT_POROSITY_DEGRADATION
from ..materials import MaterialProperties
from ..mesh import CompositeMesh
from ..ply_stack import PlyStack
from ..results import FailureResult
from .element import _DEFAULT_FORMULATION
from .export import write_vtk, write_vtu
from .interlaminar import (
    DelaminationOnset,
    InterfaceTractions,
    OnsetCriterion,
    delamination_onset,
    interface_tractions,
)
from .recovery import NodalAverage, extrapolate_to_nodes
from .vcct import CrackFront, vcct_energy_release_rates

if TYPE_CHECKING:
    from ..uq import FractureLoadFactorBand


@dataclass(frozen=True, slots=True)
class FieldResults:
    """Results from a finite element solve.

    Attributes
    ----------
    displacement : np.ndarray
        Shape (n_nodes, 3) nodal displacements.
    stress_global : np.ndarray
        Shape (n_elem, n_gp, 6) stress in global coordinates.
    stress_local : np.ndarray
        Shape (n_elem, n_gp, 6) stress in local (material) coordinates.
    strain_global : np.ndarray
        Shape (n_elem, n_gp, 6) strain in global coordinates.
    strain_local : np.ndarray
        Shape (n_elem, n_gp, 6) strain in local coordinates.
    max_failure_index : float
        Maximum failure index across all Gauss points (criterion-dependent).
    knockdown : float
        Stiffness knockdown factor: porous over pristine structural
        stiffness from a pristine reference solve of the same mesh (``E_x``
        or ``G_xy`` ratio; beam-stiffness ratio for ILSS and flexure).
        Exactly 1.0 for a mesh without porosity, voids or delamination;
        NaN for a thermal-only solve and at a zero mechanical load, where
        no stiffness is measured (``effective_modulus`` is ``None`` then).
    per_element_failure_index : np.ndarray or None
        Shape (n_elem,) max-over-Gauss-point failure index per element.
        Optional (defaults to ``None`` for back-compatibility with callers
        that construct ``FieldResults`` directly); populated by
        ``FESolver.solve`` and consumed by the VTK export so failure
        hot-spots can be sliced in ParaView.
    failure_criterion : str
        Which failure criterion was used to produce ``max_failure_index`` and
        ``per_element_failure_index``. One of ``'tsai_wu'`` (default for
        back-compat), ``'hashin'``, ``'max_stress'``, or ``'larc04'``.
    failure_mode_indices : dict or None
        Per-mode breakdown **at the Gauss point of the maximum failure
        index** (not each mode's own maximum, see
        :attr:`failure_mode_maxima`), with keys ``'fiber_t'``,
        ``'fiber_c'``, ``'matrix_t'``, ``'matrix_c'``, ``'shear'``,
        ``'delamination'`` (plus ``'max_fi'``). For Tsai-Wu the per-mode
        entries are ``NaN`` (the polynomial does not separate modes;
        ``null`` in the JSON export); for ``max_stress`` the unused entries
        are zero. Lets the GUI and JSON exporter report the governing
        failure mode, not just severity.
    reaction_forces : np.ndarray or None
        Shape (n_nodes, 3) nodal reaction forces (N): ``K u - F`` at the
        constrained DOFs and exactly zero at the free DOFs. A load applied
        at a constrained DOF is carried by the support and enters its
        reaction with the opposite sign. Summed over a loaded face they
        give the resultant the boundary conditions apply.
    effective_modulus : float or None
        Homogenized modulus of the specimen (MPa). For the displacement-
        controlled modes, ``E_x`` for ``'compression'`` / ``'tension'``
        and ``G_xy`` for ``'shear'``, from the strain energy
        ``u^T K u / (strain^2 * V)``. For ``'flexure_3pt'`` /
        ``'flexure_4pt'``, the flexural modulus ``E_f`` from the mid-span
        deflection ``delta`` with the transverse shear deflection taken
        out (Timoshenko beam theory)::

            delta / P = a (3 L^2 - 4 a^2) / (48 E_f I) + a / (2 b K_s)

        with ``I = b h^3 / 12``, support span ``L``, shear span ``a``
        (``L / 2`` three-point, ``(L - load_span) / 2`` four-point) and
        ``K_s`` the laminate transverse shear stiffness per unit width
        (``(5/6) G_13 h`` for a UD beam); see the finite-element theory
        page. Comparable with the classical-lamination-theory ``E_f``
        (:func:`~porosity_fe.compute_degraded_clt_flexural_modulus`).
        ``None`` for ``'ilss'``: at the short-beam span of four
        thicknesses about half the deflection is shear and the contact
        indentation is not negligible, so a flexural modulus would mostly
        measure the shear correction (use ``'flexure_3pt'`` on a
        :meth:`~porosity_fe.CompositeMesh.for_flexure` specimen for
        ``E_f``). ``None`` for ``'thermal'`` too.
    first_ply_failure_load_factor : float or None
        Multiplier on the applied load at which ``failure_criterion`` first
        reaches 1 at any Gauss point of a non-void element (linear
        scaling); the margin of safety is this value minus 1. ``inf`` if no
        point is stressed.
    formulation : str
        Element formulation of the solve, ``'hex8i'`` (default, also for
        callers that construct ``FieldResults`` directly) or ``'hex8'``;
        see :class:`FESolver`.
    porosity_degradation : {'long_voids', 'diluted', 'isotropic', 'directional'}
        Porosity degradation mapping of the solve
        (``FESolver(..., porosity_degradation=...)``; see
        :data:`porosity_fe.PorosityDegradation`): ``'long_voids'`` (default,
        also for callers that construct ``FieldResults`` directly),
        ``'diluted'``, ``'isotropic'`` or ``'directional'``. The stiffness, the failure indices and
        the load factors of the solve follow it, and so does
        :meth:`delamination_onset` unless given another mapping.
    strength_degradation : {'empirical', 'stiffness'}
        Rule of the degraded ply strengths of the solve
        (``FESolver(..., strength_degradation=...)`` or the keyword of
        :meth:`FESolver.solve <porosity_fe.fe.solver.FESolver.solve>`; see
        :data:`porosity_fe.StrengthDegradation`): ``'empirical'`` (default,
        also for callers that construct ``FieldResults`` directly), the
        calibrated Judd-Wright law of each strength's mode at the element's
        void content, or ``'stiffness'``, the square root of the stiffness
        retention. The failure indices and the
        first-ply-failure load factors follow it, and so does
        :meth:`delamination_onset` unless given another rule; the
        stiffness, the stresses and the fracture quantities do not depend
        on it.
    strength_porosity : {'element', 'ply'}
        Which void content those strengths read
        (``FESolver(..., strength_porosity=...)``; see
        :data:`porosity_fe.StrengthPorosity`).
    void_shape_radii : tuple of 3 float, or None
        The void shape the porosity field was given; ``None`` when it was given
        none, and the stiffness rule took the shape it was checked with.
    delta_T : float or None
        Temperature change from the stress-free state (K) of a thermal
        (``loading='thermal'``) or combined (mechanical with ``delta_T=``)
        solve; ``None`` for a purely mechanical solve.
    residual_stress_local : np.ndarray or None
        Shape (n_elem, n_gp, 6) ply-local thermal residual stress of the
        free-standing laminate at ``delta_T``, the part of
        :attr:`stress_local` that does not scale with the mechanical load.
        ``None`` without ``delta_T``.
    residual_max_failure_index : float or None
        Maximum failure index of the residual stress alone (``None``
        without ``delta_T``). At or above 1 the laminate fails on cool-down
        and :attr:`first_ply_failure_load_factor` is 0.
    interior_max_failure_index : float or None
        Maximum failure index over the interior elements, whose centroids
        lie at least ``interior_margin`` from every lateral face
        (``x``/``y``; by default ``max(h, 2 element widths)`` with ``h``
        the laminate thickness). It leaves out the free-edge singularity
        that makes the domain maximum mesh-dependent under thermal load.
        For ``'ilss'`` the interior is the two shear spans of the
        short-beam specimen instead: at least ``interior_margin`` (default
        ``h / 2``) from both support lines, the edges of the loading band
        and the side faces, so the contact stresses under the nose and at
        the supports are left out
        (:func:`porosity_fe.fe.short_beam.interior_element_mask`). For
        ``'flexure_3pt'`` and ``'flexure_4pt'`` it is the span between
        the supports, at least ``interior_margin`` (default ``h / 2``)
        from the side faces and, in the ``x``-``z`` plane, from each
        support line and load band, so the bending stress at mid-span
        stays in (:func:`porosity_fe.fe.flexure.interior_element_mask`).
        ``None`` when no element is that far from the edges.
    interior_first_ply_failure_load_factor : float or None
        :attr:`first_ply_failure_load_factor` over the interior elements
        only; ``None`` when there are none.
    load_factor_basis : str
        What :attr:`first_ply_failure_load_factor` multiplies:
        ``'mechanical'`` (default; the applied load), ``'delta_T'``
        (``loading='thermal'``: the temperature change, so the critical
        change is ``factor * delta_T``) or ``'mechanical_with_residual'``
        (the applied load, with the residual stress held fixed).
    cte_local : tuple of float or None
        Lamina CTEs ``(alpha_1, alpha_2, alpha_3)`` (1/K) used with
        ``delta_T``; ``None`` without it, and for a
        :class:`~porosity_fe.PlyStack` whose materials' CTEs differ (each
        is the material's own).
    failure_mode_maxima : dict or None
        Maximum over the whole model of each separate mode of the
        ``'hashin'``, ``'max_stress'`` and ``'larc04'`` criteria (keys as
        :attr:`failure_mode_indices` without ``'max_fi'``), so a mode that
        does not govern is still visible. The ``'delamination'`` entry is
        the stress-based delamination-initiation index: Hashin's
        interlaminar mode evaluated at the ply Gauss points, which sit
        inside the plies, not on the interfaces. The growth of an explicit
        delamination is in :attr:`crack_front` instead. ``None`` for Tsai-Wu,
        which does not separate modes.
    per_element_mode_failure_index : dict or None
        Per-element maximum over the Gauss points of each mode, one
        ``(n_elem,)`` array per key of :attr:`failure_mode_maxima`
        (written to the VTK/VTU exports as ``failure_index_<mode>``);
        ``None`` for Tsai-Wu.
    crack_front : CrackFront or None
        Virtual-crack-closure table of the delamination front of a mesh
        with an explicit :class:`~porosity_fe.Delamination`: per front node
        its coordinates, frame, ``Delta_a`` and tributary width, ``G_I``,
        ``G_II``, ``G_III``, ``G_T`` (N/mm), the mode mixity ``psi`` and,
        when the material has toughness data, the mixed-mode toughness
        ``G_c``, knocked down by the porosity ``Vp`` at the node
        (:class:`~porosity_fe.ToughnessKnockdown`; the law and the
        ``toughness_uncalibrated`` flag are on the table), and the critical
        load factor ``lambda_c``
        (:func:`~porosity_fe.vcct_energy_release_rates`). At the applied
        state, thermal residual included; a combined solve keeps the
        mechanical and the residual part as ``crack_front.parts``, so
        :meth:`fracture_load_factor_uncertainty` can re-evaluate the load
        factor without a solve. ``None`` without a delaminated node pair.
    fracture_load_factor : float or None
        Smallest ``lambda_c`` over the front: the multiplier on the load
        named by :attr:`load_factor_basis` at which the delamination starts
        to grow (Benzeggagh-Kenane criterion,
        :func:`~porosity_fe.fracture_load_factors`); ``inf`` when the load
        releases no energy at the front. ``None`` without a front or
        without toughness data (``MaterialProperties.G_Ic``, ``G_IIc``,
        ``bk_eta``).
    fracture_governing_node : int or None
        Original node id of the front node with the smallest ``lambda_c``
        (``None`` when :attr:`fracture_load_factor` is ``None`` or
        infinite).
    interior_fracture_load_factor : float or None
        Smallest ``lambda_c`` over the **interior** front nodes, those at
        least the lateral margin from every lateral face (``x`` / ``y``;
        ``FESolver.solve(interior_margin=...)``, default ``max(h, 2 element
        widths)`` per direction, the rule of
        :attr:`interior_max_failure_index`). At a lateral face, the side
        face of a fracture specimen or a coupon edge a delamination
        reaches, the energy release rate is mesh dependent and
        :attr:`fracture_load_factor`, the conservative minimum, usually
        sits there; the interior value is the one that converges under
        refinement (issue #227). ``inf`` when no interior node is driven;
        ``None`` without toughness data or without an interior front node.
    interior_fracture_governing_node : int or None
        Original node id of the interior front node with the smallest
        ``lambda_c`` (``None`` when :attr:`interior_fracture_load_factor`
        is ``None`` or infinite).
    interface_forces : np.ndarray or None
        ``(n_pairs, 3)`` force (N, global axes) the lower crack face exerts
        on the upper one at every duplicated interface node pair
        (:meth:`CompositeMesh.interface_node_pairs` order): the tie force of
        a bonded pair, the normal contact force of a pair in contact, zero
        for an open pair. ``None`` without duplicated interface nodes.
    crack_contact : bool or None
        Whether crack-face contact was enforced (``FESolver.solve(...,
        crack_contact=...)``); ``None`` without a delaminated node pair.
    contact_iterations : int or None
        Linear solves of the contact active-set loop (1 when no crack-face
        pair came into contact); ``None`` when contact was not enforced.
    contact_pairs : int or None
        Delaminated node pairs in contact at the solution; ``None`` when
        contact was not enforced.
    contact_converged : bool or None
        Whether the contact active set settled within the iteration cap
        (a warning is logged when it did not); ``False`` too when the set
        cycled and the loop stopped early on the cycle's set with the
        fewest pairs in contact; ``None`` when contact was not enforced.
    load_point_compliance : float or None
        Load-point compliance ``C = (F . u) / P^2`` (mm/N) of the fracture
        tests ('dcb', 'enf', 'mmb'), with ``F`` the applied nodal forces,
        ``u`` the mechanical displacement and ``P`` the applied load: the
        displacement of the load point per unit load that does work with
        ``P``. For the DCB it is the opening of the two hinge lines over the
        hinge load, for the ENF the mid-span deflection over the load, for
        the MMB the displacement of the lever's load point (rigid lever)
        over the lever load. Feed it to
        :func:`~porosity_fe.compliance_calibration` at several crack lengths
        for the data reduction of the test standards. ``None`` for the other
        loading modes and at zero load.

    Notes
    -----
    Voigt order for both stress and strain: ``[11, 22, 33, 23, 13, 12]``
    (normals first, then 23 / 13 / 12 shears). The last three strain
    components are **engineering** strain (``gamma_ij = 2 * eps_ij``); the
    last three stress components are the matching shear stresses
    ``[tau_23, tau_13, tau_12]``. Sign convention: tensile normals are
    positive, compressive normals are negative — these arrays are signed
    (unlike the empirical ``failure_stress_MPa`` returned by
    :meth:`EmpiricalSolver.apply_loading`, which is a positive magnitude).
    Use :func:`strain_transformation_3d` / :func:`stress_transformation_3d`
    to rotate these arrays between frames.

    With a thermal load (``delta_T`` set) the stress and displacement
    arrays hold totals, residual plus mechanical (superposed solves, see
    :meth:`FESolver.solve`), and the strains are total strains, what a
    gauge bonded in the stress-free state would read: mechanical strain
    plus the free thermal strain ``alpha delta_T``. ``knockdown`` is
    ``nan`` for ``loading='thermal'``, which has no structural stiffness
    measure.
    """
    displacement: np.ndarray
    stress_global: np.ndarray
    stress_local: np.ndarray
    strain_global: np.ndarray
    strain_local: np.ndarray
    max_failure_index: float
    knockdown: float
    per_element_failure_index: np.ndarray | None = None
    failure_criterion: str = 'tsai_wu'
    failure_mode_indices: dict[str, float] | None = None
    reaction_forces: np.ndarray | None = None
    effective_modulus: float | None = None
    first_ply_failure_load_factor: float | None = None
    formulation: str = _DEFAULT_FORMULATION
    delta_T: float | None = None
    residual_stress_local: np.ndarray | None = None
    residual_max_failure_index: float | None = None
    interior_max_failure_index: float | None = None
    interior_first_ply_failure_load_factor: float | None = None
    load_factor_basis: str = 'mechanical'
    cte_local: tuple[float, float, float] | None = None
    failure_mode_maxima: dict[str, float] | None = None
    per_element_mode_failure_index: dict[str, np.ndarray] | None = None
    crack_front: CrackFront | None = None
    fracture_load_factor: float | None = None
    fracture_governing_node: int | None = None
    interface_forces: np.ndarray | None = None
    crack_contact: bool | None = None
    contact_iterations: int | None = None
    contact_pairs: int | None = None
    contact_converged: bool | None = None
    load_point_compliance: float | None = None
    interior_fracture_load_factor: float | None = None
    interior_fracture_governing_node: int | None = None
    porosity_degradation: PorosityDegradation = _DEFAULT_POROSITY_DEGRADATION
    strength_degradation: StrengthDegradation = _DEFAULT_STRENGTH_DEGRADATION
    strength_porosity: StrengthPorosity = _DEFAULT_STRENGTH_POROSITY
    void_shape_radii: tuple[float, float, float] | None = None

    def __repr__(self) -> str:
        n_nodes = self.displacement.shape[0] if self.displacement is not None else 0
        n_elem = self.stress_global.shape[0] if self.stress_global is not None else 0
        return (f"FieldResults(n_nodes={n_nodes}, n_elements={n_elem}, "
                f"max_FI={self.max_failure_index:.4f}, "
                f"knockdown={self.knockdown:.4f})")

    def summary(self, sigma_pristine: float | None = None,
                model_label: str | None = None) -> FailureResult:
        """Distill the field result into a :class:`FailureResult`.

        Unifies the FE return shape with the empirical solver (#44 item 1)
        so callers can treat the two solver outputs polymorphically.

        Parameters
        ----------
        sigma_pristine : float, optional
            Pristine reference stress (MPa) used to compute
            ``failure_stress = knockdown * sigma_pristine``. If ``None``
            (default), the ``failure_stress`` field is set to
            ``knockdown`` itself (unit knockdown — the bare ratio); pass
            the loading-mode-specific pristine strength
            (``material.sigma_1c`` for compression, ``material.tau_ilss``
            for ILSS, etc.) to get a meaningful magnitude.
        model_label : str, optional
            Label used for the ``model`` field. Defaults to
            ``f"fe_{self.failure_criterion}"`` so the FE summary is
            self-describing and distinguishable from the empirical labels.

        Returns
        -------
        FailureResult
            Unified summary with the FE ``knockdown`` (``nan`` for
            ``loading='thermal'``, passed through), derived
            ``failure_stress``, FE-criterion-tagged ``model`` and a
            ``details`` dict carrying ``max_failure_index``,
            ``failure_criterion``, ``failure_mode_indices``,
            ``formulation``, ``porosity_degradation`` and
            ``strength_degradation`` for
            downstream consumers that need the richer field-result data,
            and the delamination keys (``fracture_load_factor``,
            ``fracture_governing_node``, ``fracture_governing_psi``,
            ``fracture_governing_G_T``, ``crack_front_max_G_T``,
            ``crack_contact``, ``contact_iterations``, ``contact_pairs``,
            ``contact_converged``, ``toughness_knockdown``: the
            description of the porosity-toughness law, and
            ``toughness_uncalibrated``), ``None`` without a delamination
            (the two toughness keys also without toughness data), and
            ``load_point_compliance`` (``None`` except for the fracture
            tests).
        """
        kd = float(self.knockdown)
        sigma_ref = float(sigma_pristine) if sigma_pristine is not None else 1.0
        return FailureResult(
            failure_stress=kd * sigma_ref,
            knockdown=kd,
            model=str(model_label) if model_label is not None
            else f"fe_{self.failure_criterion}",
            details={
                'max_failure_index': float(self.max_failure_index),
                'failure_criterion': self.failure_criterion,
                'failure_mode_indices': (
                    dict(self.failure_mode_indices)
                    if self.failure_mode_indices is not None else None
                ),
                'failure_mode_maxima': (
                    dict(self.failure_mode_maxima)
                    if self.failure_mode_maxima is not None else None
                ),
                'first_ply_failure_load_factor': self.first_ply_failure_load_factor,
                'effective_modulus': self.effective_modulus,
                'formulation': self.formulation,
                'porosity_degradation': self.porosity_degradation,
                'strength_degradation': self.strength_degradation,
                'strength_porosity': self.strength_porosity,
                'void_shape_radii': self.void_shape_radii,
                'load_factor_basis': self.load_factor_basis,
                'interior_max_failure_index': self.interior_max_failure_index,
                'interior_first_ply_failure_load_factor':
                    self.interior_first_ply_failure_load_factor,
                'delta_T': self.delta_T,
                'residual_max_failure_index': self.residual_max_failure_index,
                **self._fracture_details(),
                'load_point_compliance': self.load_point_compliance,
            },
        )

    def _fracture_details(self) -> dict:
        """Delamination keys of :meth:`summary` (``None`` values without one)."""
        front = self.crack_front
        row = None if front is None else front.governing
        return {
            'fracture_load_factor': self.fracture_load_factor,
            'fracture_governing_node': self.fracture_governing_node,
            'interior_fracture_load_factor': self.interior_fracture_load_factor,
            'interior_fracture_governing_node': self.interior_fracture_governing_node,
            'fracture_governing_psi': (
                None if row is None else float(front.psi[row])),  # type: ignore[union-attr]
            'fracture_governing_G_T': (
                None if row is None else float(front.G_T[row])),  # type: ignore[union-attr]
            'crack_front_max_G_T': (
                None if front is None or len(front) == 0
                else float(np.max(front.G_T))),
            'crack_contact': self.crack_contact,
            'contact_iterations': self.contact_iterations,
            'contact_pairs': self.contact_pairs,
            'contact_converged': self.contact_converged,
            'toughness_knockdown': (
                None if front is None or front.toughness_knockdown is None
                else front.toughness_knockdown.describe()),
            'toughness_uncalibrated': (
                None if front is None else front.toughness_uncalibrated),
        }

    def energy_release_rates(self, mesh: CompositeMesh) -> CrackFront | None:
        """Recompute the virtual-crack-closure table from these results.

        :func:`~porosity_fe.vcct_energy_release_rates` on
        :attr:`displacement` and :attr:`interface_forces`, without toughness
        (``G_c`` and ``lambda_c`` are ``None``; see
        :func:`~porosity_fe.fracture_load_factors`). Equal to
        :attr:`crack_front` without them.

        Parameters
        ----------
        mesh : CompositeMesh
            The mesh that produced these results, with its delaminations as
            solved.

        Returns
        -------
        CrackFront or None
            ``None`` when the results have no interface forces (no
            duplicated interface nodes) or the mesh has no front.
        """
        if self.interface_forces is None:
            return None
        return vcct_energy_release_rates(mesh, self.displacement,
                                         self.interface_forces)

    def fracture_load_factor_uncertainty(
            self, material: MaterialProperties, *,
            covs: dict[str, float] | None = None,
            spec: dict[str, tuple[str, float]] | None = None,
            n_samples: int = 1000,
            method: str = 'monte_carlo',
            seed: int | None = None,
            percentiles: tuple[float, ...] = (5.0, 50.0, 95.0),
            required_load_factor: float | None = None,
    ) -> FractureLoadFactorBand:
        """Uncertainty band on :attr:`fracture_load_factor` from toughness scatter.

        :func:`~porosity_fe.fracture_load_factor_uncertainty` on this
        solve's front, with the solve's porosity-toughness law
        (``crack_front.toughness_knockdown``), its prestress (the residual
        part of a combined solve, ``crack_front.parts``) and its
        :attr:`load_factor_basis`. No FE solve is run: the analysis is
        linear, so the front's energy release rates do not depend on the
        toughness and ``lambda_c`` is re-evaluated per draw. Nothing
        scatters unless named in ``covs`` or ``spec``.

        Parameters
        ----------
        material : MaterialProperties
            The material of the solve (its toughness ``G_Ic``, ``G_IIc``,
            ``bk_eta`` and optional ``G_IIIc`` are the nominal values).
            A material whose toughness differs from the solve's is
            rejected: the band's nominal value must be this result's
            :attr:`fracture_load_factor`. For a hybrid
            :class:`~porosity_fe.PlyStack`, the material of the plies at
            the front's interface; a front between two materials has no
            single toughness to scatter.
        covs, spec, n_samples, method, seed, percentiles, required_load_factor
            As for :func:`~porosity_fe.fracture_load_factor_uncertainty`:
            the fields that can scatter are ``G_Ic``, ``G_IIc``,
            ``G_IIIc``, ``bk_eta``, ``b_I``, ``b_II`` and ``b_III``.

        Returns
        -------
        FractureLoadFactorBand
            Its ``nominal`` is :attr:`fracture_load_factor`.

        Raises
        ------
        ValueError
            Without a delamination front, without toughness data in the
            solve (no fracture load factor), for a ``material`` that does
            not reproduce the solve's load factor, or for an invalid
            scatter or sampling argument.
        """
        from ..uq import fracture_load_factor_uncertainty

        if isinstance(material, PlyStack):
            raise ValueError(
                "The toughness band scatters one material's toughness: pass "
                "the material of the plies at the front's interface, not the "
                "PlyStack.")
        front = self.crack_front
        if front is None:
            raise ValueError(
                "These results have no delamination front: the uncertainty "
                "band needs a mesh with an explicit Delamination.")
        if front.lambda_c is None or front.toughness_knockdown is None:
            raise ValueError(
                "These results have no fracture load factor: the solve had no "
                "toughness data (MaterialProperties.G_Ic, G_IIc, bk_eta), so "
                "there is no load factor to put a band on.")
        moving, fixed = front.parts if front.parts is not None else (front, None)
        band = fracture_load_factor_uncertainty(
            moving, material, prestress=fixed,
            toughness_knockdown=front.toughness_knockdown, covs=covs, spec=spec,
            n_samples=n_samples, method=method, seed=seed, percentiles=percentiles,
            required_load_factor=required_load_factor,
            load_factor_basis=self.load_factor_basis)
        own = self.fracture_load_factor
        same = (own is not None and band.nominal == own) or (
            own is not None and np.isfinite(own) and np.isfinite(band.nominal)
            and abs(band.nominal - own) <= 1e-9 * abs(own))
        if not same:
            raise ValueError(
                f"material does not reproduce this solve's fracture load factor "
                f"({own!r}; the material gives {band.nominal!r}): pass the "
                f"material of the solve, whose toughness the band is centred on.")
        return band

    def interface_tractions(self, mesh: CompositeMesh, *,
                            interfaces: Iterable[int] | None = None
                            ) -> InterfaceTractions:
        """Interlaminar traction at the ply interfaces, from both sides.

        :func:`~porosity_fe.interface_tractions` on these results: the
        traction ``(tau_xz, tau_yz, sigma_zz)`` extrapolated to every ply
        interface that is a node layer from the element layer below and the
        one above, their average and their jump.

        Parameters
        ----------
        mesh : CompositeMesh
            The mesh that produced these results.
        interfaces : iterable of int, optional
            Only these interfaces; default all that are node layers.

        Returns
        -------
        InterfaceTractions
            One row per interface node.
        """
        return interface_tractions(self, mesh, interfaces=interfaces)

    def delamination_onset(self, mesh: CompositeMesh,
                           material: MaterialProperties | PlyStack, *,
                           criterion: OnsetCriterion = 'brewer_lagace',
                           x_avg: float | None = None,
                           Zc: float | None = None,
                           interfaces: Iterable[int] | None = None,
                           interior_margin: float | None = None,
                           void_shape_radii: tuple | None = None,
                           porosity_degradation: PorosityDegradation | None = None,
                           strength_degradation: StrengthDegradation | None = None,
                           ) -> DelaminationOnset:
        """Stress-based delamination onset at the ply interfaces.

        :func:`~porosity_fe.delamination_onset` on these results: the
        Brewer-Lagace (or Ye) quadratic criterion on the interface traction
        averaged over ``x_avg`` (default one ply thickness), with
        porosity-degraded strengths, and the onset load factor. The
        arguments are those of :func:`~porosity_fe.delamination_onset`.
        ``porosity_degradation`` and ``strength_degradation`` default to
        the solve's, :attr:`porosity_degradation` and
        :attr:`strength_degradation`.

        Returns
        -------
        DelaminationOnset
            Per-node onset index and load factor, the critical interface
            and location, and the interior variant.
        """
        return delamination_onset(
            self, mesh, material, criterion=criterion, x_avg=x_avg, Zc=Zc,
            interfaces=interfaces, interior_margin=interior_margin,
            void_shape_radii=void_shape_radii,
            porosity_degradation=porosity_degradation,
            strength_degradation=strength_degradation)

    def to_vtk(self, mesh: CompositeMesh,
               filename: str | os.PathLike) -> None:
        """Write the hex mesh and per-element FE fields to a legacy ASCII VTK
        file (``UNSTRUCTURED_GRID``) for inspection in ParaView / VisIt / PyVista.

        The writer is dependency-free: it emits the legacy VTK 3.0 ASCII
        format by hand. The 8-node hex connectivity already stored in
        ``mesh.elements`` follows the standard VTK hexahedron ordering
        (bottom face CCW then top face CCW, see ``_NODE_COORDS_REF``), so the
        cells are written verbatim with cell type 12 (``VTK_HEXAHEDRON``).

        Point data
        -----------
        - ``displacement`` (3-vector), and the scalars ``porosity``,
          ``stiffness_reduction``, ``ply_id`` if present on the mesh.

        Cell data
        ---------
        - element-averaged ``von_mises`` and the six global stress
          (``sigma_xx`` .. ``tau_xy``) and strain (``eps_xx`` .. ``gamma_xy``)
          components (Gauss points reduced by mean),
        - ``failure_index`` (max-over-GP per element of the solve's
          criterion, if available) and its legacy alias ``tsai_wu_index``
          (the same array whatever the criterion),
        - for every criterion but Tsai-Wu, ``failure_index_<mode>``
          per mode (``fiber_t``, ``fiber_c``, ``matrix_t``, ``matrix_c``,
          ``shear``, ``delamination``),
        - ``Vp_elem`` (mean nodal porosity over the 8 corners),
        - ``ply_id``, ``ply_angle_deg``, ``is_void`` and ``knockdown`` where
          available (``knockdown`` only when finite: it is ``nan`` for
          ``loading='thermal'``),
        - with a thermal load, the element-mean ply-local residual stress
          ``residual_sigma_11_local``, ``residual_sigma_22_local`` and
          ``residual_tau_12_local``.

        Parameters
        ----------
        mesh : CompositeMesh
            The mesh that produced these results (supplies geometry,
            connectivity, porosity and ply metadata).
        filename : str or os.PathLike
            Output ``.vtk`` file path. ``pathlib.Path`` objects are accepted.

        See Also
        --------
        to_vtu : Binary VTK XML, smaller and faster, with recovered nodal
            stress and strain.
        """
        write_vtk(self, mesh, filename)

    def to_vtu(self, mesh: CompositeMesh, filename: str | os.PathLike, *,
               precision: Literal['float64', 'float32'] = 'float64',
               encoding: Literal['raw', 'base64'] = 'raw',
               nodal: bool = True,
               exploded: bool = False,
               average: NodalAverage = 'ply',
               onset: DelaminationOnset | None = None) -> None:
        """Write the hex mesh and FE fields to a binary VTK XML file (``.vtu``).

        Opens in ParaView, VisIt, PyVista and meshio. The writer is
        dependency-free. The file holds everything :meth:`to_vtk` writes
        (same names) plus nodal stress and strain recovered from the Gauss
        points (:func:`~porosity_fe.extrapolate_to_nodes`). Binary storage
        is lossless and compact: on the production mesh the
        :meth:`to_vtk` fields take 1.1 MB instead of 2.0 MB, 1.6 MB with
        the nodal fields added, and ``precision='float32'`` brings that to
        0.9 MB. It is also several times faster to write.

        Point data
        ----------
        - ``displacement`` (3-vector), ``porosity``, ``stiffness_reduction``
          and ``ply_id`` as in :meth:`to_vtk`;
        - with ``nodal=True``: ``sigma_xx_nodal`` .. ``tau_xy_nodal``,
          ``eps_xx_nodal`` .. ``gamma_xy_nodal`` (global frame, engineering
          shear strain) and ``von_mises_nodal``;
        - with ``exploded=True``: ``node_id``, the original node of each
          point;
        - on a delaminated mesh with a front (:attr:`crack_front`):
          ``G_I``, ``G_II``, ``G_III`` and ``G_T`` (N/mm) at both nodes of
          every front pair and ``NaN`` at every other node (binary VTK XML
          stores ``NaN``; the legacy ASCII file of :meth:`to_vtk` leaves
          them out, and the JSON export carries the front table);
        - with ``onset``: ``onset_index``, the stress-based delamination
          onset index (:attr:`DelaminationOnset.index
          <porosity_fe.DelaminationOnset.index>`) at every evaluated
          interface node, both nodes of a duplicated pair, and ``NaN``
          elsewhere.

        Cell data
        ---------
        The :meth:`to_vtk` cell fields: element-mean ``von_mises``,
        ``sigma_xx`` .. ``tau_xy``, ``eps_xx`` .. ``gamma_xy``,
        ``failure_index`` (and ``tsai_wu_index``, ``failure_index_<mode>``),
        ``Vp_elem``, ``ply_id``, ``ply_angle_deg``,
        ``is_void`` and ``knockdown`` where available, and the
        ``residual_*_local`` fields of a thermal load.

        Parameters
        ----------
        mesh : CompositeMesh
            The mesh that produced these results.
        filename : str or os.PathLike
            Output ``.vtu`` file path.
        precision : {'float64', 'float32'}
            Floating-point type of coordinates and fields. ``'float64'``
            (default) is lossless.
        encoding : {'raw', 'base64'}
            ``'raw'`` (default) appends the binary blocks after the XML
            header (VTK's appended format: smallest and fastest). ``'base64'``
            writes them inline as base64 text, which keeps the file
            well-formed XML for tools that require it, at about 4/3 the
            size.
        nodal : bool
            Add the recovered nodal stress and strain (default ``True``).
        exploded : bool
            Give every cell its own eight points (``8 * n_elem`` points),
            so the recovered fields can jump between elements and show the
            stress discontinuity at ply interfaces exactly. With the
            default ``False`` the nodes are shared and each node carries
            one value: at a ply interface, the average over the ply above.
        average : {'ply', 'all', 'none'}
            Averaging of the recovered fields between elements; see
            :func:`~porosity_fe.extrapolate_to_nodes`. ``'none'`` matters
            only with ``exploded=True``.
        onset : DelaminationOnset, optional
            Keyword-only. The interface onset of these results
            (:meth:`delamination_onset`), written as the point field
            ``onset_index``; default ``None`` writes no onset field.

        Raises
        ------
        ValueError
            For an unknown option, a non-hex mesh, results that do not
            match the mesh, or an ``onset`` with nodes the mesh does not
            have.

        See Also
        --------
        porosity_fe.write_pvd : Group several VTU files into a series.
        """
        write_vtu(self, mesh, filename, precision=precision,
                  encoding=encoding, nodal=nodal, exploded=exploded,
                  average=average, onset=onset)

    def _nodal(self, field_gp: np.ndarray, mesh: CompositeMesh,
               frame: str, average: NodalAverage,
               ) -> tuple[np.ndarray, np.ndarray]:
        if frame not in ('global', 'local'):
            raise ValueError(f"frame must be 'global' or 'local', got {frame!r}.")
        if frame == 'local' and average == 'all' and \
                np.unique(np.asarray(mesh.ply_angles, dtype=float)).size > 1:
            raise ValueError(
                "average='all' would mix ply-local components of plies with "
                "different orientations; use average='ply' or frame='global'."
            )
        return extrapolate_to_nodes(field_gp, mesh, average=average)

    def nodal_stress(self, mesh: CompositeMesh, *,
                     frame: Literal['global', 'local'] = 'global',
                     average: NodalAverage = 'ply',
                     ) -> tuple[np.ndarray, np.ndarray]:
        """Stress recovered at the nodes from the Gauss points.

        Extrapolates each element's eight Gauss-point stresses to its
        corners and averages them between elements of the same ply (by
        default), so a surface or interface peak is not under-read the way
        the element mean or the Gauss-point values are. See
        :func:`~porosity_fe.extrapolate_to_nodes` for the method and the
        ``average`` options.

        Parameters
        ----------
        mesh : CompositeMesh
            The mesh that produced these results.
        frame : {'global', 'local'}
            Recover :attr:`stress_global` (default) or :attr:`stress_local`
            (ply material axes). ``'local'`` cannot be combined with
            ``average='all'`` on a multi-angle laminate.
        average : {'ply', 'all', 'none'}
            Which elements a node averages over (default ``'ply'``).

        Returns
        -------
        nodal : np.ndarray
            ``(n_nodes, 6)`` stress (MPa), Voigt order
            ``[11, 22, 33, 23, 13, 12]``; at a ply interface, the ply above.
        corner : np.ndarray
            ``(n_elem, 8, 6)`` per-element corner stress (discontinuous
            across plies).
        """
        field = self.stress_global if frame == 'global' else self.stress_local
        return self._nodal(field, mesh, frame, average)

    def nodal_strain(self, mesh: CompositeMesh, *,
                     frame: Literal['global', 'local'] = 'global',
                     average: NodalAverage = 'ply',
                     ) -> tuple[np.ndarray, np.ndarray]:
        """Strain recovered at the nodes from the Gauss points.

        Same method and options as :meth:`nodal_stress`, applied to
        :attr:`strain_global` or :attr:`strain_local` (engineering shear
        strain in the last three Voigt slots).

        Returns
        -------
        nodal : np.ndarray
            ``(n_nodes, 6)`` strain.
        corner : np.ndarray
            ``(n_elem, 8, 6)`` per-element corner strain.
        """
        field = self.strain_global if frame == 'global' else self.strain_local
        return self._nodal(field, mesh, frame, average)
