"""Closed-set string type aliases (issue #109).

These ``typing.Literal`` aliases name the small, fixed sets of accepted
string values that recur across the public API (loading modes, knockdown
model names, porosity distribution shapes, mesh faces, the FE element
formulation and porosity degradation). Promoting the bare
``str`` annotations on the relevant signatures to these aliases lets static
checkers reject typos and out-of-set values at the call site, without any
runtime behavior change — the runtime validation in each module is the
authoritative guard and is unchanged.

Each alias is the single source of truth for its closed set. The exact
members were read off the runtime validation / dispatch in the owning
module (cross-references in the inline comments below); keep them in lock
step with that validation if the accepted set ever changes.
"""

from __future__ import annotations

from typing import Literal

#: Loading modes accepted by :class:`~porosity_fe.empirical.EmpiricalSolver`
#: (``apply_loading`` / ``get_failure_load`` / ``local_sensitivities``).
#: The five strength modes are what ``get_all_failure_loads`` sweeps; the
#: two toughness modes (delamination plan 4.3) return the porosity
#: knockdown of ``G_Ic`` / ``G_IIc`` and are in no default sweep. Neither
#: they nor ``'transverse_tension'`` are FE loadings. Source of truth:
#: ``EmpiricalSolver.PRISTINE_STRENGTH_KEY`` keys, then
#: ``EmpiricalSolver.PRISTINE_TOUGHNESS_KEY`` keys.
LoadingMode = Literal[
    'compression', 'tension', 'shear', 'ilss', 'transverse_tension',
    'mode_I_toughness', 'mode_II_toughness',
]

#: Loading modes accepted by :meth:`~porosity_fe.fe.solver.FESolver.solve`.
#: The mechanical modes have boundary-condition builders (no
#: ``'transverse_tension'``): ``'flexure_3pt'`` / ``'flexure_4pt'`` are
#: three- and four-point bending on roller supports (ASTM D790 / D7264);
#: ``'thermal'`` is the free-standing thermal / cure residual-stress solve
#: (needs ``delta_T=`` and lamina CTEs); ``'dcb'``, ``'enf'`` and
#: ``'mmb'`` are the delamination fracture tests (ASTM D5528 / D7905 /
#: D6671) on the specimens of ``CompositeMesh.for_dcb`` / ``for_enf`` /
#: ``for_mmb``. Source of truth:
#: ``porosity_fe.fe._load_cases._FE_LOADINGS`` (the ``loading`` dispatch
#: of ``FESolver.solve``).
FELoadingMode = Literal['compression', 'tension', 'shear', 'ilss',
                        'flexure_3pt', 'flexure_4pt', 'thermal',
                        'dcb', 'enf', 'mmb']

#: Hexahedral element formulations accepted by
#: :class:`~porosity_fe.fe.solver.FESolver` (``formulation=``): ``'hex8i'``
#: (the default), the trilinear brick enriched with nine Wilson-Taylor
#: incompatible modes, and ``'hex8'``, the standard fully integrated
#: trilinear brick. Source of truth:
#: ``porosity_fe.fe.element.ELEMENT_FORMULATIONS``.
FEFormulation = Literal['hex8', 'hex8i']

#: How the FE path turns the local porosity into a degraded ply stiffness
#: (:class:`~porosity_fe.fe.solver.FESolver` and the lamination-theory
#: functions, ``porosity_degradation=``): ``'long_voids'`` (the default), long voids
#: along the fibres in a ply that is one material across them, by default three times
#: as wide as high. They add to the ply's volume, so every stiffness is that of the
#: porous laminate at its own thickness, which is what a test measures, and each ply
#: constant loses its own share (``porosity_fe.homogenization._long_void_factors``).
#: The others put the voids in the resin between the fibres: ``'diluted'``, for voids
#: that add to the volume of the ply too: the Mori-Tanaka tensor of the porous matrix
#: is projected onto an isotropic one before the Halpin-Tsai ratios, and the same
#: fibres fill ``V_f (1 - Vp)`` of a thicker ply;
#: ``'isotropic'``, the default before 1.3.0, the same for voids that replace resin
#: (``V_f`` stays: the stiffness at the thickness of the void-free laminate); or
#: ``'directional'``, as ``'isotropic'`` but keeping the transversely isotropic
#: Mori-Tanaka tensor, which degrades each ply constant from its own matrix
#: direction (delamination plan 1.4), so that a void's shape changes the direction
#: of the loss and not only its amount; the two agree for spherical voids. The ply
#: strengths do not depend on it by default. Only with
#: ``strength_degradation='stiffness'`` does ``'directional'`` scale ``Z_t``,
#: ``S_13`` and ``S_23`` by their own stiffness ratios, where the others scale every
#: matrix strength by the in-plane ratio ``r_m``. Source of truth:
#: ``porosity_fe.homogenization.POROSITY_DEGRADATIONS``.
PorosityDegradation = Literal['long_voids', 'diluted', 'isotropic', 'directional']
#: The mapping behind a result or a saved scenario that does not record one: it was
#: written when ``'isotropic'`` was the only one. Never the default.
_UNRECORDED_POROSITY_DEGRADATION: PorosityDegradation = 'isotropic'

#: How the FE path turns the local porosity into degraded ply strengths
#: (:class:`~porosity_fe.fe.solver.FESolver`, ``strength_degradation=``):
#: ``'empirical'`` (the default) scales each ply strength by the calibrated
#: Judd-Wright law of its mode at the element's own void content
#: (:func:`porosity_fe.fe.failure.degraded_strengths`); ``'stiffness'`` is
#: the uncalibrated heuristic it replaced as the default in 1.3.0, which
#: scales each strength by the square root of a stiffness retention: that of the
#: porous resin, by Mori-Tanaka, for the strengths across the fibres. The
#: stiffness does not change with it.
StrengthDegradation = Literal['empirical', 'stiffness']

#: The values of :data:`StrengthDegradation`, the default first. Kept in
#: this import-free module because both ``porosity_fe.io`` and the FE
#: package read them (``fe.failure`` re-exports them).
STRENGTH_DEGRADATIONS: tuple[str, ...] = ('empirical', 'stiffness')
_DEFAULT_STRENGTH_DEGRADATION: StrengthDegradation = 'empirical'
#: The rule behind a result or a saved scenario that does not record one:
#: it was written when ``'stiffness'`` was the only rule. Never the default.
_UNRECORDED_STRENGTH_DEGRADATION: StrengthDegradation = 'stiffness'

#: Which void content a ply strength of the FE path reads
#: (:class:`~porosity_fe.fe.solver.FESolver`, ``strength_porosity=``):
#: ``'element'`` (the default) the element's own; ``'ply'`` the mean over the
#: thickness of the ply it belongs to, at its place in the plane
#: (:func:`porosity_fe.fe.failure.ply_porosity`). They differ only where the
#: void content varies through a ply. The stiffness always reads the element's own.
StrengthPorosity = Literal['element', 'ply']
#: The values of :data:`StrengthPorosity`, the default first.
STRENGTH_POROSITIES: tuple[str, ...] = ('element', 'ply')
_DEFAULT_STRENGTH_POROSITY: StrengthPorosity = 'element'


def recorded_strength_porosity(strength_porosity: str) -> dict[str, str]:
    """The entry an export takes for it: none for the default, so a result
    without one read each element's own void content."""
    return {} if strength_porosity == _DEFAULT_STRENGTH_POROSITY \
        else {'strength_porosity': str(strength_porosity)}


def recorded_void_shape(void_shape_radii: tuple | None) -> dict[str, list[float]]:
    """The entry an export takes for the void shape: none when none was given, so
    a result without one used the shape its stiffness rule was checked with (and
    a sphere for the strengths of ``strength_degradation='stiffness'``)."""
    return {} if void_shape_radii is None \
        else {'void_shape_radii': [float(r) for r in void_shape_radii]}


#: Built-in empirical knockdown model names. Source of truth:
#: ``porosity_fe.empirical._KNOCKDOWN_LAWS``.
KnockdownModel = Literal['judd_wright', 'power_law', 'linear']

#: Through-thickness porosity distribution shapes. Source of truth:
#: ``PorosityField._DISTRIBUTIONS``.
Distribution = Literal['uniform', 'clustered', 'interface']

#: Cluster-bump locations for ``distribution='clustered'``. Source of truth:
#: ``PorosityField._CLUSTER_OFFSETS`` keys.
ClusterLocation = Literal['midplane', 'surface', 'quarter']

#: Mesh face identifiers accepted by
#: :meth:`~porosity_fe.mesh.CompositeMesh.nodes_on_face`.
MeshFace = Literal['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']
