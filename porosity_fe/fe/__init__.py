"""FE subpackage: element, assembler, solver, stress recovery and export."""

from .assembler import BoundaryHandler, GlobalAssembler
from .buckling import BucklingResult, linear_buckling
from .decomposition import KnockdownDecomposition, knockdown_decomposition
from .element import _NODE_COORDS_REF as _NODE_COORDS_REF  # noqa: F401
from .element import Hex8Element
from .export import write_pvd
from .growth import GrowthResult, ParisLaw, delamination_growth, fatigue_delamination_growth
from .in_plane import (
    FailureEnvelope,
    InPlaneResponse,
    in_plane_response,
    save_failure_envelope_to_json,
)
from .interlaminar import (
    DelaminationOnset,
    InterfaceTractions,
    delamination_onset,
    interface_tractions,
)
from .progressive import (
    PlyDiscount,
    ProgressiveFailure,
    UltimateEnvelope,
    progressive_failure,
    save_progressive_failure_to_json,
    ultimate_envelope,
)
from .recovery import extrapolate_to_nodes
from .refinement import QuantityConvergence, RefinementLevel, RefinementStudy, refinement_study
from .short_beam import ShortBeamShear, short_beam_shear
from .solver import FESolver, FieldResults
from .vcct import (
    CrackFront,
    critical_energy_release_rate,
    fracture_load_factors,
    vcct_energy_release_rates,
)

__all__ = [
    "BoundaryHandler",
    "BucklingResult",
    "CrackFront",
    "DelaminationOnset",
    "FESolver",
    "FailureEnvelope",
    "FieldResults",
    "GlobalAssembler",
    "GrowthResult",
    "Hex8Element",
    "InPlaneResponse",
    "InterfaceTractions",
    "KnockdownDecomposition",
    "ParisLaw",
    "QuantityConvergence",
    "RefinementLevel",
    "RefinementStudy",
    "ShortBeamShear",
    "critical_energy_release_rate",
    "delamination_growth",
    "delamination_onset",
    "extrapolate_to_nodes",
    "fatigue_delamination_growth",
    "fracture_load_factors",
    "in_plane_response",
    "PlyDiscount",
    "ProgressiveFailure",
    "UltimateEnvelope",
    "progressive_failure",
    "ultimate_envelope",
    "save_progressive_failure_to_json",
    "interface_tractions",
    "knockdown_decomposition",
    "linear_buckling",
    "refinement_study",
    "save_failure_envelope_to_json",
    "short_beam_shear",
    "vcct_energy_release_rates",
    "write_pvd",
]
