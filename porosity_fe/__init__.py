"""``porosity_fe`` — porosity-degraded composite-laminate analysis (#119).

This package is the new home of every public symbol that used to live in
the monolithic ``porosity_fe_analysis.py``. The split keeps the public
API exactly stable: a thin compatibility shim at
``porosity_fe_analysis.py`` re-exports everything from here, so callers
that import ``from porosity_fe_analysis import X`` continue to work.

New code should import directly from this package::

    from porosity_fe import MaterialProperties, EmpiricalSolver

The matplotlib style helper from #53 is applied once at package import
time so any module that imports :mod:`porosity_fe` inherits the same
rcParams.
"""

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Version: identical to what the old monolith used to expose. Kept here
# so ``porosity_fe.__version__`` (and the shim's re-export) keep working.
# ----------------------------------------------------------------------
try:  # pragma: no cover - exercised by both source and pip-installed paths
    import importlib.metadata as _ilm
    __version__ = _ilm.version("porosity-fe")
except Exception:  # pragma: no cover - exercised in source checkouts
    # Source checkout that isn't pip-installed. Keep in sync with
    # pyproject.toml on each release.
    __version__ = "1.3.0.dev0"

# ----------------------------------------------------------------------
# Apply shared rcParams + cache the LABEL_* / LABELS constants. Run at
# package-import time so any importer of ``porosity_fe`` (the Streamlit
# app, validation runner, tests) inherits the same plot style.
# ----------------------------------------------------------------------
from ._style import LABEL_KNOCKDOWN as LABEL_KNOCKDOWN  # noqa: F401, E402
from ._style import LABEL_MAE_PCT as LABEL_MAE_PCT  # noqa: F401, E402
from ._style import LABEL_POROSITY_PCT as LABEL_POROSITY_PCT  # noqa: F401, E402
from ._style import LABEL_POROSITY_VP as LABEL_POROSITY_VP  # noqa: F401, E402
from ._style import LABEL_SCF as LABEL_SCF  # noqa: F401, E402
from ._style import LABEL_STIFFNESS_RETENTION as LABEL_STIFFNESS_RETENTION  # noqa: F401, E402
from ._style import LABEL_STIFFNESS_RETENTION_FRAC as LABEL_STIFFNESS_RETENTION_FRAC  # noqa: F401, E402
from ._style import LABEL_STRESS_MPA as LABEL_STRESS_MPA  # noqa: F401, E402
from ._style import LABEL_X_MM as LABEL_X_MM  # noqa: F401, E402
from ._style import LABEL_Y_MM as LABEL_Y_MM  # noqa: F401, E402
from ._style import LABEL_Z_MM as LABEL_Z_MM  # noqa: F401, E402
from ._style import LABELS as LABELS  # noqa: F401, E402
from ._style import _apply_plot_style as _apply_plot_style  # noqa: F401, E402
from ._style import _configure_matplotlib_style as _configure_matplotlib_style  # noqa: F401, E402

_configure_matplotlib_style()

# ----------------------------------------------------------------------
# Re-export the full public surface. Order roughly follows the layered
# package layout (low-level dataclasses first, sweep orchestrator last).
# Each line uses ``as X`` self-aliases + ``noqa: F401, E402`` so ruff
# treats these as explicit re-exports rather than unused imports.
# ----------------------------------------------------------------------
from ._ply_angles import _PLY_ANGLES_QI as _PLY_ANGLES_QI  # noqa: F401, E402
from ._ply_angles import _PLY_ANGLES_UD as _PLY_ANGLES_UD  # noqa: F401, E402
from ._ply_angles import _resolve_ply_angles as _resolve_ply_angles  # noqa: F401, E402
from ._types import ClusterLocation as ClusterLocation  # noqa: F401, E402
from ._types import Distribution as Distribution  # noqa: F401, E402
from ._types import FEFormulation as FEFormulation  # noqa: F401, E402
from ._types import FELoadingMode as FELoadingMode  # noqa: F401, E402
from ._types import KnockdownModel as KnockdownModel  # noqa: F401, E402
from ._types import LoadingMode as LoadingMode  # noqa: F401, E402
from ._types import MeshFace as MeshFace  # noqa: F401, E402
from ._types import PorosityDegradation as PorosityDegradation  # noqa: F401, E402
from ._types import StrengthDegradation as StrengthDegradation  # noqa: F401, E402
from ._types import StrengthPorosity as StrengthPorosity  # noqa: F401, E402
from .cli import DEFAULT_POROSITY_LEVELS as DEFAULT_POROSITY_LEVELS  # noqa: F401, E402
from .cli import _build_arg_parser as _build_arg_parser  # noqa: F401, E402
from .cli import _configure_cli_logging as _configure_cli_logging  # noqa: F401, E402
from .cli import _DynamicStdoutHandler as _DynamicStdoutHandler  # noqa: F401, E402
from .cli import _vp_label as _vp_label  # noqa: F401, E402
from .cli import main as main  # noqa: F401, E402
from .delamination import Delamination as Delamination  # noqa: F401, E402
from .edge_delamination import EdgeDelamination as EdgeDelamination  # noqa: F401, E402
from .edge_delamination import obrien_edge_delamination as obrien_edge_delamination  # noqa: F401, E402
from .empirical import Calibration as Calibration  # noqa: F401, E402
from .empirical import EmpiricalSolver as EmpiricalSolver  # noqa: F401, E402
from .fatigue import _FATIGUE_B_QI as _FATIGUE_B_QI  # noqa: F401, E402
from .fatigue import _FATIGUE_KD_FLOOR as _FATIGUE_KD_FLOOR  # noqa: F401, E402
from .fatigue import FatigueModel as FatigueModel  # noqa: F401, E402
from .fe import BoundaryHandler as BoundaryHandler  # noqa: F401, E402
from .fe import BucklingResult as BucklingResult  # noqa: F401, E402
from .fe import CrackFront as CrackFront  # noqa: F401, E402
from .fe import DelaminationOnset as DelaminationOnset  # noqa: F401, E402
from .fe import FailureEnvelope as FailureEnvelope  # noqa: F401, E402
from .fe import FESolver as FESolver  # noqa: F401, E402
from .fe import FieldResults as FieldResults  # noqa: F401, E402
from .fe import GlobalAssembler as GlobalAssembler  # noqa: F401, E402
from .fe import GrowthResult as GrowthResult  # noqa: F401, E402
from .fe import Hex8Element as Hex8Element  # noqa: F401, E402
from .fe import InPlaneResponse as InPlaneResponse  # noqa: F401, E402
from .fe import InterfaceTractions as InterfaceTractions  # noqa: F401, E402
from .fe import KnockdownDecomposition as KnockdownDecomposition  # noqa: F401, E402
from .fe import ParisLaw as ParisLaw  # noqa: F401, E402
from .fe import PlyDiscount as PlyDiscount  # noqa: F401, E402
from .fe import ProgressiveFailure as ProgressiveFailure  # noqa: F401, E402
from .fe import QuantityConvergence as QuantityConvergence  # noqa: F401, E402
from .fe import RefinementLevel as RefinementLevel  # noqa: F401, E402
from .fe import RefinementStudy as RefinementStudy  # noqa: F401, E402
from .fe import ShortBeamShear as ShortBeamShear  # noqa: F401, E402
from .fe import UltimateEnvelope as UltimateEnvelope  # noqa: F401, E402
from .fe import critical_energy_release_rate as critical_energy_release_rate  # noqa: F401, E402
from .fe import delamination_growth as delamination_growth  # noqa: F401, E402
from .fe import delamination_onset as delamination_onset  # noqa: F401, E402
from .fe import extrapolate_to_nodes as extrapolate_to_nodes  # noqa: F401, E402
from .fe import fatigue_delamination_growth as fatigue_delamination_growth  # noqa: F401, E402
from .fe import fracture_load_factors as fracture_load_factors  # noqa: F401, E402
from .fe import in_plane_response as in_plane_response  # noqa: F401, E402
from .fe import interface_tractions as interface_tractions  # noqa: F401, E402
from .fe import knockdown_decomposition as knockdown_decomposition  # noqa: F401, E402
from .fe import linear_buckling as linear_buckling  # noqa: F401, E402
from .fe import progressive_failure as progressive_failure  # noqa: F401, E402
from .fe import refinement_study as refinement_study  # noqa: F401, E402
from .fe import save_failure_envelope_to_json as save_failure_envelope_to_json  # noqa: F401, E402
from .fe import save_progressive_failure_to_json as save_progressive_failure_to_json  # noqa: F401, E402
from .fe import short_beam_shear as short_beam_shear  # noqa: F401, E402
from .fe import ultimate_envelope as ultimate_envelope  # noqa: F401, E402
from .fe import vcct_energy_release_rates as vcct_energy_release_rates  # noqa: F401, E402
from .fe import write_pvd as write_pvd  # noqa: F401, E402
from .fe.element import _NODE_COORDS_REF as _NODE_COORDS_REF  # noqa: F401, E402
from .fe_uncertainty import FEUncertainty as FEUncertainty  # noqa: F401, E402
from .fe_uncertainty import fe_porosity_uncertainty as fe_porosity_uncertainty  # noqa: F401, E402
from .fe_uncertainty import save_fe_uncertainty_to_json as save_fe_uncertainty_to_json  # noqa: F401, E402
from .fitting import KnockdownFit as KnockdownFit  # noqa: F401, E402
from .fitting import fit_knockdown as fit_knockdown  # noqa: F401, E402
from .fracture_specimens import ComplianceCalibration as ComplianceCalibration  # noqa: F401, E402
from .fracture_specimens import FractureSpecimenGeometry as FractureSpecimenGeometry  # noqa: F401, E402
from .fracture_specimens import compliance_calibration as compliance_calibration  # noqa: F401, E402
from .fracture_specimens import mmb_lever_length as mmb_lever_length  # noqa: F401, E402
from .fracture_specimens import mmb_mode_ratio as mmb_mode_ratio  # noqa: F401, E402
from .gauss import gauss_points_1d as gauss_points_1d  # noqa: F401, E402
from .gauss import gauss_points_hex as gauss_points_hex  # noqa: F401, E402
from .homogenization import _MT_CACHE_MAXSIZE as _MT_CACHE_MAXSIZE  # noqa: F401, E402
from .homogenization import _build_clt_abd as _build_clt_abd  # noqa: F401, E402
from .homogenization import _degraded_composite_stiffness as _degraded_composite_stiffness  # noqa: F401, E402
from .homogenization import _mt_effective_stiffness as _mt_effective_stiffness  # noqa: F401, E402
from .homogenization import _mt_effective_stiffness_cached as _mt_effective_stiffness_cached  # noqa: F401, E402
from .homogenization import compute_clt_effective_modulus as compute_clt_effective_modulus  # noqa: F401, E402
from .homogenization import (  # noqa: F401, E402
    compute_degraded_clt_flexural_modulus as compute_degraded_clt_flexural_modulus,
)
from .homogenization import compute_degraded_clt_moduli as compute_degraded_clt_moduli  # noqa: F401, E402
from .in_situ import in_situ_stack as in_situ_stack  # noqa: F401, E402
from .in_situ import in_situ_strengths as in_situ_strengths  # noqa: F401, E402
from .io import _KNOWN_FORMATS as _KNOWN_FORMATS  # noqa: F401, E402
from .io import FORMAT_ALLOWABLE as FORMAT_ALLOWABLE  # noqa: F401, E402
from .io import FORMAT_DURABILITY as FORMAT_DURABILITY  # noqa: F401, E402
from .io import FORMAT_EMPIRICAL_SWEEP as FORMAT_EMPIRICAL_SWEEP  # noqa: F401, E402
from .io import FORMAT_FAILURE_ENVELOPE as FORMAT_FAILURE_ENVELOPE  # noqa: F401, E402
from .io import FORMAT_FE_FIELDS as FORMAT_FE_FIELDS  # noqa: F401, E402
from .io import FORMAT_FE_UQ as FORMAT_FE_UQ  # noqa: F401, E402
from .io import FORMAT_MATERIAL as FORMAT_MATERIAL  # noqa: F401, E402
from .io import FORMAT_NCR as FORMAT_NCR  # noqa: F401, E402
from .io import FORMAT_PROGRESSIVE_FAILURE as FORMAT_PROGRESSIVE_FAILURE  # noqa: F401, E402
from .io import FORMAT_UQ as FORMAT_UQ  # noqa: F401, E402
from .io import JSON_SCHEMA_VERSION as JSON_SCHEMA_VERSION  # noqa: F401, E402
from .io import _build_provenance as _build_provenance  # noqa: F401, E402
from .io import _json_default as _json_default  # noqa: F401, E402
from .io import load_material_from_json as load_material_from_json  # noqa: F401, E402
from .io import load_results_from_json as load_results_from_json  # noqa: F401, E402
from .io import save_material_to_json as save_material_to_json  # noqa: F401, E402
from .io import save_results_to_json as save_results_to_json  # noqa: F401, E402
from .material_cards import DegradedPly as DegradedPly  # noqa: F401, E402
from .material_cards import degraded_ply as degraded_ply  # noqa: F401, E402
from .material_cards import material_cards as material_cards  # noqa: F401, E402
from .material_cards import ply_porosities as ply_porosities  # noqa: F401, E402
from .material_cards import write_material_cards as write_material_cards  # noqa: F401, E402
from .materials import MATERIALS as MATERIALS  # noqa: F401, E402
from .materials import MaterialProperties as MaterialProperties  # noqa: F401, E402
from .mesh import CompositeMesh as CompositeMesh  # noqa: F401, E402
from .mesh import FlexureGeometry as FlexureGeometry  # noqa: F401, E402
from .mesh import check_mesh_quality as check_mesh_quality  # noqa: F401, E402
from .methods import METHODS as METHODS  # noqa: F401, E402
from .methods import Method as Method  # noqa: F401, E402
from .open_hole import OpenHoleAnalysis as OpenHoleAnalysis  # noqa: F401, E402
from .open_hole import OpenHoleGeometry as OpenHoleGeometry  # noqa: F401, E402
from .open_hole import OpenHoleMesh as OpenHoleMesh  # noqa: F401, E402
from .open_hole import open_hole_analysis as open_hole_analysis  # noqa: F401, E402
from .open_hole import (  # noqa: F401, E402
    orthotropic_stress_concentration as orthotropic_stress_concentration,
)
from .pipeline import _analyze_one as _analyze_one  # noqa: F401, E402
from .pipeline import _build_config_artifacts as _build_config_artifacts  # noqa: F401, E402
from .pipeline import _build_config_result as _build_config_result  # noqa: F401, E402
from .pipeline import _resolve_n_jobs as _resolve_n_jobs  # noqa: F401, E402
from .pipeline import build_empirical_pipeline as build_empirical_pipeline  # noqa: F401, E402
from .pipeline import compare_configurations as compare_configurations  # noqa: F401, E402
from .pipeline import sweep_configurations as sweep_configurations  # noqa: F401, E402
from .ply_stack import PlyStack as PlyStack  # noqa: F401, E402
from .ply_stack import parse_ply_stack as parse_ply_stack  # noqa: F401, E402
from .porosity_field import POROSITY_CONFIGS as POROSITY_CONFIGS  # noqa: F401, E402
from .porosity_field import PorosityField as PorosityField  # noqa: F401, E402
from .porosity_map import PorosityMap as PorosityMap  # noqa: F401, E402
from .porosity_map import PorosityPatch as PorosityPatch  # noqa: F401, E402
from .results import ConfigArtifacts as ConfigArtifacts  # noqa: F401, E402
from .results import ConfigResult as ConfigResult  # noqa: F401, E402
from .results import FailureResult as FailureResult  # noqa: F401, E402
from .results import PorosityAllowable as PorosityAllowable  # noqa: F401, E402
from .sensitivity import SensitivityRanking as SensitivityRanking  # noqa: F401, E402
from .sensitivity import sensitivity_ranking as sensitivity_ranking  # noqa: F401, E402
from .toughness import ToughnessKnockdown as ToughnessKnockdown  # noqa: F401, E402
from .toughness import toughness_knockdown_factor as toughness_knockdown_factor  # noqa: F401, E402
from .transforms import rotate_stiffness_3d as rotate_stiffness_3d  # noqa: F401, E402
from .transforms import rotation_matrix_3d as rotation_matrix_3d  # noqa: F401, E402
from .transforms import strain_transformation_3d as strain_transformation_3d  # noqa: F401, E402
from .transforms import stress_transformation_3d as stress_transformation_3d  # noqa: F401, E402
from .uq import _UQ_DEFAULT_PERCENTILES as _UQ_DEFAULT_PERCENTILES  # noqa: F401, E402
from .uq import FractureLoadFactorBand as FractureLoadFactorBand  # noqa: F401, E402
from .uq import _draw_unit_samples as _draw_unit_samples  # noqa: F401, E402
from .uq import _normalize_uq_spec as _normalize_uq_spec  # noqa: F401, E402
from .uq import fracture_load_factor_uncertainty as fracture_load_factor_uncertainty  # noqa: F401, E402
from .uq import propagate_uncertainty as propagate_uncertainty  # noqa: F401, E402
from .uq import save_uq_results_to_json as save_uq_results_to_json  # noqa: F401, E402
from .viz import FEVisualizer as FEVisualizer  # noqa: F401, E402
from .void_geometry import VOID_SHAPES as VOID_SHAPES  # noqa: F401, E402
from .void_geometry import VoidGeometry as VoidGeometry  # noqa: F401, E402

__all__ = [
    # The established and the research methods
    "METHODS",
    "Method",
    # Plot style / label constants (#53)
    "LABEL_KNOCKDOWN",
    "LABEL_MAE_PCT",
    "LABEL_POROSITY_PCT",
    "LABEL_POROSITY_VP",
    "LABEL_SCF",
    "LABEL_STIFFNESS_RETENTION",
    "LABEL_STIFFNESS_RETENTION_FRAC",
    "LABEL_STRESS_MPA",
    "LABEL_X_MM",
    "LABEL_Y_MM",
    "LABEL_Z_MM",
    "LABELS",
    # Materials
    "MATERIALS",
    "MaterialProperties",
    # Void geometry and delamination
    "VOID_SHAPES",
    "VoidGeometry",
    "Delamination",
    # Porosity field
    "POROSITY_CONFIGS",
    "PorosityField",
    "PorosityMap",
    "PorosityPatch",
    # Mesh
    "CompositeMesh",
    "FlexureGeometry",
    "check_mesh_quality",
    # Result dataclasses
    "ConfigArtifacts",
    "ConfigResult",
    "FailureResult",
    "PorosityAllowable",
    # Empirical / fatigue / UQ
    "Calibration",
    "EmpiricalSolver",
    "FatigueModel",
    "KnockdownFit",
    "fit_knockdown",
    "propagate_uncertainty",
    "save_uq_results_to_json",
    "fe_porosity_uncertainty",
    "FEUncertainty",
    "save_fe_uncertainty_to_json",
    "sensitivity_ranking",
    "SensitivityRanking",
    # Coordinate transforms
    "rotation_matrix_3d",
    "rotate_stiffness_3d",
    "strain_transformation_3d",
    "stress_transformation_3d",
    # Gauss
    "gauss_points_1d",
    "gauss_points_hex",
    # Homogenization / CLT
    "compute_clt_effective_modulus",
    "compute_degraded_clt_moduli",
    "compute_degraded_clt_flexural_modulus",
    # FE
    "BoundaryHandler",
    "FESolver",
    "FieldResults",
    "GlobalAssembler",
    "Hex8Element",
    "extrapolate_to_nodes",
    "write_pvd",
    "QuantityConvergence",
    "RefinementLevel",
    "RefinementStudy",
    "refinement_study",
    "ShortBeamShear",
    "short_beam_shear",
    # Linear (eigenvalue) buckling
    "BucklingResult",
    "linear_buckling",
    # Combined in-plane loading and first-ply-failure envelopes
    "InPlaneResponse",
    "FailureEnvelope",
    "in_plane_response",
    "save_failure_envelope_to_json",
    # Progressive failure: ultimate load after first-ply failure
    "PlyDiscount",
    "ProgressiveFailure",
    "UltimateEnvelope",
    "progressive_failure",
    "ultimate_envelope",
    "save_progressive_failure_to_json",
    # Delamination fracture mechanics (VCCT)
    "CrackFront",
    "vcct_energy_release_rates",
    "fracture_load_factors",
    "critical_energy_release_rate",
    # Hybrid laminates (per-ply material and thickness)
    "PlyStack",
    "in_situ_stack",
    "in_situ_strengths",
    "parse_ply_stack",
    # Open-hole coupons and the notch analysis
    "OpenHoleMesh",
    "OpenHoleGeometry",
    "OpenHoleAnalysis",
    "open_hole_analysis",
    "orthotropic_stress_concentration",
    # Delamination growth (node release on the VCCT front)
    "GrowthResult",
    "ParisLaw",
    "delamination_growth",
    "fatigue_delamination_growth",
    "KnockdownDecomposition",
    "knockdown_decomposition",
    # Porosity-dependent interlaminar toughness
    "ToughnessKnockdown",
    "toughness_knockdown_factor",
    "FractureLoadFactorBand",
    "fracture_load_factor_uncertainty",
    # Interlaminar stresses, delamination onset and free-edge delamination
    "InterfaceTractions",
    "interface_tractions",
    "DelaminationOnset",
    "delamination_onset",
    "EdgeDelamination",
    "obrien_edge_delamination",
    # Fracture specimens (DCB, ENF, MMB) and their data reduction
    "FractureSpecimenGeometry",
    "mmb_lever_length",
    "mmb_mode_ratio",
    "ComplianceCalibration",
    "compliance_calibration",
    # Visualization
    "FEVisualizer",
    # IO
    "FORMAT_EMPIRICAL_SWEEP",
    "FORMAT_FE_FIELDS",
    "FORMAT_NCR",
    "FORMAT_UQ",
    "FORMAT_ALLOWABLE",
    "FORMAT_DURABILITY",
    "FORMAT_FE_UQ",
    "FORMAT_FAILURE_ENVELOPE",
    "FORMAT_PROGRESSIVE_FAILURE",
    "FORMAT_MATERIAL",
    "JSON_SCHEMA_VERSION",
    "load_results_from_json",
    "save_results_to_json",
    "load_material_from_json",
    "save_material_to_json",
    # Solver material cards of the degraded ply
    "DegradedPly",
    "degraded_ply",
    "ply_porosities",
    "material_cards",
    "write_material_cards",
    # Pipeline / CLI
    "build_empirical_pipeline",
    "compare_configurations",
    "sweep_configurations",
    "main",
    # Closed-set string type aliases (#109)
    "ClusterLocation",
    "Distribution",
    "FELoadingMode",
    "FEFormulation",
    "KnockdownModel",
    "LoadingMode",
    "MeshFace",
    "PorosityDegradation",
    "StrengthDegradation",
    "StrengthPorosity",
    # Version
    "__version__",
]
