"""argparse-driven CLI (``porosity-analyze``)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
import textwrap
from pathlib import Path

import numpy as np

from . import __version__
from ._types import _DEFAULT_STRENGTH_DEGRADATION, STRENGTH_DEGRADATIONS
from .delamination import Delamination
from .homogenization import _DEFAULT_POROSITY_DEGRADATION, POROSITY_DEGRADATIONS
from .io import save_results_to_json
from .materials import MATERIALS
from .methods import METHODS, SECTION_MEANING, method
from .pipeline import (
    _laminate_material,
    _resolve_n_jobs,
    compare_configurations,
    sweep_configurations,
)
from .ply_stack import PlyStack
from .porosity_field import POROSITY_CONFIGS
from .viz import FEVisualizer

logger = logging.getLogger("porosity_fe_analysis")

# Default Vp sweep — preserves the historical hardcoded behavior so that
# `porosity-analyze` with no arguments reproduces today's analysis range.
DEFAULT_POROSITY_LEVELS = [0.01, 0.02, 0.03, 0.05, 0.08]


#: Placeholder passed through to compare_configurations, which ignores it.
_DEFAULT_APPLIED_STRESS = -1500.0

#: Preset of a run that names no material.
_DEFAULT_MATERIAL = "T800_epoxy"

#: Defaults of the delamination screening options (``--delamination``),
#: applied only when it is given, so the options can tell "not given".
_DELAM_LOADINGS = ('compression', 'tension', 'shear')
_DELAM_DEFAULT_LOADING = 'compression'
_DELAM_DEFAULT_CONFIG = 'uniform_flat'
_DELAM_DEFAULT_LAW = 'exponential'
_DELAM_DEFAULT_DEGRADATION = _DEFAULT_POROSITY_DEGRADATION

#: ``--buckling`` load cases (the in-plane ones of the coupon).
_BUCKLING_LOADINGS = ('compression', 'shear')
#: Planes of ``--envelope`` (``fe.in_plane.ENVELOPE_PLANES``, as text).
_ENVELOPE_PLANES = ('Nx-Ny', 'Nx-Nxy', 'Ny-Nxy')
#: Failure criteria of ``--fe-criterion`` and ``--envelope-criterion``.
_FE_CRITERIA = ('tsai_wu', 'hashin', 'max_stress', 'larc04')
#: Load cases of ``--progressive`` and the direction ``(N_x, N_y, N_xy)`` of
#: each; a plane of ``--envelope`` gives the envelope of ultimate loads.
_PROGRESSIVE_LOADS = {'tension': (1.0, 0.0, 0.0), 'compression': (-1.0, 0.0, 0.0),
                      'shear': (0.0, 0.0, 1.0)}
_PROGRESSIVE_CRITERIA = ('max_stress', 'hashin', 'larc04')
_PROGRESSIVE_CRACKING = ('discount', 'density')
#: Directions of an ``--envelope`` without ``--envelope-directions``.
_ENVELOPE_DEFAULT_DIRECTIONS = 72

#: ``--fe-uq`` load cases (the coupon's in-plane ones) and its default draws.
_FE_UQ_LOADINGS = ('compression', 'tension', 'shear')
_FE_UQ_DEFAULT_SAMPLES = 20

#: ``--mean-stress`` corrections, and the modes ``--stress-ratio`` applies to
#: (``--compression-stress-ratio`` sets the compression one).
_MEAN_STRESS_CHOICES = ('goodman',)
_TENSION_TYPE_MODES = ('tension', 'shear', 'ilss', 'transverse_tension')

#: ``--material-cards`` formats with their file suffix, and the element
#: families of ``--card-element`` (the first is the default).
_CARD_SUFFIX = {'abaqus': '.inp', 'nastran': '.bdf'}
_CARD_FORMATS = tuple(_CARD_SUFFIX)
_CARD_ELEMENTS = ('shell', 'solid')


def _parse_delamination(spec: str) -> Delamination:
    """``--delamination`` value as a :class:`Delamination`.

    ``strip:K:X_START:X_END`` or ``rectangle|ellipse:K:XC:YC:LX:WY``: the
    interface ``K`` (between ply ``K`` and ``K + 1`` from the bottom,
    0-based) and, in mm on the FE coupon, the strip's ``x`` range or the
    centre and the full length along ``x`` and width along ``y`` (as an NDI
    indication is reported; the half-sizes are half of them).
    """
    parts = [p.strip() for p in str(spec).split(':')]
    shape = parts[0].lower()
    expected = {'strip': 3, 'rectangle': 5, 'ellipse': 5}
    if shape not in expected:
        raise argparse.ArgumentTypeError(
            f"unknown planform {parts[0]!r} in {spec!r}; use "
            f"'strip:K:X_START:X_END', 'rectangle:K:XC:YC:LX:WY' or "
            f"'ellipse:K:XC:YC:LX:WY' (mm).")
    if len(parts) - 1 != expected[shape]:
        raise argparse.ArgumentTypeError(
            f"{shape!r} takes {expected[shape]} numbers after the shape, got "
            f"{len(parts) - 1} in {spec!r}.")
    try:
        values = [float(v) for v in parts[1:]]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"the interface and lengths must be numbers, got {spec!r}.") from None
    k = values[0]
    if not (math.isfinite(k) and k == int(k)):
        raise argparse.ArgumentTypeError(
            f"the interface must be an integer >= 0, got {parts[1]!r}.")
    try:
        if shape == 'strip':
            return Delamination.strip(int(k), values[1], values[2])
        xc, yc, lx, wy = values[1:]
        build = Delamination.ellipse if shape == 'ellipse' else Delamination.rectangle
        return build(int(k), (xc, yc), (0.5 * lx, 0.5 * wy))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


#: FE loadings of ``--fe``: the coupon modes and the ASTM D2344 / D7264
#: specimens. The fracture specimens and the thermal case are not offered
#: (the delamination screening covers a delamination; they need inputs the
#: CLI does not take).
_FE_LOADINGS = ('compression', 'tension', 'shear', 'ilss',
                'flexure_3pt', 'flexure_4pt')


def _parse_coef_cov(text: str) -> float | str:
    """``--uq-coef-cov``: a number or ``'studies'``."""
    if text == 'studies':
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number or 'studies', got {text!r}") from None


def _parse_layup_option(text: str | None):
    """``--layup`` as the layup the solvers take: ``'QI'`` (also for no
    option), ``'UD'``, or the ply angles of laminate notation."""
    if text is None:
        return 'QI'
    name = text.strip().upper()
    if name in ('QI', 'UD'):
        return name
    from .reporting import parse_layup
    return [float(a) for a in parse_layup(text)]


#: Seed of the ``--uq`` sampling when ``--seed`` is not given: the app's
#: value, so a repeat run gives the same bands.
_UQ_DEFAULT_SEED = 0
#: What the ``--uq-...`` options are when ``--uq`` is given without them. The
#: parser leaves them ``None``, so that one given without ``--uq`` is refused.
_UQ_DEFAULTS = {'uq_samples': 500, 'uq_coef_cov': 'studies', 'uq_vp_cov': 0.10,
                'uq_strength_cov': 0.05}


def _vp_label(Vp: float) -> str:
    """Stable, filesystem-safe label for a void fraction.

    Integer-percent fractions keep the legacy ``Npct`` form (e.g. 0.03 ->
    ``3pct``); non-integer fractions fall back to a decimal-derived form
    (e.g. 0.025 -> ``2p5pct``) so distinct sweeps never collide.
    """
    pct = Vp * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    return f"{pct:.4f}".rstrip('0').rstrip('.').replace('.', 'p') + "pct"


class _DefaultsHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Append ``(default: ...)`` only for a real default: an option whose
    default is ``None`` states its effective default in its own help, which
    "(default: None)" contradicted."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default is None:
            return action.help
        return super()._get_help_string(action)


def _degradation_name(porosity_degradation: str) -> str:
    """A ``--porosity-degradation`` for a summary line."""
    return porosity_degradation + (' (uncalibrated)' if porosity_degradation == 'directional'
                                   else '')


def _group_title(title: str, key: str) -> str:
    """An option group's title, marked when its method is a research one."""
    return title + (' [research]' if method(key).section == 'research' else '')


def _methods_text() -> str:
    """``--list-methods``: every method under its section."""
    fill = textwrap.TextWrapper(width=88, initial_indent='    ', subsequent_indent='    ').fill
    lines = []
    for section, meaning in SECTION_MEANING.items():
        lines += ['=' * 88, section.upper(), '=' * 88, textwrap.fill(meaning, 88), '']
        for entry in METHODS:
            if entry.section == section:
                lines += [entry.title, fill(entry.summary), fill('Evidence: ' + entry.evidence),
                          fill('Limits: ' + entry.limits)]
                if entry.options:
                    lines.append(fill('Options: ' + ', '.join(entry.options)))
                lines.append('')
    return '\n'.join(lines).rstrip()


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the argparse driver for the analysis pipeline."""
    parser = argparse.ArgumentParser(
        prog="porosity-analyze",
        description=(
            "Run the porosity-degraded composite laminate analysis over one "
            "or more void volume fractions and write JSON results."
        ),
        formatter_class=_DefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--material",
        default=None,
        help=("Material preset name (validated against the built-in presets; "
              f"the default is {_DEFAULT_MATERIAL})."),
    )
    parser.add_argument(
        "--material-file", default=None, metavar="PATH",
        help=(
            "A material JSON file to analyse instead of a preset, as "
            "save_material_to_json writes it (or a bare JSON object of the "
            "material's fields, in MPa and mm). Its name, or the file's, "
            "labels the run. Not with --material."
        ),
    )
    parser.add_argument(
        "--layup", default=None, metavar="SPEC",
        help=(
            "Layup of the laminate: 'QI' (default: [0/90/45/-45]_s repeated "
            "to the preset's ply count), 'UD', or laminate notation with the "
            "ply angles in degrees, such as '[0/45/-45/90]_2s' or "
            "'[0_2/±45]s'. An explicit layup sets the ply count. It applies "
            "to the sweep and to every analysis the options below add, and is "
            "recorded in the JSON of the sweep."
        ),
    )
    parser.add_argument(
        "--t-ply", type=float, default=None, metavar="MM",
        help=("Ply thickness in mm (default: the preset's); of the porous laminate, "
              "voids included (of a void-free one with --porosity-degradation "
              "isotropic or directional)."),
    )
    parser.add_argument(
        "--configs", nargs="+", default=None, metavar="NAME",
        help=(
            "Porosity configurations to analyse, keys of POROSITY_CONFIGS "
            f"({', '.join(POROSITY_CONFIGS)}). Default: all of them."
        ),
    )
    parser.add_argument(
        "--required-knockdown", type=float, default=None, metavar="R",
        help=(
            "Also report the allowable porosity: the largest void content at "
            "which each strength mode still retains the fraction R of its "
            "pristine strength (0.9 keeps 90%%), for the three knockdown laws, "
            "with the governing (smallest) one. Written to "
            "porosity_allowable.json. It depends on the material and the "
            "layup, not on --vp or the configurations."
        ),
    )
    # #127: the Streamlit app collects Vp as a percentage (0-100) while the
    # CLI historically required a fraction in [0, 1]. Users who used the GUI
    # first naturally type `--vp 3` and get a confusing error. We keep `--vp`
    # as fractions (the documented contract) and add a `--vp-pct` alias for
    # callers who want to think in percent. The two are mutually exclusive.
    vp_group = parser.add_mutually_exclusive_group()
    vp_group.add_argument(
        "--vp",
        type=float,
        nargs="+",
        default=None,
        metavar="VP",
        help=(
            "One or more void volume fractions as a decimal in [0, 1]. "
            "Example: --vp 0.03 for 3%%, --vp 0.01 0.03 0.05 for a sweep. "
            "Use --vp-pct if you'd rather pass percentages (the Streamlit "
            "app accepts percentages; this CLI defaults to fractions)."
        ),
    )
    vp_group.add_argument(
        "--vp-pct",
        type=float,
        nargs="+",
        default=None,
        metavar="VP_PCT",
        help=(
            "One or more void volume fractions as a percentage in [0, 100]. "
            "Internally converted to fractions (--vp-pct 3 is equivalent to "
            "--vp 0.03)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write JSON results into (created if missing).",
    )
    parser.add_argument(
        "--applied-stress",
        type=float,
        default=None,
        help=(
            "Applied stress (MPa), reserved for downstream solver hooks. "
            "Accepted for parity with compare_configurations but currently "
            "unused: the empirical knockdown sweep does not consume it, so "
            "changing this value will not affect results, and passing it "
            "logs a warning. Retained as a stable CLI surface for future "
            "use (#132)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed of the --uq sampling and of the --fe-uq random fields "
            "(default 0, as in the app, so repeat runs agree), recorded in the "
            "JSON provenance. The sweep itself is deterministic (RNG-free): "
            "the seed does not alter it."
        ),
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help=(
            "Also render the heavy matplotlib figures (PNG). Off by default "
            "to keep CI / batch runs fast."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Suppress progress output; only warnings and errors are shown. "
            "Mutually exclusive with --verbose."
        ),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help=(
            "Show debug-level progress output in addition to the default "
            "INFO progress. Mutually exclusive with --quiet."
        ),
    )
    parser.add_argument(
        "--list-materials",
        action="store_true",
        help="List the available material presets and exit.",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help=(
            "List what PorosityFE can do in its two sections, established and "
            "research, with the evidence for each method, and exit. Option "
            "groups below marked [research] belong to the second."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Number of worker processes for the per-configuration sweep "
            "in compare_configurations (#52). 1 (default) runs serially "
            "(deterministic, byte-identical to legacy behaviour); N>1 "
            "parallelises the (Vp, config) calls across N processes; 0 or "
            "-1 uses os.cpu_count(). Results are deterministically "
            "re-assembled regardless of N."
        ),
    )
    fe = parser.add_argument_group(
        "finite-element solve",
        "Opt-in: an FE solve of every analysed configuration at each "
        "porosity level, written to porosity_fe_<loading>_<config>_<Vp>.json "
        "(stiffness knockdown, effective modulus, failure indices, "
        "first-ply-failure load factor).")
    fe.add_argument(
        "--fe", choices=_FE_LOADINGS, default=None, metavar="LOADING",
        help=(
            f"FE loading: {', '.join(_FE_LOADINGS)}. The coupon modes solve "
            "the production mesh (30 x 10, one element layer per ply); "
            "'ilss' the ASTM D2344 short beam and the flexure modes the ASTM "
            "D7264 specimen. The FE strengths are first-ply-failure loads "
            "with the ply strengths of --strength-degradation."
        ),
    )
    fe.add_argument(
        "--plies", default=None, metavar="SPEC",
        help=(
            "A hybrid laminate for the FE path: comma-separated blocks "
            "NAME*COUNT@MM (COUNT and MM optional), bottom ply first, e.g. "
            "'glass_epoxy@0.2,T700_epoxy*6,glass_epoxy@0.2' (COUNT plies "
            "of preset NAME, or of the --material-file material by its "
            "name, each MM thick, default the material's t_ply). --layup "
            "gives the angles, tiled to the plies. The run is then FE only: "
            "--fe, --fe-uq, --envelope and --progressive, and --material-cards "
            "when all plies are of one material. There is no empirical sweep, "
            "whose laws take one material. The FE JSON gains a ply_stack block. "
            "A research method, like --in-situ."
        ),
    )
    fe.add_argument(
        "--in-situ", nargs='?', type=float, const=True, default=None, metavar="BETA",
        help=(
            "Use in-situ strengths in the FE path and in --material-cards: a ply "
            "held between others cracks later than on its own, the thinner its "
            "block the later. "
            "Needs a measured G_Ic in the material (IM7_8552_epoxy, or "
            "--material-file). The in-plane shear strength is raised too only "
            "with BETA, the shear non-linearity in gamma = tau/G12 + "
            "BETA tau^3 (1/MPa^3, 2.98e-8 for IM7/8552), and a G_IIc. "
            "A research method."
        ),
    )
    fe.add_argument(
        "--strength-degradation", choices=STRENGTH_DEGRADATIONS, default=None,
        help=(
            "With --fe, --fe-uq, --delamination, --material-cards, --envelope "
            "or --progressive: the rule that degrades the FE ply strengths (FESolver(strength_degradation=...)). "
            f"'{_DEFAULT_STRENGTH_DEGRADATION}' (default) puts each ply strength "
            "on the calibrated Judd-Wright law of its mode at the element's "
            "void content; 'stiffness' is the uncalibrated sqrt(stiffness "
            "retention) heuristic, the default before 1.3.0, which loses too "
            "little strength. Stiffness results do not change. "
            "Recorded in the JSON."
        ),
    )
    fe.add_argument(
        "--fe-criterion", choices=_FE_CRITERIA, default=None, metavar="CRITERION",
        help=(
            f"With --fe or --fe-uq: the FE failure criterion, "
            f"{', '.join(_FE_CRITERIA)} (default tsai_wu). 'larc04' takes "
            "fibre compression as kinking: the compressive strength of a "
            "porous ply follows from its shear strength and stiffness. "
            "Recorded in the JSON."
        ),
    )
    hole = parser.add_argument_group(
        _group_title("open-hole coupon (FE)", 'open_hole'),
        "Opt-in: run --fe compression / tension (and --fe-uq) on the open-hole "
        "coupon (ASTM D5766 / D6484) instead of the plain one, meshed around "
        "the hole; the FE JSON gains an open_hole block: the stress "
        "concentration against Lekhnitskii's orthotropic plate with Tan's "
        "finite-width correction, and the stress along the net section.")
    hole.add_argument(
        "--open-hole", type=float, default=None, metavar="DIAMETER",
        help="Hole diameter in mm (the standards' is 6).")
    hole.add_argument(
        "--open-hole-width", type=float, default=None, metavar="MM",
        help="Coupon width in mm, default 36 (the standards'); the coupon is "
             "modelled three widths long.")
    hole.add_argument(
        "--point-stress-distance", type=float, default=None, metavar="MM",
        help=("With --fe: characteristic distance d0 of the point-stress criterion (Whitney "
              "and Nuismer), in mm: adds the notched-to-unnotched strength "
              "ratio at it. It is the material's, fitted to notched tests "
              "(about 1 mm in their data); there is no default."))
    hole.add_argument(
        "--fiber-fracture-energy", type=float, default=None, metavar="G",
        help=("With --fe: also the strength of the coupon with its hole, by "
              "progressive failure with fibres that take this energy to break "
              "(N/mm, in the sense of the load), beside the void-free "
              "coupon's, in porosity_open_hole_strength_<load>_<config>_<Vp>"
              ".json. A measured property with no default: 81.5 in tension "
              "and 61 (or 106.3, another source) in compression for IM7/8552. "
              "Model one repeat of a "
              "repeated layup: minutes for four plies, a quarter of an hour "
              "for eight. A research method, like --point-stress-distance."))
    buck = parser.add_argument_group(
        _group_title("linear buckling (FE)", 'buckling'),
        "Opt-in: the buckling load of every analysed configuration at each "
        "porosity level, on the production coupon, against the void-free "
        "laminate, written to porosity_buckling_<loading>_<config>_<Vp>.json.")
    buck.add_argument(
        "--buckling", choices=_BUCKLING_LOADINGS, default=None, metavar="LOADING",
        help=(f"In-plane load of the buckling analysis: "
              f"{', '.join(_BUCKLING_LOADINGS)}. Linear (eigenvalue) buckling, "
              "no imperfection; the coupon's ends are held straight, the far "
              "one free to sway. Two FE solves per configuration and level, "
              "one void-free reference."))
    env = parser.add_argument_group(
        _group_title("first-ply-failure envelope (FE)", 'envelope'),
        "Opt-in: the first-ply-failure envelope of every analysed "
        "configuration under combined in-plane loading, beside the void-free "
        "laminate's, at each porosity level, written to "
        "porosity_envelope_<plane>_<config>_<Vp>.json (and a .png with "
        "--plots). All four edges of the coupon follow the laminate strain; "
        "first-ply failure is not a multidirectional laminate's strength.")
    env.add_argument(
        "--envelope", choices=_ENVELOPE_PLANES, default=None, metavar="PLANE",
        help=(f"Plane of stress resultants of the envelope: "
              f"{', '.join(_ENVELOPE_PLANES)} (N/mm; the third resultant is "
              "zero). Three FE solves per configuration and level, and three "
              "of the void-free laminate. --porosity-degradation, "
              "--strength-degradation, --layup and --plies apply."))
    env.add_argument(
        "--envelope-directions", type=int, default=None, metavar="N",
        help=(f"Load directions around the plane, the four uniaxial ones "
              f"included (default {_ENVELOPE_DEFAULT_DIRECTIONS}, at least 8)."))
    env.add_argument(
        "--envelope-criterion", choices=_FE_CRITERIA, default=None,
        metavar="CRITERION",
        help=(f"Failure criterion of the envelope: "
              f"{', '.join(_FE_CRITERIA)} (default tsai_wu)."))
    pro = parser.add_argument_group(
        _group_title("progressive failure (FE)", 'progressive'),
        "Opt-in: the ultimate load of every analysed configuration, following "
        "the ply failures after the first one, beside the void-free "
        "laminate's, at each porosity level, written to "
        "porosity_progressive_<load>_<config>_<Vp>.json (and a .png with "
        "--plots). All four edges of the coupon follow the laminate strain.")
    pro.add_argument(
        "--progressive", choices=(*_PROGRESSIVE_LOADS, *_ENVELOPE_PLANES),
        default=None, metavar="LOAD",
        help=(f"{', '.join(_PROGRESSIVE_LOADS)}: the load path to collapse; "
              f"{', '.join(_ENVELOPE_PLANES)}: the envelope of ultimate loads in "
              "that plane of stress resultants. A failed ply loses its stiffness "
              "at once (ply discount) unless --progressive-cracking says "
              "otherwise. --porosity-degradation, --strength-degradation, "
              "--layup and --plies apply."))
    pro.add_argument(
        "--progressive-criterion", choices=_PROGRESSIVE_CRITERIA, default=None,
        metavar="CRITERION",
        help=(f"Failure criterion: {', '.join(_PROGRESSIVE_CRITERIA)} (default "
              "max_stress; Tsai-Wu does not say which mode fails)."))
    pro.add_argument(
        "--progressive-matrix", type=float, default=None, metavar="FRACTION",
        help=("Fraction of its transverse and shear stiffness a cracked ply "
              "keeps (default 0.001, below 0.5). Not fitted to data: run a "
              "second value, such as 0.2, to see how much the result rests on "
              "it."))
    pro.add_argument(
        "--progressive-cracking", choices=_PROGRESSIVE_CRACKING, default=None,
        metavar="MODEL",
        help=("What matrix cracks cost a ply: discount (default), all but that "
              "fraction at the first crack; density, the ply keeps carrying "
              "load between its cracks and cracks further as the strain grows, "
              "with no fraction to choose."))
    cure = parser.add_argument_group(
        _group_title("thermal residual stress (FE)", 'thermal'),
        "Opt-in: the residual stress of a temperature change under every load "
        "of --envelope and --progressive. The solves of --fe do not take it.")
    cure.add_argument(
        "--delta-t", type=float, default=None, metavar="K",
        help=("Temperature change from the stress-free state in K, negative for "
              "a cool-down (e.g. -157 from a 177 C cure to 20 C). Needs a "
              "material with thermal expansion coefficients (AS4_3501_6_epoxy, "
              "or alpha_1 and alpha_2 in --material-file). Never inferred."))
    dur = parser.add_argument_group(
        _group_title("fatigue and environment (empirical)", 'fatigue_environment'),
        "Opt-in: the knockdown of every strength mode and law after load "
        "cycles and at a service temperature and moisture, at each porosity "
        "level, written to porosity_durability_<Vp>.json. With "
        "--required-knockdown the allowable porosity holds at the same "
        "conditions. Screening-level models: see the fatigue theory page.")
    dur.add_argument(
        "--cycles", type=float, default=None, metavar="N",
        help="Load cycles of the S-N fatigue factor (log-linear, calibrated "
             "at R = 0.1).")
    dur.add_argument(
        "--mean-stress", choices=_MEAN_STRESS_CHOICES, default=None,
        help="Mean-stress correction of the S-N curve to the stress ratios "
             "below: the straight constant-life line through the calibrated "
             "point and the static strength. Uncalibrated against "
             "porous-laminate fatigue data. Needs --cycles.")
    dur.add_argument(
        "--stress-ratio", type=float, default=None, metavar="R",
        help="sigma_min / sigma_max of the tension, shear, ILSS and "
             "transverse-tension modes, 0 <= R <= 1 (the default is the "
             "calibration ratio, 0.1). Needs --mean-stress.")
    dur.add_argument(
        "--compression-stress-ratio", type=float, default=None, metavar="R",
        help="sigma_min / sigma_max of the compression mode, R >= 1 "
             "(compression-compression; the default is 10). Needs --mean-stress.")
    dur.add_argument(
        "--fatigue-porosity-slope", type=float, default=None, metavar="K",
        help="Porosity dependence of the S-N slope, b(Vp) = b (1 + K Vp) with "
             "Vp a fraction, K >= 0. No calibrated value is shipped. Needs "
             "--cycles.")
    dur.add_argument(
        "--service-temperature", type=float, default=None, metavar="T",
        help="Service temperature in deg C of the hygrothermal factor "
             "(matrix-dominated modes; the default is the reference, 23). "
             "Needs a dry glass-transition temperature.")
    dur.add_argument(
        "--moisture", type=float, default=None, metavar="M",
        help="Moisture content in wt %% of the hygrothermal factor (the "
             "default is the reference, 0). Needs a dry glass-transition "
             "temperature.")
    dur.add_argument(
        "--tg-dry", type=float, default=None, metavar="TG",
        help="Dry glass-transition temperature in deg C for the hygrothermal "
             "factor, replacing the material's T_g_dry (no preset sets one).")
    cards = parser.add_argument_group(
        _group_title("material cards", 'material_cards'),
        "Opt-in: the porosity-degraded ply properties of every analysed "
        "configuration at each porosity level as solver material cards, "
        "written to porosity_cards_<config>_<Vp>.inp (Abaqus) or .bdf "
        "(Nastran), one material per distinct ply void content, with the "
        "ply table.")
    cards.add_argument(
        "--material-cards", choices=_CARD_FORMATS, default=None, metavar="FORMAT",
        help=(
            f"Card format: {', '.join(_CARD_FORMATS)}. The stiffness is the "
            "one the FE path gives a ply at its void content; the strengths "
            "follow the rule of the FE failure indices "
            "(--strength-degradation)."
        ),
    )
    cards.add_argument(
        "--card-element", choices=_CARD_ELEMENTS, default=None, metavar="ELEMENT",
        help=(
            f"Element family the cards are for: {', '.join(_CARD_ELEMENTS)} "
            "(the default is shell). Shell: an Abaqus lamina with its failure "
            "stresses, or a Nastran MAT8. Solid: Abaqus engineering constants, "
            "or a Nastran MAT9. Needs --material-cards."
        ),
    )
    feuq = parser.add_argument_group(
        _group_title("FE uncertainty over random porosity fields", 'porosity_fields'),
        "Opt-in: a Monte Carlo of FE solves of every analysed configuration "
        "at each porosity level, each with its own seeded random in-plane "
        "void map of the same average (lognormal, --porosity-cov from point "
        "to point, --correlation-length), written to "
        "porosity_fe_uq_<loading>_<config>_<Vp>.json: the statistics of the "
        "stiffness knockdown and the first-ply-failure load factor, and which "
        "inputs drive them. One FE solve per draw.")
    feuq.add_argument(
        "--fe-uq", choices=_FE_UQ_LOADINGS, default=None, metavar="LOADING",
        help=f"FE load case of the study: {', '.join(_FE_UQ_LOADINGS)}.")
    feuq.add_argument(
        "--fe-uq-samples", type=int, default=None, metavar="N",
        help=f"Draws (FE solves) per configuration and level, at least 2 "
             f"(default {_FE_UQ_DEFAULT_SAMPLES}).")
    feuq.add_argument(
        "--porosity-cov", type=float, default=None, metavar="COV",
        help=("Point-to-point CoV of the void content in the plane, a fraction "
              "(0.5 = 50 %% of the local value). Required with --fe-uq: it "
              "describes your part (from C-scans or CT), so there is no "
              "default."))
    feuq.add_argument(
        "--correlation-length", type=float, default=None, metavar="MM",
        help=("Correlation length of the void field in mm: points much closer "
              "have nearly the same void content. Required with --fe-uq."))
    uq = parser.add_argument_group(
        _group_title("uncertainty quantification", 'uncertainty'),
        "Propagate input scatter through the empirical Judd-Wright knockdown "
        "for every loading mode and write porosity_uq_<Vp>.json per level.")
    uq.add_argument(
        "--uq", action="store_true",
        help="Run the uncertainty propagation after the sweep.")
    uq.add_argument(
        "--uq-samples", type=int, default=None, metavar="N",
        help=f"Latin-hypercube draws per loading mode (default {_UQ_DEFAULTS['uq_samples']}).")
    uq.add_argument(
        "--uq-coef-cov", type=_parse_coef_cov, default=None, metavar="COV",
        help=("CoV of the knockdown law's calibration coefficient, usually "
              "the dominant term. 'studies' (default) is the scatter between the "
              "published studies of the validation database (0.45 to 0.68 by "
              "mode), for a laminate without tests of its own. With tests, "
              "give the scatter of your own fit as a fraction (0.10 = 10%%)."))
    uq.add_argument(
        "--uq-vp-cov", type=float, default=None, metavar="COV",
        help=("CoV of the measured mean porosity, as a fraction of it "
              "(0.10, the default, is 10%% of Vp, not 10 percentage points)."))
    uq.add_argument(
        "--uq-strength-cov", type=float, default=None, metavar="COV",
        help="CoV of each mode's pristine strength, as a fraction (default "
             "0.05, which is 5%%).")
    delam = parser.add_argument_group(
        _group_title("delamination screening (FE)", 'porous_toughness'),
        "Opt-in: an FE solve of the coupon (production mesh, the laminate of "
        "--layup) with an explicit delamination at each porosity level, written to "
        "porosity_delamination_<Vp>.json: the FE results with the fracture "
        "block (energy release rates along the front, fracture load factor) "
        "and the knockdown split into porosity-only and delamination-only "
        "parts. Each level takes three FE solves. Lengths in mm, toughness in "
        "N/mm.")
    delam.add_argument(
        "--delamination", type=_parse_delamination, default=None,
        metavar="SPEC",
        help=("The delamination: 'strip:K:X_START:X_END', "
              "'rectangle:K:XC:YC:LX:WY' or 'ellipse:K:XC:YC:LX:WY', with K "
              "the interface (between ply K and K + 1 from the bottom, "
              "0-based) and the position and full sizes in mm on the 50 x 20 "
              "mm coupon, x along the load. Example: --delamination "
              "ellipse:11:25:10:12:8."))
    delam.add_argument(
        "--delam-loading", choices=_DELAM_LOADINGS, default=None,
        help=f"FE loading of the screening (default {_DELAM_DEFAULT_LOADING}).")
    delam.add_argument(
        "--delam-config", default=None, metavar="NAME",
        help=(f"Porosity configuration of the screening, a key of "
              f"POROSITY_CONFIGS (default {_DELAM_DEFAULT_CONFIG}, or the first of "
              "--configs without it)."))
    delam.add_argument(
        "--toughness", type=float, nargs="+", default=None,
        metavar="G",
        help=("Interlaminar toughness G_IC G_IIC BK_ETA [G_IIIC]: mode I and "
              "II toughness (N/mm), the Benzeggagh-Kenane exponent and "
              "optionally the mode III toughness (default G_IIC). Of the "
              "presets only IM7_8552_epoxy carries them (these override it); "
              "for the others, without them the screening reports energy "
              "release rates only, no fracture load factor."))
    delam.add_argument(
        "--toughness-knockdown", choices=('exponential', 'none'), default=None,
        help=("Porosity knockdown of the toughness at the front: "
              "'exponential' (default; the uncalibrated placeholders "
              "b_I = 6.2, b_II = 14, flagged in the output unless "
              "--toughness-b is given) or 'none' (pristine toughness)."))
    delam.add_argument(
        "--toughness-b", type=float, nargs=2, default=None,
        metavar=("B_I", "B_II"),
        help="Your coefficients of the exponential law (per unit Vp).")
    delam.add_argument(
        "--delam-growth", type=int, default=None, metavar="STEPS",
        help=("Grow the delamination by node release, at most STEPS steps "
              "(FESolver.delamination_growth): each step releases the front "
              "nodes with the smallest critical load factor and solves the "
              "grown crack. Needs toughness (--toughness or a preset with "
              "it). Adds a delamination_growth block to the JSON: the "
              "critical load factor and strain against the released area."))
    delam.add_argument(
        "--paris", type=float, nargs="+", default=None,
        metavar="C_M",
        help=("With --delam-growth: fatigue growth instead, by the Paris law "
              "da/dN = C (G_max / G_c)^m with your C (mm/cycle), m and "
              "optionally a threshold G_max / G_c below which nothing grows: "
              "C M [THRESHOLD]. No coefficients ship. Needs --fatigue-peak."))
    delam.add_argument(
        "--fatigue-peak", type=float, default=None, metavar="FRACTION",
        help=("With --paris: the cyclic peak load as a fraction (0 to 1) of the "
              "delamination's static critical load (lambda_c of the screening "
              "solve), so G_max / G_c starts at about FRACTION^2."))
    delam.add_argument(
        "--porosity-degradation", choices=POROSITY_DEGRADATIONS, default=None,
        help=("How the porosity degrades the ply stiffness in "
              "the FE solves (FESolver(porosity_degradation=...)): "
              f"'{_DELAM_DEFAULT_DEGRADATION}' (default: long voids along the fibres, "
              "wider than high, that thicken the plies, so the moduli are those of "
              "the porous laminate at its own thickness, and --t-ply is the ply's "
              "thickness with its voids), 'diluted' (voids in the resin that thicken "
              "the plies), 'isotropic' (voids that replace resin; the default "
              "before 1.3) or 'directional' (uncalibrated: as isotropic, but flat voids weaken "
              "E33, G13 and G23 more than the in-plane moduli, and Z_t and the "
              "interlaminar shear strengths too, but only with --strength-degradation "
              "stiffness; a research option). Applies to every FE analysis of "
              "the run and to --material-cards, not only to the screening. "
              "Recorded in the JSON."))
    delam.add_argument(
        "--void-aspect", type=float, default=None, metavar="RATIO",
        help=("Width over height of the voids for the FE analyses and "
              "--material-cards, in every configuration that does not name another "
              "shape: uniform_flat and the clustered ones. About 1 for round voids, "
              "more for flat ones, from micrographs or X-ray scans of your laminate. "
              "Without it uniform_flat has 3, and the clustered ones the shape "
              "--porosity-degradation was checked with: 3 for long_voids, round for "
              "the others. Recorded in the JSON."))
    return parser


def _uq_options(args) -> None:
    """Fill the ``--uq-...`` options left out with their defaults; ``ValueError``
    when one is given without ``--uq``."""
    given = [f"--{name.replace('_', '-')}" for name in _UQ_DEFAULTS
             if getattr(args, name) is not None]
    if given and not args.uq:
        raise ValueError(f"{', '.join(given)} need{'s' if len(given) == 1 else ''} --uq.")
    for name, default in _UQ_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)


def _screened_config(name: str | None, porosity_configs: dict) -> str:
    """The configuration the delamination screening runs on: ``--delam-config``,
    else the default, or the run's first when the default is not among them."""
    if name is not None:
        return name
    return _DELAM_DEFAULT_CONFIG if _DELAM_DEFAULT_CONFIG in porosity_configs \
        else next(iter(porosity_configs))


def _configs_with_aspect(args, configs: dict) -> dict:
    """``configs`` with the voids of ``--void-aspect`` where a configuration names
    no shape or the flat one; ``ValueError`` when the option cannot act."""
    ratio = args.void_aspect
    if ratio is None:
        return configs
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ValueError(f"--void-aspect must be a finite ratio > 0, got {ratio!r}.")
    # The analyses that run on every configuration; the screening takes one.
    every = any(option is not None for option in (
        args.fe, args.fe_uq, args.envelope, args.progressive, args.buckling,
        args.material_cards))
    if not every and args.delamination is None:
        raise ValueError("--void-aspect acts on the FE path: give --fe, --fe-uq, "
                         "--envelope, --progressive, --buckling, --material-cards "
                         "or --delamination.")
    shape = (max(10.0, ratio), float(ratio), 1.0)
    changed = {name: {**config, 'void_shape': shape}
               if config.get('void_shape') in (None, 'flat') else config
               for name, config in configs.items()}
    if changed == configs:
        raise ValueError("--void-aspect: every configuration of this run names "
                         "another void shape.")
    if not every:
        screened = _screened_config(args.delam_config, configs)
        if screened in configs and changed[screened] == configs[screened]:
            raise ValueError(f"--void-aspect: the delamination screening runs on "
                             f"{screened!r}, which names another void shape; choose "
                             f"another --delam-config.")
    return changed


def _strength_option(args) -> str | None:
    """``--strength-degradation``, or ``None`` when not given; ``ValueError``
    without one of the options it applies to."""
    if args.strength_degradation is None:
        return None
    if (args.fe is None and args.fe_uq is None and args.material_cards is None
            and args.delamination is None and args.envelope is None
            and args.progressive is None):
        raise ValueError("--strength-degradation needs --fe, --fe-uq, "
                         "--delamination, --material-cards, --envelope or "
                         "--progressive.")
    return str(args.strength_degradation)


def _criterion_option(args) -> str | None:
    """``--fe-criterion``, or ``None`` when not given; ``ValueError``
    without one of the options it applies to."""
    if args.fe_criterion is not None and args.fe is None and args.fe_uq is None:
        raise ValueError("--fe-criterion needs --fe or --fe-uq (an envelope "
                         "takes --envelope-criterion).")
    return args.fe_criterion


def _progressive_options(args) -> dict:
    """The ``--progressive`` options (empty without it); ``ValueError`` when
    one is given without it or is invalid."""
    if args.progressive is None:
        given = [flag for flag, value in (
            ('--progressive-criterion', args.progressive_criterion),
            ('--progressive-matrix', args.progressive_matrix),
            ('--progressive-cracking', args.progressive_cracking)) if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} need{'s' if len(given) == 1 else ''} "
                             f"--progressive.")
        return {}
    kept = args.progressive_matrix
    if kept is not None and not 1e-9 <= kept < 0.5:
        raise ValueError(f"--progressive-matrix must be in [1e-9, 0.5), got {kept:g}.")
    cracking = args.progressive_cracking or _PROGRESSIVE_CRACKING[0]
    if cracking == 'density' and kept is not None:
        raise ValueError("--progressive-cracking density works out the stiffness a cracked "
                         "ply keeps: leave out --progressive-matrix.")
    return {'load': args.progressive, 'criterion': args.progressive_criterion or _PROGRESSIVE_CRITERIA[0],
            'matrix': kept, 'cracking': cracking, 'delta_T': args.delta_t}


def _envelope_options(args) -> dict:
    """The ``--envelope`` options (empty without it); ``ValueError`` when one
    is given without it or is invalid."""
    if args.envelope is None:
        given = [flag for flag, value in (
            ('--envelope-directions', args.envelope_directions),
            ('--envelope-criterion', args.envelope_criterion)) if value is not None]
        if given:
            raise ValueError(f"{' and '.join(given)} need{'s' if len(given) == 1 else ''} "
                             f"--envelope.")
        return {}
    n = _ENVELOPE_DEFAULT_DIRECTIONS if args.envelope_directions is None \
        else args.envelope_directions
    if n < 8:
        raise ValueError(f"--envelope-directions must be at least 8, got {n}.")
    return {'plane': args.envelope, 'n_directions': int(n),
            'criterion': args.envelope_criterion, 'delta_T': args.delta_t}


def _open_hole_options(args) -> dict:
    """The ``--open-hole`` options (empty without it); ``ValueError`` when one
    is given without it or does not apply."""
    given = [flag for flag, value in (('--open-hole-width', args.open_hole_width),
                                      ('--point-stress-distance',
                                       args.point_stress_distance),
                                      ('--fiber-fracture-energy',
                                       args.fiber_fracture_energy))
             if value is not None]
    if args.open_hole is None:
        if given:
            raise ValueError(f"{', '.join(given)} need --open-hole.")
        return {}
    from .open_hole import OPEN_HOLE_LOADINGS
    if args.fe is None and args.fe_uq is None:
        raise ValueError(
            f"--open-hole runs --fe or --fe-uq under {' or '.join(OPEN_HOLE_LOADINGS)}.")
    if args.fe is not None and args.fe not in OPEN_HOLE_LOADINGS:
        raise ValueError(f"--open-hole takes --fe {' or '.join(OPEN_HOLE_LOADINGS)}, "
                         f"got --fe {args.fe}.")
    if args.fe_uq is not None and args.fe_uq not in OPEN_HOLE_LOADINGS:
        raise ValueError(f"--open-hole takes --fe-uq {' or '.join(OPEN_HOLE_LOADINGS)}, "
                         f"got --fe-uq {args.fe_uq}.")
    for flag, value in (('--open-hole', args.open_hole),
                        ('--open-hole-width', args.open_hole_width),
                        ('--point-stress-distance', args.point_stress_distance)):
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{flag} must be a positive length in mm, got {value!r}.")
    if args.point_stress_distance is not None and args.fe is None:
        raise ValueError("--point-stress-distance adds the point-stress factor of the "
                         "open-hole coupon to --fe: give --fe compression or tension.")
    energy = args.fiber_fracture_energy
    if energy is not None:
        if args.fe is None:
            raise ValueError("--fiber-fracture-energy adds the strength of the open-hole "
                             "coupon to --fe: give --fe compression or tension.")
        if not (math.isfinite(energy) and energy > 0.0):
            raise ValueError(f"--fiber-fracture-energy must be a positive energy per area "
                             f"in N/mm, got {energy!r}.")
    return {'hole_diameter': args.open_hole,
            'width': 36.0 if args.open_hole_width is None else args.open_hole_width,
            'd0': args.point_stress_distance, 'fiber_fracture_energy': energy}


def _fe_uq_options(args) -> dict:
    """The ``--fe-uq`` options (empty without it); ``ValueError`` when one
    is given without it, is missing or is invalid."""
    given = [flag for flag, value in (('--fe-uq-samples', args.fe_uq_samples),
                                      ('--porosity-cov', args.porosity_cov),
                                      ('--correlation-length', args.correlation_length))
             if value is not None]
    if args.fe_uq is None:
        if given:
            raise ValueError(f"{', '.join(given)} need --fe-uq.")
        return {}
    missing = [flag for flag, value in (('--porosity-cov', args.porosity_cov),
                                        ('--correlation-length', args.correlation_length))
               if value is None]
    if missing:
        raise ValueError(f"--fe-uq needs {' and '.join(missing)}: they describe your "
                         f"part, so there is no default.")
    samples = _FE_UQ_DEFAULT_SAMPLES if args.fe_uq_samples is None else args.fe_uq_samples
    if samples < 2:
        raise ValueError(f"--fe-uq-samples must be at least 2, got {samples}.")
    if not (math.isfinite(args.porosity_cov) and args.porosity_cov >= 0.0):
        raise ValueError(f"--porosity-cov must be a finite number >= 0, got "
                         f"{args.porosity_cov!r}.")
    if not (math.isfinite(args.correlation_length) and args.correlation_length > 0.0):
        raise ValueError(f"--correlation-length must be a positive length in mm, got "
                         f"{args.correlation_length!r}.")
    return {'loading': args.fe_uq, 'n_samples': samples, 'cov': args.porosity_cov,
            'correlation_length': args.correlation_length}


def _run_fe_uq(options: dict, material, ply_angles, name: str, config: dict,
               Vp: float, out_path: Path, *, porosity_degradation: str,
               seed: int | None, quiet_solver: bool = True,
               open_hole: dict | None = None,
               strength_degradation: str | None = None,
               failure_criterion: str | None = None) -> str:
    """The FE uncertainty study of a configuration (``--fe-uq``), written to
    ``out_path``; returns a one-line summary."""
    from .fe_uncertainty import fe_porosity_uncertainty, save_fe_uncertainty_to_json

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        study = fe_porosity_uncertainty(
            material, Vp, options['loading'], cov=options['cov'],
            correlation_length=options['correlation_length'],
            n_samples=options['n_samples'], seed=seed, ply_angles=ply_angles,
            config=config, porosity_degradation=porosity_degradation,
            **({'open_hole': {'hole_diameter': open_hole['hole_diameter']},
                'width': open_hole['width']} if open_hole else {}),
            **({} if strength_degradation is None
               else {'strength_degradation': strength_degradation}),
            **({} if failure_criterion is None
               else {'failure_criterion': failure_criterion}))
        save_fe_uncertainty_to_json(study, out_path)
    finally:
        logger.setLevel(level)
    fpf = study.statistics('first_ply_failure_load_factor')['percentiles']
    kd = study.statistics('knockdown')
    try:
        ranking = study.ranking('first_ply_failure_load_factor')
        top = f"; first-ply failure driven most by {ranking.names[0]} " \
              f"({100.0 * ranking.share[0]:.0f} %, R^2 {ranking.r2:.2f})"
    except ValueError:
        top = ""

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4g}"

    return (f"  {options['loading']}, {name}: {study.n_samples} draws; first-ply-failure "
            f"load factor p5/p50/p95 = {pct(fpf['p5'])} / {pct(fpf['p50'])} / "
            f"{pct(fpf['p95'])} (nominal "
            f"{pct(study.nominal['first_ply_failure_load_factor'])}); stiffness "
            f"knockdown mean {kd['mean']:.4f}{top}")


def _delamination_options(args) -> dict:
    """The resolved delamination screening options; ``ValueError`` when one
    is given without ``--delamination`` or is invalid."""
    given = [name for name in ('delam_loading', 'delam_config', 'toughness',
                               'toughness_knockdown', 'toughness_b', 'delam_growth',
                               'paris', 'fatigue_peak')
             if getattr(args, name) is not None]
    if args.delamination is None:
        if given:
            flags = ", ".join("--" + n.replace('_', '-') for n in given)
            raise ValueError(f"{flags} need --delamination.")
        if (args.porosity_degradation is not None and args.fe is None
                and args.material_cards is None and args.buckling is None
                and args.fe_uq is None and args.envelope is None
                and args.progressive is None):
            raise ValueError("--porosity-degradation needs --delamination, "
                             "--fe, --material-cards, --buckling, --fe-uq, "
                             "--envelope or --progressive.")
        return {}
    toughness = args.toughness
    if toughness is not None:
        if len(toughness) not in (3, 4):
            raise ValueError(
                f"--toughness takes G_IC G_IIC BK_ETA [G_IIIC], got "
                f"{len(toughness)} values.")
        bad = [v for v in toughness if not (math.isfinite(v) and v > 0.0)]
        if bad:
            raise ValueError(
                f"--toughness values must be positive and finite (N/mm), got "
                f"{bad[0]!r}.")
    from .toughness import ToughnessKnockdown, ToughnessKnockdownSpec

    law = args.toughness_knockdown or _DELAM_DEFAULT_LAW
    knockdown: ToughnessKnockdownSpec = None if law == 'none' else law
    if args.toughness_b is not None:
        if law == 'none':
            raise ValueError("--toughness-b is the exponential law; it cannot "
                             "be combined with --toughness-knockdown none.")
        knockdown = ToughnessKnockdown(b_I=args.toughness_b[0],
                                       b_II=args.toughness_b[1])
    growth = _growth_options(args)
    return {
        **growth,
        'delamination': args.delamination,
        'loading': args.delam_loading or _DELAM_DEFAULT_LOADING,
        'config': args.delam_config,
        'toughness': toughness,
        'toughness_knockdown': knockdown,
        'porosity_degradation': args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION,
        'strength_degradation': args.strength_degradation,
    }


def _growth_options(args) -> dict:
    """The ``--delam-growth`` options (empty without it); ``ValueError``
    when one is invalid or given without what it needs."""
    from .fe.growth import ParisLaw

    steps, paris, peak = args.delam_growth, args.paris, args.fatigue_peak
    if steps is None:
        if paris is not None or peak is not None:
            flags = " and ".join(f for f, v in (('--paris', paris), ('--fatigue-peak', peak))
                                 if v is not None)
            raise ValueError(f"{flags} need --delam-growth.")
        return {}
    if steps < 1:
        raise ValueError(f"--delam-growth takes the number of steps (>= 1), got {steps}.")
    options: dict = {'growth_steps': steps}
    if paris is None:
        if peak is not None:
            raise ValueError("--fatigue-peak needs --paris.")
        return options
    if len(paris) not in (2, 3):
        raise ValueError(f"--paris takes C M [THRESHOLD], got {len(paris)} values.")
    if peak is None:
        raise ValueError("--paris needs --fatigue-peak (the cyclic peak as a "
                         "fraction of the static critical load).")
    if not (math.isfinite(peak) and 0.0 < peak < 1.0):
        raise ValueError(f"--fatigue-peak must lie between 0 and 1, got {peak!r}.")
    options['paris'] = ParisLaw(*paris)
    options['fatigue_peak'] = peak
    return options


def _run_delamination(options: dict, material, porosity_configs: dict,
                      Vp: float, out_path: Path, *, quiet_solver: bool = True,
                      ply_angles='QI') -> str:
    """FE delamination screening at one porosity level, written to ``out_path``.

    One FE solve of the production coupon with the delamination, its
    knockdown decomposition (two more solves) and the FE JSON export with
    the ``fracture`` and ``knockdown_decomposition`` blocks. The solver's
    own progress messages are held back unless ``quiet_solver`` is false
    (``--verbose``). Returns a one-line summary.
    """
    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    # Passed only when it is not the default, so the default call is the
    # one it always was.
    layup = {} if isinstance(ply_angles, str) and ply_angles == 'QI' \
        else {'ply_angles': ply_angles}
    try:
        return _delamination_screening(options, material, porosity_configs,
                                       Vp, out_path, **layup)
    finally:
        logger.setLevel(level)


def _ply_stack_option(args: argparse.Namespace, materials: dict, custom_material,
                      *, explicit_material: bool, delamination: bool,
                      durability: bool, fe_uq: bool):
    """The ``--plies`` :class:`~porosity_fe.PlyStack`, or ``None``.

    The names resolve against the presets and the ``--material-file``
    material (by its name). The run is FE only: the options of the
    single-material paths are refused.
    """
    if args.plies is None:
        return None
    from .ply_stack import parse_ply_stack
    names = dict(materials)
    if custom_material is not None:
        names[args.material] = custom_material
    if explicit_material:
        raise ValueError("--plies names its materials: give no --material "
                         "(a --material-file material is named in the spec).")
    conflicts = [option for option, given in (
        ('--t-ply', args.t_ply is not None),
        ('--required-knockdown', args.required_knockdown is not None),
        ('--uq', args.uq), ('--plots', args.plots),
        ('--buckling', args.buckling is not None),
        ('--delamination', delamination),
        ('the fatigue and environment options', durability)) if given]
    if conflicts:
        raise ValueError(
            f"--plies runs the FE solve of a hybrid laminate; it does not take "
            f"{', '.join(conflicts)} (single-material analyses).")
    if args.fe is None and not fe_uq and args.envelope is None \
            and args.progressive is None and args.material_cards is None:
        raise ValueError("--plies runs the FE path: give --fe, --fe-uq, "
                         "--envelope, --progressive and/or --material-cards.")
    try:
        stack = parse_ply_stack(args.plies, names)
    except ValueError as exc:
        raise ValueError(f"--plies: {exc}") from None
    if args.material_cards is not None and stack.is_hybrid:
        raise ValueError(
            "--material-cards writes the plies of one material; the --plies stack "
            "has several. Write the cards of each material on its own.")
    return stack


def _run_fe(loading: str, material, ply_angles, name: str, config: dict,
            Vp: float, out_path: Path, *, porosity_degradation: str,
            quiet_solver: bool = True, open_hole: dict | None = None,
            strength_degradation: str | None = None,
            failure_criterion: str | None = None) -> str:
    """One FE solve of a configuration (``--fe``), written to ``out_path``.

    The coupon modes solve the production mesh; ``'ilss'`` and the flexure
    modes their ASTM specimen with its default mesh. The solver's own
    progress messages are held back unless ``quiet_solver`` is false.
    Returns a one-line summary.
    """
    from .fe import FESolver
    from .mesh import CompositeMesh
    from .pipeline import _default_mesh_resolution
    from .porosity_field import PorosityField

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        pf = PorosityField(material, Vp, **config)
        if open_hole:
            mesh = CompositeMesh.for_open_hole(
                pf, material, hole_diameter=open_hole['hole_diameter'],
                width=open_hole['width'], ply_angles=ply_angles)
        elif loading == 'ilss':
            mesh = CompositeMesh.for_ilss(pf, material, ply_angles=ply_angles)
        elif loading in ('flexure_3pt', 'flexure_4pt'):
            mesh = CompositeMesh.for_flexure(pf, material, ply_angles=ply_angles)
        else:
            mesh = CompositeMesh(
                pf, material,
                *_default_mesh_resolution(material.n_plies, ply_angles),
                ply_angles=ply_angles)
        result = FESolver(
            mesh, material, pf, ply_angles=ply_angles,
            porosity_degradation=porosity_degradation,
            **({} if strength_degradation is None
               else {'strength_degradation': strength_degradation}),
            **({} if failure_criterion is None
               else {'failure_criterion': failure_criterion})).solve(loading)
        notch = beam = None
        if open_hole:
            from .open_hole import open_hole_analysis
            notch = open_hole_analysis(result, mesh)
            criteria = {} if open_hole.get('d0') is None else {'d0': open_hole['d0']}
            FESolver.export_results(result, out_path, mesh=mesh, open_hole=notch,
                                    open_hole_criteria=criteria)
        elif loading == 'ilss':
            from .fe import short_beam_shear
            beam = short_beam_shear(result, mesh)
            FESolver.export_results(result, out_path, mesh=mesh, short_beam=beam)
        else:
            FESolver.export_results(result, out_path, mesh=mesh)
    finally:
        logger.setLevel(level)
    hole_text = ""
    if notch is not None and open_hole:
        hole_text = (f"; open hole D = {open_hole['hole_diameter']:g} mm, W = "
                     f"{open_hole['width']:g} mm: K_T {notch.stress_concentration:.3f} "
                     f"(Lekhnitskii-Tan {notch.reference_stress_concentration:.3f})")
        if open_hole.get('d0') is not None:
            hole_text += (f", point-stress factor {notch.point_stress_factor(open_hole['d0']):.4f}"
                          f" at {open_hole['d0']:g} mm")
    if beam is not None and beam.interior_apparent_strength is not None:
        hole_text = (f"; short-beam strength {beam.interior_apparent_strength:.1f} MPa "
                     f"(D2344, first ply failure in the shear spans)")
    modulus = result.effective_modulus
    return (f"  {loading}, {name}: stiffness knockdown {result.knockdown:.4f}"
            + ("" if modulus is None else f", effective modulus {modulus:.0f} MPa")
            + ("" if result.failure_criterion == 'tsai_wu'
               else f", criterion {result.failure_criterion}")
            + f", max failure index {result.max_failure_index:.3g}, "
              f"first-ply-failure load factor "
              f"{result.first_ply_failure_load_factor:.4g}"
            + ("" if porosity_degradation == _DELAM_DEFAULT_DEGRADATION
               else f"; porosity degradation {_degradation_name(porosity_degradation)}")
            + ("" if result.strength_degradation == _DEFAULT_STRENGTH_DEGRADATION
               else f"; strength rule {result.strength_degradation}")
            + hole_text
            + f"\n  Saved: {out_path}")


def _run_buckling(loading: str, material, ply_angles, name: str, config: dict,
                  Vp: float, out_path: Path, *, porosity_degradation: str,
                  references: dict, quiet_solver: bool = True,
                  strength_degradation: str | None = None) -> str:
    """The buckling analysis of a configuration (``--buckling``) on the
    production coupon, with the void-free reference (computed once, kept in
    ``references``), written to ``out_path``. The strength rule changes only the
    failure block of the prebuckling solve. Returns a one-line summary."""
    from .fe import FESolver
    from .mesh import CompositeMesh
    from .pipeline import _default_mesh_resolution
    from .porosity_field import PorosityField

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        resolution = _default_mesh_resolution(material.n_plies, ply_angles)

        def analyse(field):
            mesh = CompositeMesh(field, material, *resolution, ply_angles=ply_angles)
            solver = FESolver(mesh, material, field, ply_angles=ply_angles,
                              porosity_degradation=porosity_degradation,
                              **({} if strength_degradation is None
                                 else {'strength_degradation': strength_degradation}))
            return solver.buckling(loading)

        key = (loading, porosity_degradation)
        if key not in references:
            references[key] = analyse(PorosityField(material, 0.0))
        reference = references[key]
        result = analyse(PorosityField(material, Vp, **config))
        FESolver.export_results(result.prebuckling, out_path, buckling=result,
                                buckling_reference=reference)
    finally:
        logger.setLevel(level)
    knockdown = result.knockdown(reference)
    stress = result.critical_stress
    return (f"  {loading}, {name}: buckling load factor {result.load_factor:.4g} "
            f"(critical strain {result.critical_strain:.3e}"
            + ("" if stress is None else f", critical stress {stress:.4g} MPa") + ")"
            + ("" if knockdown is None else f", {knockdown:.4f} of the void-free laminate")
            + f"\n  Saved: {out_path}")


def _run_open_hole_strength(loading: str, open_hole: dict, material, ply_angles, name: str,
                            config: dict, Vp: float, out_path: Path, *,
                            porosity_degradation: str, strength_degradation: str | None = None,
                            quiet_solver: bool = True) -> str:
    """The strength of the open-hole coupon of a configuration
    (``--fiber-fracture-energy``), written to ``out_path``. Returns a one-line
    summary."""
    from .fe import FESolver, save_progressive_failure_to_json
    from .open_hole import notched_strength_mesh
    from .porosity_field import PorosityField

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        pf = PorosityField(material, Vp, **config)
        mesh = notched_strength_mesh(pf, material, hole_diameter=open_hole['hole_diameter'],
                                     width=open_hole['width'], ply_angles=ply_angles)
        path = FESolver(
            mesh, material, pf, ply_angles=ply_angles,
            porosity_degradation=porosity_degradation,
            **({} if strength_degradation is None
               else {'strength_degradation': strength_degradation})).progressive_failure(
                   loading, fiber_fracture_energy=open_hole['fiber_fracture_energy'],
                   matrix_cracking='density', max_steps=2000)
        save_progressive_failure_to_json(path, out_path)
    finally:
        logger.setLevel(level)
    bound = " (lower bound: the step limit was reached)" if path.stop == 'max_steps' else ""
    return (f"  {loading}, {name}: open-hole strength {path.ultimate_stress:.4g} MPa{bound} over "
            f"the gross section, {path.retention:.3f} of the void-free coupon's, at a fibre "
            f"fracture energy of {open_hole['fiber_fracture_energy']:g} N/mm -> {out_path.name}")


def _run_progressive(options: dict, material, ply_angles, name: str, config: dict,
                     Vp: float, out_path: Path, *, porosity_degradation: str,
                     strength_degradation: str | None = None,
                     quiet_solver: bool = True, plot_path: Path | None = None) -> str:
    """The ultimate load of a configuration, or its envelope
    (``--progressive``), on the production coupon mesh, written to
    ``out_path`` (and drawn to ``plot_path``). Returns a one-line summary."""
    from .fe import FESolver, PlyDiscount, save_progressive_failure_to_json
    from .mesh import CompositeMesh
    from .pipeline import _default_mesh_resolution
    from .porosity_field import PorosityField
    from .viz import FEVisualizer

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        pf = PorosityField(material, Vp, **config)
        mesh = CompositeMesh(pf, material,
                             *_default_mesh_resolution(material.n_plies, ply_angles),
                             ply_angles=ply_angles)
        solver = FESolver(
            mesh, material, pf, ply_angles=ply_angles,
            porosity_degradation=porosity_degradation,
            **({} if strength_degradation is None
               else {'strength_degradation': strength_degradation}))
        how: dict = {
            'failure_criterion': options['criterion'],
            'matrix_cracking': options['cracking'], 'delta_T': options.get('delta_T'),
            'discount': PlyDiscount() if options['matrix'] is None
            else PlyDiscount(matrix=options['matrix'])}
        load = options['load']
        rule = "" if solver.strength_degradation == _DEFAULT_STRENGTH_DEGRADATION \
            else f", strength rule {solver.strength_degradation}"
        if load in _PROGRESSIVE_LOADS:
            path = solver.progressive_failure(resultants=_PROGRESSIVE_LOADS[load], **how)
            save_progressive_failure_to_json(path, out_path)
            if plot_path is not None:
                FEVisualizer.plot_progressive_failure(path, plot_path)
            assert path.retention is not None
            bound = " (lower bound: the step limit was reached)" \
                if path.stop == 'max_steps' else ""
            density = "" if path.crack_density is None else \
                f", up to {path.crack_density.max():.2g} matrix cracks per mm"
            text = (f"  {load}, {name}: first ply fails at {path.first_ply_stress:.4g} MPa, "
                    f"ultimate {path.ultimate_stress:.4g} MPa{bound} ({path.ultimate_mode}), "
                    f"{path.retention:.3f} of the void-free laminate{density}")
        else:
            env = solver.ultimate_envelope(load, **how)
            save_progressive_failure_to_json(env, out_path)
            if plot_path is not None:
                FEVisualizer.plot_ultimate_envelope(env, plot_path)
            low, angle = env.min_retention()
            text = (f"  {load}, {name}: ultimate load {env.reserve.min():.3g} to "
                    f"{env.reserve.max():.3g} times the first-ply-failure load; lowest "
                    f"retention {low:.3f} at {angle:.0f} deg")
    finally:
        logger.setLevel(level)
    cooled = "" if options.get('delta_T') is None \
        else f", residual stress of {options['delta_T']:g} K"
    return f"{text} ({options['criterion']}{rule}{cooled}) -> {out_path.name}"


def _run_envelope(options: dict, material, ply_angles, name: str, config: dict,
                  Vp: float, out_path: Path, *, porosity_degradation: str,
                  strength_degradation: str | None = None,
                  quiet_solver: bool = True, plot_path: Path | None = None) -> str:
    """The first-ply-failure envelope of a configuration (``--envelope``) on
    the production coupon mesh, written to ``out_path`` (and drawn to
    ``plot_path``). Returns a summary of two lines."""
    from .fe import FESolver, save_failure_envelope_to_json
    from .mesh import CompositeMesh
    from .pipeline import _default_mesh_resolution
    from .porosity_field import PorosityField

    level = logger.level
    if quiet_solver:
        logger.setLevel(max(level, logging.WARNING))
    try:
        pf = PorosityField(material, Vp, **config)
        mesh = CompositeMesh(pf, material,
                             *_default_mesh_resolution(material.n_plies, ply_angles),
                             ply_angles=ply_angles)
        solver = FESolver(
            mesh, material, pf, ply_angles=ply_angles,
            porosity_degradation=porosity_degradation,
            **({} if strength_degradation is None
               else {'strength_degradation': strength_degradation}))
        response = solver.in_plane(delta_T=options.get('delta_T'))
        envelope = response.failure_envelope(
            options['plane'], options['n_directions'],
            **({} if options['criterion'] is None
               else {'failure_criterion': options['criterion']}))
        save_failure_envelope_to_json(envelope, out_path, response=response)
        if plot_path is not None:
            from .viz import FEVisualizer
            FEVisualizer.plot_failure_envelope(envelope, plot_path)
    finally:
        logger.setLevel(level)

    def point(name_: str) -> str:
        p = envelope.axes[name_]
        retention = "" if not math.isfinite(p['retention']) \
            else f" ({p['retention']:.3f} of the void-free laminate)"
        return f"{name_} {p['load']:.4g} N/mm{retention}"

    lowest, angle = envelope.min_retention()
    stiffness = response.summary()['retention']
    return (f"  {options['plane']}, {name}: first-ply failure ({envelope.criterion}, "
            f"{envelope.region} elements"
            + ("" if envelope.strength_degradation == _DEFAULT_STRENGTH_DEGRADATION
               else f", strength rule {envelope.strength_degradation}")
            + ("" if envelope.delta_T is None
               else f", residual stress of {envelope.delta_T:g} K, itself at a failure "
                    f"index of {envelope.residual_failure_index:.3f}")
            + ") at " + "; ".join(point(n) for n in envelope.axes)
            + (f". Lowest retention {lowest:.3f} at {angle:.0f} deg"
               if math.isfinite(lowest) else "")
            + f". Stiffness retention Ex {stiffness['Ex']:.4f}, Ey "
              f"{stiffness['Ey']:.4f}, Gxy {stiffness['Gxy']:.4f}"
            + f"\n  Saved: {out_path}")


def _run_material_cards(fmt: str, material, ply_angles, name: str, config: dict,
                        Vp: float, out_path: Path, *, element: str,
                        porosity_degradation: str,
                        strength_degradation: str | None = None) -> str:
    """The material cards of one configuration (``--material-cards``),
    written to ``out_path``. Returns a one-line summary."""
    from .material_cards import ply_porosities, write_material_cards
    from .porosity_field import PorosityField

    pf = PorosityField(material, Vp, **config)
    write_material_cards(out_path, material, pf, fmt, ply_angles=ply_angles,
                         element=element,
                         porosity_degradation=porosity_degradation,
                         **({} if strength_degradation is None
                            else {'strength_degradation': strength_degradation}))
    plies = ply_porosities(pf)
    ids = [0] * len(plies) if pf.ply_stack is None else pf.ply_stack.ply_material_ids.tolist()
    n_materials = len(set(zip(np.round(plies, 9).tolist(), ids, strict=True)))
    in_situ = pf.ply_stack is not None and any(
        m.sigma_2t_in_situ is not None or m.tau_12_in_situ is not None
        for m in pf.ply_stack.materials)
    return (f"  {name}: {n_materials} material{'s' if n_materials != 1 else ''}, "
            f"ply void content {100.0 * plies.min():.2f} to "
            f"{100.0 * plies.max():.2f} %" + (", in-situ strengths" if in_situ else "")
            + f"\n  Saved: {out_path}")


def _durability_options(args, material) -> dict:
    """The fatigue and hygrothermal options, resolved; empty when none is
    given. ``ValueError`` names an option given without what it needs."""
    from .fatigue import FatigueModel

    def needs(flags: list[str], what: str) -> None:
        given = [f for f in flags if getattr(args, f.lstrip('-').replace('-', '_')) is not None]
        if given:
            raise ValueError(f"{', '.join(given)} need{'s' if len(given) == 1 else ''} {what}.")

    def finite(flag: str, low: float | None = None) -> float | None:
        value = getattr(args, flag.lstrip('-').replace('-', '_'))
        if value is not None and not (math.isfinite(value) and (low is None or value >= low)):
            bound = "" if low is None else f" >= {low:g}"
            raise ValueError(f"{flag} must be a finite number{bound}; got {value!r}.")
        return value

    if args.cycles is None:
        needs(['--mean-stress', '--stress-ratio', '--compression-stress-ratio',
               '--fatigue-porosity-slope'], '--cycles')
    if args.mean_stress is None:
        needs(['--stress-ratio', '--compression-stress-ratio'],
              '--mean-stress (without a mean-stress correction the S-N curve does '
              'not depend on R)')
    if args.service_temperature is None and args.moisture is None:
        needs(['--tg-dry'], '--service-temperature or --moisture')
    cycles = finite('--cycles', 1.0)
    slope = finite('--fatigue-porosity-slope', 0.0)
    T = finite('--service-temperature')
    M = finite('--moisture', 0.0)
    T_g = finite('--tg-dry')
    finite('--stress-ratio')
    finite('--compression-stress-ratio')
    if cycles is None and T is None and M is None:
        return {}

    R: dict[str, float] = {}
    if args.stress_ratio is not None:
        R.update({mode: float(args.stress_ratio) for mode in _TENSION_TYPE_MODES})
    if args.compression_stress_ratio is not None:
        R['compression'] = float(args.compression_stress_ratio)
    fatigue = None
    if args.mean_stress is not None or slope:
        fatigue = FatigueModel(mean_stress=args.mean_stress, porosity_slope=slope or 0.0)
        for mode, ratio in R.items():
            # A ratio the mode cannot see (e.g. R < 1 for compression).
            try:
                fatigue.knockdown_factor(mode, 10.0, ratio, Vp=0.0)
            except ValueError as exc:
                flag = '--compression-stress-ratio' if mode == 'compression' \
                    else '--stress-ratio'
                raise ValueError(f"{flag}: {exc}") from None
    environment = None
    if T is not None or M is not None:
        if T_g is None and material.T_g_dry is None:
            raise ValueError(
                "--service-temperature and --moisture need a dry glass-transition "
                "temperature: give --tg-dry, or a --material-file that sets "
                "T_g_dry (no preset does).")
        environment = {'T': float(material.T_ref) if T is None else float(T),
                       'M': float(material.M_ref) if M is None else float(M)}
    return {'cycles': cycles, 'R': R or None, 'fatigue_model': fatigue,
            'environment': environment, 'T_g_dry': T_g}


def _durability_solver(material, ply_angles, Vp: float, options: dict):
    """The empirical pipeline of the laminate at ``Vp`` with the fatigue
    model and dry T_g of ``options``: ``(material, mesh, solver)``."""
    from .pipeline import build_empirical_pipeline

    if options.get('T_g_dry') is not None:
        material = dataclasses.replace(material, T_g_dry=float(options['T_g_dry']))
    fatigue = options.get('fatigue_model')
    level = logger.level
    logger.setLevel(max(level, logging.WARNING))    # no mesh report for a table
    try:
        _, mesh, solver = build_empirical_pipeline(
            material, Vp, ply_angles=ply_angles,
            **({'solver_kwargs': {'fatigue_model': fatigue}} if fatigue else {}))
    finally:
        logger.setLevel(level)
    return material, mesh, solver


def _laminate_block(material, material_name: str, mesh) -> dict:
    return {'material': material_name,
            'ply_angles': [float(a) for a in mesh._ply_layup],
            'n_plies': int(material.n_plies),
            't_ply_mm': float(material.t_ply)}


def _run_durability(options: dict, material, material_name: str, ply_angles,
                    Vp: float, out_path: Path) -> list[str]:
    """The fatigue and hygrothermal knockdowns at one porosity level
    (``--cycles``, ``--service-temperature``), written to ``out_path``.
    Returns the lines of its summary."""
    from .reporting import durability_record, write_durability_json

    material, mesh, solver = _durability_solver(material, ply_angles, Vp, options)
    record = durability_record(solver, cycles=options['cycles'], R=options['R'],
                               environment=options['environment'])
    write_durability_json(out_path, record, _laminate_block(material, material_name, mesh),
                          void_volume_fraction=Vp)
    lines = []
    for mode, models in record['per_mode'].items():
        jw = models['judd_wright']
        lines.append(f"  {mode:<20} judd_wright {jw['knockdown']:.4f} (porosity "
                     f"{jw['static_knockdown']:.4f} x fatigue {jw['fatigue_knockdown']:.4f}"
                     f" x environment {jw['environment_knockdown']:.4f})")
    gov = record['governing']
    lines.append(f"  Governing: {gov['mode']} / {gov['model']}, knockdown "
                 f"{gov['knockdown']:.4f}")
    lines.append(f"  Saved: {out_path}")
    return lines


def _run_allowable(required: float, material, material_name: str, ply_angles,
                   out_path: Path, durability: dict | None = None) -> list[str]:
    """The allowable-porosity table of the laminate (``--required-knockdown``),
    at the fatigue and hygrothermal conditions of ``durability`` when given,
    written to ``out_path``. Returns the lines of its summary."""
    import warnings

    from .reporting import (
        allowable_porosity_record,
        fatigue_conditions,
        write_allowable_json,
    )

    options = durability or {}
    material, mesh, solver = _durability_solver(material, ply_angles, 0.0, options)
    conditions = {'cycles': options.get('cycles'), 'R': options.get('R'),
                  'environment': options.get('environment')}
    with warnings.catch_warnings():
        # The record flags an extrapolated entry itself.
        warnings.simplefilter("ignore", UserWarning)
        table = solver.get_all_allowable_porosities(required, **conditions)
    record = allowable_porosity_record(table)
    write_allowable_json(out_path, record, _laminate_block(material, material_name, mesh),
                         fatigue_conditions(solver, **conditions) if options else None)
    lines = [f"  {record['statement']}"]
    for mode, models in record['per_mode'].items():
        # A fatigue or environment factor can put a requirement out of reach.
        cells = [f"{model} " + ("not achievable" if entry['allowable_Vp_percent'] is None
                                else f"{entry['allowable_Vp_percent']:.2f}%")
                 + (" (extrapolated)" if entry['extrapolated'] else "")
                 for model, entry in models.items()]
        lines.append(f"  {mode:<20} " + ", ".join(cells))
    lines.append(f"  {record['basis']}")
    lines.append(f"  Saved: {out_path}")
    return lines


def _delamination_screening(options: dict, material, porosity_configs: dict,
                            Vp: float, out_path: Path, ply_angles='QI') -> str:
    """The solves and export of :func:`_run_delamination`."""
    from .fe import FESolver, knockdown_decomposition
    from .mesh import CompositeMesh
    from .pipeline import _default_mesh_resolution
    from .porosity_field import PorosityField

    config = _screened_config(options['config'], porosity_configs)
    if config not in porosity_configs:
        raise ValueError(f"Unknown --delam-config {config!r}; use one of "
                         f"{sorted(porosity_configs)}.")
    toughness = options['toughness']
    if toughness is not None:
        G_Ic, G_IIc, eta = toughness[:3]
        G_IIIc = toughness[3] if len(toughness) == 4 else None
        material = dataclasses.replace(material, G_Ic=G_Ic, G_IIc=G_IIc,
                                       G_IIIc=G_IIIc, bk_eta=eta)
    pf = PorosityField(material, Vp, **porosity_configs[config])
    # The 'QI' default is spelled as before, so the default path is unchanged.
    layup = {} if isinstance(ply_angles, str) and ply_angles == 'QI' \
        else {'ply_angles': ply_angles}
    mesh = CompositeMesh(
        pf, material,
        *_default_mesh_resolution(material.n_plies, ply_angles if layup else None),
        delaminations=[options['delamination']], **layup)
    loading = options['loading']
    degradation = options.get('porosity_degradation', _DELAM_DEFAULT_DEGRADATION)
    strength_rule = options.get('strength_degradation')
    solver = FESolver(mesh, material, pf, porosity_degradation=degradation, **layup,
                      **({} if strength_rule is None
                         else {'strength_degradation': strength_rule}))
    result = solver.solve(loading, toughness_knockdown=options['toughness_knockdown'])
    parts = knockdown_decomposition(mesh, material, pf, loading, total=result,
                                    porosity_degradation=degradation)
    growth = None
    if options.get('growth_steps'):
        growth = _grow_delamination(options, solver, result)
    FESolver.export_results(result, out_path, knockdown_decomposition=parts,
                            **({} if growth is None else {'growth': growth}))
    front = result.crack_front
    lam = result.fracture_load_factor
    where = ""
    if front is not None and front.governing is not None:
        row = front.governing
        where = (f" at x = {front.x[row]:.1f}, y = {front.y[row]:.1f} mm, "
                 f"psi = {front.psi[row]:.2f}")
    return (f"  {loading}, {config}: lambda_c = "
            f"{'n/a (no toughness)' if lam is None else f'{lam:.4g}'}{where}; "
            f"knockdown total {parts.total:.4f}, porosity only "
            f"{parts.porosity_only:.4f}, delamination only "
            f"{parts.delamination_only:.4f}"
            + ("; toughness knockdown uncalibrated"
               if front is not None and front.toughness_uncalibrated else "")
            + ("" if degradation == _DELAM_DEFAULT_DEGRADATION
               else f"; porosity degradation {_degradation_name(degradation)}")
            + ("" if growth is None else "\n" + _growth_line(growth))
            + f"\n  Saved: {out_path}")


def _grow_delamination(options: dict, solver, result):
    """The ``--delam-growth`` analysis of the screening model: quasi-static,
    or fatigue under the peak that is ``--fatigue-peak`` of the static
    critical load of ``result``."""
    from .fe._load_cases import _DEFAULT_APPLIED_STRAIN

    loading = options['loading']
    common = {'max_steps': options['growth_steps'],
              'toughness_knockdown': options['toughness_knockdown']}
    paris = options.get('paris')
    if paris is None:
        return solver.delamination_growth(loading, **common)
    lam = result.fracture_load_factor
    if lam is None or not math.isfinite(lam):
        raise ValueError(
            "--fatigue-peak is a fraction of the static critical load, and this "
            "delamination has none (no toughness data, or the load does not "
            "drive its front).")
    strain = options['fatigue_peak'] * lam * _DEFAULT_APPLIED_STRAIN[loading]
    return solver.fatigue_delamination_growth(loading, paris, applied_strain=strain,
                                              **common)


def _growth_line(growth) -> str:
    """One summary line of a ``--delam-growth`` analysis."""
    area = float(growth.released_area[-1])
    first, last = growth.load_factors[0], growth.load_factors[-1]
    if growth.paris is not None:
        return (f"  fatigue growth ({growth.paris.to_dict()['form']}, C = "
                f"{growth.paris.C:g} mm/cycle, m = {growth.paris.m:g}): "
                f"{area:.4g} mm^2 in {growth.cycles[-1]:.4g} cycles over "
                f"{growth.n_steps} steps; stopped: {growth.stop_reason}")
    return (f"  growth: {growth.n_steps} steps, {area:.4g} mm^2 released, "
            f"lambda_c {first:.4g} -> {last:.4g}; stopped: {growth.stop_reason}")


def _load_material_file(path: str):
    """The material of ``--material-file`` and the label of its run: the
    name stored in the file, or the file's own."""
    from .io import _material_from_document

    with open(path, encoding='utf-8') as f:
        try:
            document = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc}).") from None
    material, name = _material_from_document(document, path)
    return material, name or Path(path).stem


def _run_uq(args, material, Vp: float, out_path: Path, ply_angles=None) -> dict:
    """Propagate uncertainty for every loading mode at one porosity level.

    ``material`` is a preset name or a :class:`MaterialProperties`;
    ``ply_angles`` the layup when it is not the default.
    """
    from .empirical import EmpiricalSolver
    from .uq import propagate_uncertainty, save_uq_results_to_json

    layup = {} if ply_angles is None else {'ply_angles': ply_angles}
    results = {}
    for mode, strength_field in EmpiricalSolver.PRISTINE_STRENGTH_KEY.items():
        results[mode] = propagate_uncertainty(
            Vp, material, mode, 'judd_wright',
            covs={strength_field: args.uq_strength_cov},
            vp_cov=args.uq_vp_cov,
            coef_cov=args.uq_coef_cov,
            n_samples=args.uq_samples,
            method='lhs',
            seed=_UQ_DEFAULT_SEED if args.seed is None else args.seed,
            **layup,
        )
        kd = results[mode]['knockdown']['percentiles']
        ranking = results[mode]['sensitivity']['failure_stress']
        top = "" if ranking is None else (
            f"; failure stress driven most by {ranking['ranking'][0]['input']} "
            f"({100.0 * ranking['ranking'][0]['share']:.0f} %)")
        logger.info("  UQ %-18s knockdown p5/p50/p95 = %.3f / %.3f / %.3f%s",
                    mode, kd['p5'], kd['p50'], kd['p95'], top)
    save_uq_results_to_json(results, out_path)
    return results


class _DynamicStdoutHandler(logging.StreamHandler):
    """StreamHandler that resolves ``sys.stdout`` on every emit.

    Plain ``StreamHandler(sys.stdout)`` caches the stream reference at
    construction time, which breaks pytest's ``capsys`` fixture (it
    rebinds ``sys.stdout`` per-test). Looking it up lazily keeps the
    formatting identical to the old bare-``print`` output while
    remaining capturable.
    """

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value):
        # logging.StreamHandler.__init__ assigns ``self.stream`` -- accept
        # and ignore so the dynamic property above wins.
        pass


def _configure_cli_logging(*, quiet: bool, verbose: bool) -> None:
    """Wire the module ``logger`` for CLI use.

    Routes progress through the module logger so ``--quiet`` actually
    silences the run (issue #78). Attaches a stdout stream handler the
    first time the CLI is invoked so the output looks like the old
    bare-``print`` style.

    Parameters
    ----------
    quiet : bool
        Suppress INFO/DEBUG; only warnings and errors are surfaced.
    verbose : bool
        Lower the threshold to DEBUG.
    """
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    # Don't propagate to the root logger -- pytest's caplog and library
    # consumers (the Streamlit app) configure their own handlers and we
    # don't want duplicated lines.
    logger.propagate = False
    logger.setLevel(level)

    # Reuse any handler we already attached; otherwise add a simple
    # stdout stream so the formatting matches the old print()-based UX.
    if not any(getattr(h, "_porosity_cli", False) for h in logger.handlers):
        handler = _DynamicStdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._porosity_cli = True  # type: ignore[attr-defined]
        logger.addHandler(handler)


def _resolve_via_shim(name: str, fallback):
    """Look up ``name`` on the back-compat ``porosity_fe_analysis`` shim if
    it has been imported (so test ``monkeypatch.setattr`` on the shim is
    honoured), otherwise return ``fallback``.

    The shim re-exports the package's public surface, so attribute lookup
    on it usually returns the same object that lives in the package. Tests
    however historically patch the shim directly (``monkeypatch.setattr(
    porosity_fe_analysis, 'compare_configurations', spy)``) and expect the
    CLI to honour that patch. Going through the shim preserves that
    contract after the #119 split.
    """
    import sys as _sys
    shim = _sys.modules.get('porosity_fe_analysis')
    if shim is None:
        return fallback
    return getattr(shim, name, fallback)


def _write_vp_plots(viz, results: dict, artifacts: dict, output_dir: Path,
                    Vp_label: str) -> None:
    """Write the per-configuration and comparison PNGs for one porosity level."""
    for name in results:
        art = artifacts[name]
        viz.plot_porosity_field(
            art.porosity_field,
            save_path=output_dir / f"porosity_profile_{name}_{Vp_label}.png")
        viz.plot_mesh_3d(
            art.mesh,
            save_path=output_dir / f"porosity_mesh_3d_{name}_{Vp_label}.png")
        viz.plot_mesh_detail(
            art.mesh,
            save_path=output_dir / f"porosity_mesh_detail_{name}_{Vp_label}.png")
        viz.plot_damage_contour(
            art.mesh,
            art.empirical_solver,
            save_path=output_dir / f"porosity_damage_{name}_{Vp_label}.png",
            mode='compression', model='judd_wright')
    viz.plot_model_comparison(
        results,
        save_path=output_dir / f"porosity_comparison_{Vp_label}.png")


def main(argv: list[str] | None = None) -> int:
    """Argparse-driven entry point.

    Returns
    -------
    int
        ``0`` on success, ``2`` on bad input, ``3`` on a solver failure.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    materials = _resolve_via_shim('MATERIALS', MATERIALS)

    if args.list_methods:
        print(_methods_text())
        return 0
    if args.list_materials:
        for name in sorted(materials):
            print(name)
        return 0

    if args.quiet and args.verbose:
        parser.error("--quiet and --verbose are mutually exclusive.")

    _configure_cli_logging(quiet=args.quiet, verbose=args.verbose)

    if args.applied_stress is not None:
        logger.warning(
            "--applied-stress %g has no effect: the empirical sweep does not "
            "use an applied stress (IMPROVEMENT_PLAN 4.7).", args.applied_stress)
    else:
        args.applied_stress = _DEFAULT_APPLIED_STRESS

    explicit_material = args.material is not None
    custom_material = None
    if args.material_file is not None:
        if args.material is not None:
            parser.error("--material-file replaces --material: give one of them.")
        try:
            custom_material, args.material = _load_material_file(args.material_file)
        except (ValueError, OSError) as exc:
            parser.error(f"--material-file: {exc}")
    elif args.material is None:
        args.material = _DEFAULT_MATERIAL
    if custom_material is None and args.material not in materials:
        parser.error(
            f"Unknown material {args.material!r}. "
            f"Available presets: {sorted(materials)}."
        )

    # #127: resolve --vp / --vp-pct into a single list of fractions for the
    # rest of the pipeline. argparse already enforces mutual exclusion, so
    # at most one is non-None.
    if args.vp_pct is not None:
        args.vp = [pct / 100.0 for pct in args.vp_pct]
    elif args.vp is None:
        args.vp = list(DEFAULT_POROSITY_LEVELS)

    try:
        delamination = _delamination_options(args)
        ply_angles = _parse_layup_option(args.layup)
        material = _laminate_material(
            custom_material or materials[args.material], ply_angles, args.t_ply)
        durability = _durability_options(args, material)
        fe_uq = _fe_uq_options(args)
        open_hole = _open_hole_options(args)
        strength_rule = _strength_option(args)
        _uq_options(args)
        fe_criterion = _criterion_option(args)
        envelope = _envelope_options(args)
        progressive = _progressive_options(args)
        if args.delta_t is not None:
            if not (envelope or progressive):
                raise ValueError("--delta-t needs --envelope or --progressive.")
            if not math.isfinite(args.delta_t):
                raise ValueError(f"--delta-t must be a finite number of kelvin, got "
                                 f"{args.delta_t!r}.")
        stack = _ply_stack_option(args, materials, custom_material,
                                  explicit_material=explicit_material,
                                  delamination=bool(delamination),
                                  durability=bool(durability), fe_uq=bool(fe_uq))
        if args.in_situ is not None:
            if args.fe is None and args.material_cards is None \
                    and not (fe_uq or envelope or progressive):
                raise ValueError("--in-situ acts on the FE path: give --fe, --fe-uq, "
                                 "--envelope, --progressive and/or --material-cards.")
            if delamination:
                raise ValueError("--in-situ does not combine with --delamination.")
        fe_material = material if stack is None else stack
        if args.in_situ is not None:
            from .in_situ import in_situ_stack
            try:
                fe_material = in_situ_stack(
                    fe_material, ply_angles,
                    shear_nonlinearity=None if args.in_situ is True else args.in_situ)
            except ValueError as exc:
                raise ValueError(f"--in-situ: {exc}") from None
    except ValueError as exc:
        parser.error(str(exc))
    # Only what was asked for is passed on, so a default run calls the sweep
    # exactly as before.
    laminate: dict = {}
    if custom_material is not None:
        laminate['material'] = custom_material
    if args.layup is not None:
        laminate['ply_angles'] = ply_angles
    if args.t_ply is not None:
        laminate['t_ply'] = args.t_ply
    if args.card_element is not None and args.material_cards is None:
        parser.error("--card-element needs --material-cards.")
    if args.required_knockdown is not None and not (
            0.0 < args.required_knockdown <= 1.0):  # also rejects NaN
        hint = (f" (a percent? pass {args.required_knockdown / 100.0:g})"
                if 1.0 < args.required_knockdown <= 100.0 else "")
        parser.error(
            f"--required-knockdown {args.required_knockdown!r} must be the "
            f"fraction of the pristine strength to retain, in (0, 1]{hint}.")

    for Vp in args.vp:
        if not (0.0 <= Vp <= 1.0) or Vp != Vp:  # NaN-safe range check
            hint = ""
            if 1.0 < Vp <= 100.0:
                hint = (
                    f" (looks like a percentage; "
                    f"did you mean `--vp {Vp / 100.0:.4f}` or `--vp-pct {Vp}`?)"
                )
            parser.error(
                f"--vp value {Vp!r} is out of range; expected a finite "
                f"float in [0, 1] (a void *fraction*, not a percentage)."
                f"{hint}"
            )
    # Each level's files are named by its label (to 1e-4 %): two distinct
    # levels with one label would overwrite each other's output.
    labelled: dict[str, float] = {}
    for Vp in args.vp:
        label = _vp_label(Vp)
        other = labelled.setdefault(label, Vp)
        if other != Vp:
            parser.error(
                f"--vp values {other!r} and {Vp!r} would write the same output "
                f"files (label {label!r}); levels must differ by at least "
                f"1e-6 as a fraction (1e-4 %).")

    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"ERROR: cannot create output directory {str(output_dir)!r}: {exc}",
              file=sys.stderr)
        return 2

    # Resolve via the shim so tests that monkeypatch
    # ``porosity_fe_analysis.compare_configurations`` (and POROSITY_CONFIGS)
    # see their patch honoured at call time (#119).
    cmp_fn = _resolve_via_shim('compare_configurations', compare_configurations)
    save_fn = _resolve_via_shim('save_results_to_json', save_results_to_json)
    viz = _resolve_via_shim('FEVisualizer', FEVisualizer)
    porosity_configs = _resolve_via_shim('POROSITY_CONFIGS', POROSITY_CONFIGS)
    if args.configs is not None:
        unknown = [name for name in args.configs if name not in porosity_configs]
        if unknown:
            parser.error(
                f"Unknown --configs {', '.join(map(repr, unknown))}; use any of "
                f"{', '.join(porosity_configs)}.")
        porosity_configs = {name: porosity_configs[name]
                            for name in dict.fromkeys(args.configs)}
    try:
        porosity_configs = _configs_with_aspect(args, porosity_configs)
    except ValueError as exc:
        parser.error(str(exc))

    # With several workers and several porosity levels, send every
    # (Vp, config) pair to one process pool (IMPROVEMENT_PLAN 4.6) instead
    # of draining a fresh pool per level.
    precomputed: dict = {}
    if stack is None and _resolve_n_jobs(args.jobs) > 1 and len(set(args.vp)) > 1:
        sweep_fn = _resolve_via_shim('sweep_configurations', sweep_configurations)
        try:
            precomputed = sweep_fn(
                args.vp,
                material_name=args.material,
                applied_stress=args.applied_stress,
                configs=porosity_configs,
                seed=args.seed,
                n_jobs=args.jobs,
                return_artifacts=True,
                **laminate,
            )
        except ValueError as exc:
            print(f"ERROR: bad input: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - surface as solver failure
            print(f"ERROR: solver failure: {exc}", file=sys.stderr)
            return 3

    all_results = {}
    for Vp in (args.vp if stack is None else ()):
        Vp_label = _vp_label(Vp)
        if precomputed:
            results, artifacts = precomputed[float(Vp)]
        else:
            try:
                # ``return_artifacts=True`` because the --plots path needs the
                # live mesh / empirical_solver / porosity_field objects for
                # the FEVisualizer calls below (#44 item 3 migration).
                results, artifacts = cmp_fn(
                    Vp,
                    material_name=args.material,
                    applied_stress=args.applied_stress,
                    configs=porosity_configs,
                    seed=args.seed,
                    n_jobs=args.jobs,
                    return_artifacts=True,
                    **laminate,
                )
            except ValueError as exc:
                print(f"ERROR: bad input for Vp={Vp}: {exc}", file=sys.stderr)
                return 2
            except Exception as exc:  # noqa: BLE001 - surface as solver failure
                print(f"ERROR: solver failure for Vp={Vp}: {exc}", file=sys.stderr)
                return 3
        all_results[Vp_label] = results

        # Writing outputs keeps the 0/2/3 contract: an unwritable file is
        # an input/environment problem (2), anything else a failure (3).
        try:
            if args.plots:
                _write_vp_plots(viz, results, artifacts, output_dir, Vp_label)
            out_path = output_dir / f"porosity_analysis_results_{Vp_label}.json"
            save_fn(results, out_path, artifacts=artifacts)
        except OSError as exc:
            print(f"ERROR: cannot write output for Vp={Vp}: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - surface as a failure
            print(f"ERROR: writing output for Vp={Vp} failed: {exc}", file=sys.stderr)
            return 3

    if args.uq:
        if args.uq_samples <= 0:
            print("ERROR: --uq-samples must be a positive integer.", file=sys.stderr)
            return 2
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nUncertainty propagation: Vp = %.2f%% (scatter of the "
                        "coefficient: %s)", Vp * 100,
                        "between the published studies" if args.uq_coef_cov == 'studies'
                        else f"{args.uq_coef_cov:g}, as given")
            try:
                if laminate:
                    # The laminate's material; the default layup is 'QI'.
                    _run_uq(args, material, Vp,
                            output_dir / f"porosity_uq_{Vp_label}.json",
                            ply_angles=ply_angles)
                else:
                    _run_uq(args, args.material, Vp,
                            output_dir / f"porosity_uq_{Vp_label}.json")
            except (ValueError, OSError) as exc:
                print(f"ERROR: uncertainty propagation for Vp={Vp}: {exc}",
                      file=sys.stderr)
                return 2
            except Exception as exc:  # noqa: BLE001 - surface as a failure
                print(f"ERROR: uncertainty propagation for Vp={Vp} failed: {exc}",
                      file=sys.stderr)
                return 3

    if delamination:
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nDelamination screening (FE): Vp = %.2f%%", Vp * 100)
            try:
                line = _run_delamination(
                    delamination, material, porosity_configs,
                    Vp, output_dir / f"porosity_delamination_{Vp_label}.json",
                    quiet_solver=not args.verbose, ply_angles=ply_angles)
                logger.info("%s", line)
            except (ValueError, OSError) as exc:
                print(f"ERROR: delamination screening for Vp={Vp}: {exc}",
                      file=sys.stderr)
                return 2
            except Exception as exc:  # noqa: BLE001 - surface as a failure
                print(f"ERROR: delamination screening for Vp={Vp} failed: {exc}",
                      file=sys.stderr)
                return 3

    if args.fe is not None:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nFE solve (%s): Vp = %.2f%%", args.fe, Vp * 100)
            for name, config in porosity_configs.items():
                out_path = output_dir / f"porosity_fe_{args.fe}_{name}_{Vp_label}.json"
                try:
                    logger.info("%s", _run_fe(
                        args.fe, fe_material, ply_angles,
                        name, config, Vp, out_path,
                        porosity_degradation=degradation,
                        quiet_solver=not args.verbose,
                        **({'strength_degradation': strength_rule} if strength_rule else {}),
                        **({'failure_criterion': fe_criterion} if fe_criterion else {}),
                        **({'open_hole': open_hole} if open_hole else {})))
                    if open_hole and open_hole['fiber_fracture_energy'] is not None:
                        logger.info("%s", _run_open_hole_strength(
                            args.fe, open_hole, fe_material,
                            ply_angles, name, config, Vp,
                            output_dir / f"porosity_open_hole_strength_{args.fe}_{name}_"
                                         f"{Vp_label}.json",
                            porosity_degradation=degradation,
                            quiet_solver=not args.verbose,
                            **({'strength_degradation': strength_rule}
                               if strength_rule else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: FE solve for Vp={Vp}, {name}: {exc}",
                          file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: FE solve for Vp={Vp}, {name} failed: {exc}",
                          file=sys.stderr)
                    return 3

    if fe_uq:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nFE uncertainty (%s, random porosity fields): Vp = %.2f%%",
                        fe_uq['loading'], Vp * 100)
            for name, config in porosity_configs.items():
                out_path = (output_dir
                            / f"porosity_fe_uq_{fe_uq['loading']}_{name}_{Vp_label}.json")
                try:
                    logger.info("%s", _run_fe_uq(
                        fe_uq, fe_material, ply_angles,
                        name, config, Vp, out_path,
                        porosity_degradation=degradation,
                        seed=_UQ_DEFAULT_SEED if args.seed is None else args.seed,
                        quiet_solver=not args.verbose,
                        **({'strength_degradation': strength_rule} if strength_rule else {}),
                        **({'failure_criterion': fe_criterion} if fe_criterion else {}),
                        **({'open_hole': open_hole} if open_hole else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: FE uncertainty for Vp={Vp}, {name}: {exc}",
                          file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: FE uncertainty for Vp={Vp}, {name} failed: {exc}",
                          file=sys.stderr)
                    return 3

    if args.buckling is not None:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        references: dict = {}
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nLinear buckling (%s): Vp = %.2f%%", args.buckling, Vp * 100)
            for name, config in porosity_configs.items():
                out_path = (output_dir
                            / f"porosity_buckling_{args.buckling}_{name}_{Vp_label}.json")
                try:
                    logger.info("%s", _run_buckling(
                        args.buckling, fe_material, ply_angles, name, config, Vp,
                        out_path, porosity_degradation=degradation,
                        references=references, quiet_solver=not args.verbose,
                        **({'strength_degradation': strength_rule}
                           if strength_rule else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: buckling for Vp={Vp}, {name}: {exc}", file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: buckling for Vp={Vp}, {name} failed: {exc}",
                          file=sys.stderr)
                    return 3

    if envelope:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        plane_label = envelope['plane'].replace('-', '_')
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nFirst-ply-failure envelope (%s): Vp = %.2f%%",
                        envelope['plane'], Vp * 100)
            for name, config in porosity_configs.items():
                stem = f"porosity_envelope_{plane_label}_{name}_{Vp_label}"
                try:
                    logger.info("%s", _run_envelope(
                        envelope, fe_material, ply_angles,
                        name, config, Vp, output_dir / f"{stem}.json",
                        porosity_degradation=degradation,
                        quiet_solver=not args.verbose,
                        plot_path=output_dir / f"{stem}.png" if args.plots else None,
                        **({'strength_degradation': strength_rule}
                           if strength_rule else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: envelope for Vp={Vp}, {name}: {exc}", file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: envelope for Vp={Vp}, {name} failed: {exc}",
                          file=sys.stderr)
                    return 3

    if progressive:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        load_label = progressive['load'].replace('-', '_')
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nProgressive failure (%s): Vp = %.2f%%",
                        progressive['load'], Vp * 100)
            for name, config in porosity_configs.items():
                stem = f"porosity_progressive_{load_label}_{name}_{Vp_label}"
                try:
                    logger.info("%s", _run_progressive(
                        progressive, fe_material, ply_angles,
                        name, config, Vp, output_dir / f"{stem}.json",
                        porosity_degradation=degradation,
                        quiet_solver=not args.verbose,
                        plot_path=output_dir / f"{stem}.png" if args.plots else None,
                        **({'strength_degradation': strength_rule}
                           if strength_rule else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: progressive failure for Vp={Vp}, {name}: {exc}",
                          file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: progressive failure for Vp={Vp}, {name} failed: {exc}",
                          file=sys.stderr)
                    return 3

    if args.material_cards is not None:
        degradation = args.porosity_degradation or _DELAM_DEFAULT_DEGRADATION
        element = args.card_element or _CARD_ELEMENTS[0]
        suffix = _CARD_SUFFIX[args.material_cards]
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nMaterial cards (%s, %s elements): Vp = %.2f%%",
                        args.material_cards, element, Vp * 100)
            for name, config in porosity_configs.items():
                out_path = output_dir / f"porosity_cards_{name}_{Vp_label}{suffix}"
                try:
                    logger.info("%s", _run_material_cards(
                        args.material_cards, fe_material, ply_angles, name, config,
                        Vp, out_path, element=element,
                        porosity_degradation=degradation,
                        **({'strength_degradation': strength_rule}
                           if strength_rule else {})))
                except (ValueError, OSError) as exc:
                    print(f"ERROR: material cards for Vp={Vp}, {name}: {exc}",
                          file=sys.stderr)
                    return 2
                except Exception as exc:  # noqa: BLE001 - surface as a failure
                    print(f"ERROR: material cards for Vp={Vp}, {name} failed: "
                          f"{exc}", file=sys.stderr)
                    return 3

    if durability:
        for Vp in args.vp:
            Vp_label = _vp_label(Vp)
            logger.info("\nFatigue and environment (empirical): Vp = %.2f%%", Vp * 100)
            try:
                for line in _run_durability(
                        durability, material, args.material, ply_angles, Vp,
                        output_dir / f"porosity_durability_{Vp_label}.json"):
                    logger.info("%s", line)
            except (ValueError, OSError) as exc:
                print(f"ERROR: fatigue and environment for Vp={Vp}: {exc}",
                      file=sys.stderr)
                return 2
            except Exception as exc:  # noqa: BLE001 - surface as a failure
                print(f"ERROR: fatigue and environment for Vp={Vp} failed: {exc}",
                      file=sys.stderr)
                return 3

    if args.required_knockdown is not None:
        logger.info("\nAllowable porosity: %g%% of pristine strength retained",
                    args.required_knockdown * 100)
        try:
            for line in _run_allowable(
                    args.required_knockdown, material, args.material, ply_angles,
                    output_dir / "porosity_allowable.json",
                    **({'durability': durability} if durability else {})):
                logger.info("%s", line)
        except (ValueError, OSError) as exc:
            print(f"ERROR: allowable porosity: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - surface as a failure
            print(f"ERROR: allowable porosity failed: {exc}", file=sys.stderr)
            return 3

    if args.plots and all_results:
        try:
            viz.plot_knockdown_curves(
                all_results,
                save_path=output_dir / "porosity_knockdown_curves.png")
        except OSError as exc:
            print(f"ERROR: cannot write knockdown curves: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - surface as a failure
            print(f"ERROR: plotting knockdown curves failed: {exc}", file=sys.stderr)
            return 3

    _bar = "=" * 70
    logger.info("\n%s", _bar)
    logger.info("COMPLETE ANALYSIS FINISHED")
    logger.info("%s", _bar)
    if stack is not None:
        logger.info("Ply stack: %d plies, %g mm: %s (layup %s)", stack.n_plies,
                    stack.total_thickness, stack.spec, args.layup or 'QI')
    else:
        logger.info("Material: %s", args.material)
    if stack is None and laminate:
        logger.info("Laminate: %d plies of %g mm, layup %s", material.n_plies,
                    material.t_ply, args.layup or 'QI')
    if isinstance(fe_material, PlyStack) and args.in_situ is not None:
        from .fe.failure import _in_plane_matrix_strengths
        logger.info("In-situ strengths (FE path), MPa, bottom ply first: Y_t %s; S_12 %s",
                    *(', '.join(f"{value:.0f}" for value in values) for values in
                      zip(*map(_in_plane_matrix_strengths, fe_material.ply_materials),
                          strict=True)))
    logger.info("Porosity levels analyzed: %s",
                [f"{v*100:.2f}%" for v in args.vp])
    logger.info("Configurations: %s", list(porosity_configs.keys()))
    logger.info("Output directory: %s", output_dir.resolve())
    return 0
