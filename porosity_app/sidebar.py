"""The sidebar inputs.

Split out of ``app.py`` (#224); ``app`` re-exports every name.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import warnings
from pathlib import PurePath

import streamlit as st

from porosity_fe import (
    MATERIALS,
    CompositeMesh,
    Delamination,
    PorosityField,
    mmb_lever_length,
)
from porosity_fe.fracture_specimens import (
    _D6671_MODE_RATIO,
)
from porosity_fe.homogenization import _DEFAULT_VOID_SHAPES
from porosity_fe.io import _dumps_json, _material_document, _material_from_document
from porosity_fe.mesh import _layers_merge_angles
from porosity_fe.pipeline import _default_mesh_resolution
from porosity_fe.reporting import (
    parse_layup,
)

from .config import (
    _CFG_DEFAULTS,
    _CRITERION_LABELS,
    _DELAMINATION_SHAPES,
    _DISTRIBUTION_OPTIONS,
    _FLEXURE_MODES,
    _FRACTURE_MODES,
    _FRACTURE_UQ_FIELDS,
    _FRACTURE_UQ_SAMPLES,
    _LOADING_LABELS,
    _NZ_SLIDER_MAX,
    _PLATE_DEFAULT,
    _POROSITY_DEGRADATION_LABELS,
    _STRENGTH_DEGRADATION_LABELS,
    _THERMAL_OPTIONS,
    _TOUGHNESS_LAW_LABELS,
    _VOID_ASPECT_DEFAULT,
    _VOID_SHAPES,
    STRETCH,
    _config_to_key,
    _delta_T_suggestion,
    _fracture_specimen_mesh,
    _resolving_nz,
)
from .scenario import (
    CUSTOM_MATERIAL_KEY,
    SCENARIO_INPUTS,
    FilledNote,
    apply_scenario,
    custom_material_label,
    custom_material_record,
    material_options,
    parse_scenario,
    resolve_material,
    scenario_document,
    serialise_scenario,
)
from .sections import panel_tab, research_note

# ======================================================================
# Streamlit UI
# ======================================================================

#: Default layup of the sidebar (24-ply quasi-isotropic).
_DEFAULT_LAYUP = "[0/45/-45/90]_3s"


def _seed(key: str, default) -> None:
    """Give a keyed widget its default through the session state.

    A widget created with both a ``value=`` and a value set in the session
    state makes Streamlit warn, and a loaded scenario sets the inputs
    through the session state: so the inputs it restores take their
    default here and are created without ``value=``. Must run before the
    widget is created in the script run.
    """
    if key not in st.session_state:
        st.session_state[key] = default


def _mark_research(key: str, what: str) -> None:
    """Caption that marks an input as turning on the research method ``key``
    (nothing when the method is established)."""
    note = research_note(key, what)
    if note:
        st.caption(note)


def _material(material_name: str):
    """The material of a Material entry: a preset, or the custom material."""
    return resolve_material(material_name, st.session_state)


def _ilss_specimen_caption(n_plies: int, t_ply: float, nz: int) -> str:
    """Sidebar note: the ILSS FE solve uses the D2344 specimen, not the coupon."""
    if not n_plies:
        return ("ILSS: the FE solve uses the ASTM D2344 short-beam specimen "
                "(span 4h, 6h × 2h).")
    h = n_plies * float(t_ply)
    return (f"ILSS: the FE solve uses the ASTM D2344 short-beam specimen, "
            f"{6 * h:.1f} × {2 * h:.1f} × {h:.2f} mm on a {4 * h:.1f} mm span, "
            f"meshed 24 × 8 × {nz} (nz from this setting; nx and ny apply to "
            f"the other modes).")


def _flexure_specimen_caption(loading: str, n_plies: int, t_ply: float, nz: int) -> str:
    """Sidebar note: a flexure FE solve uses the D7264 specimen, not the coupon."""
    procedure = ("procedure A, three-point: load at mid-span"
                 if _FLEXURE_MODES[loading] == "3pt" else
                 "procedure B, four-point: loads at the quarter points")
    if not n_plies:
        return (f"Flexure (FE only): the FE solve uses the ASTM D7264 specimen "
                f"({procedure}; span 32h, 13 mm wide).")
    h = n_plies * float(t_ply)
    return (f"Flexure (FE only): the FE solve uses the ASTM D7264 specimen "
            f"({procedure}), {h:.2f} mm thick on a {32 * h:.1f} mm span (32:1), "
            f"13 mm wide, about {1.2 * 32 * h:.0f} mm long, with {nz} element "
            f"layers (nz from this setting; nx and ny follow the span). There "
            f"is no empirical flexure knockdown.")


def _fracture_specimen_size(loading_mode: str, material_name: str, angles: list,
                            t_ply: float, nz: int, crack_length: float | None,
                            mode_ratio: float | None) -> tuple[int, int, int] | None:
    """``(nx, ny, nz)`` of the DCB / ENF / MMB specimen the FE solves, or
    ``None`` when it cannot be built (the run reports why). Built the way
    the run builds it (about 10 ms): the specimen ignores the coupon's nx
    and ny, and its graded mesh is usually far larger."""
    try:
        material = dataclasses.replace(_material(material_name), n_plies=len(angles),
                                       t_ply=float(t_ply))
        cfg = {"nz": int(nz), "angles": list(angles), "crack_length": crack_length,
               "mmb_mode_ratio": mode_ratio}
        logger = logging.getLogger("porosity_fe_analysis")
        level = logger.level
        logger.setLevel(logging.WARNING)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mesh = _fracture_specimen_mesh(
                    loading_mode, PorosityField(material, 0.0), material, cfg)
        finally:
            logger.setLevel(level)
    except (ValueError, KeyError):
        return None
    return int(mesh.nx), int(mesh.ny), int(mesh.nz)


def _validate_layup_inline():
    """On-change callback: validate the layup string and stash a status tuple.

    Stored as st.session_state["_layup_status"] = (level, message) where
    level is "ok" or "err". Called by the layup text input's on_change hook
    so the user gets immediate feedback on typos like '_3z' vs '_3s'
    (issue #126), instead of waiting for a full analysis run.
    """
    raw = st.session_state.get("layup_input", "")
    if not raw.strip():
        st.session_state["_layup_status"] = ("err", "Layup string is empty.")
        return
    try:
        parse_layup(raw)
        st.session_state["_layup_status"] = ("ok", "✓ valid")
    except ValueError as exc:
        st.session_state["_layup_status"] = ("err", str(exc))


def _apply_nz_fix(nz: int) -> None:
    """On-click callback: switch on Expert mode with the ``nz`` slider at ``nz``."""
    st.session_state["expert_mode"] = True
    st.session_state["mesh_nz"] = int(nz)


def _sync_default_nz(nz_default: int) -> None:
    """Keep the Expert-mode ``nz`` slider on the default until the user moves it.

    The default is one element layer per ply, so it changes with the layup.
    The slider follows it while it still shows the previous default (or has
    no value yet); a value the user set, by hand or with "Use nz = ...",
    stays. Must run before the slider is created in the script run.
    """
    previous = st.session_state.get("_mesh_nz_default")
    current = st.session_state.get("mesh_nz")
    if current is None or current == previous:
        st.session_state["mesh_nz"] = min(int(nz_default), _NZ_SLIDER_MAX)
    st.session_state["_mesh_nz_default"] = min(int(nz_default), _NZ_SLIDER_MAX)


def _set_delta_T(value: float) -> None:
    """On-click callback: put ``value`` (K) into the ΔT input."""
    st.session_state["thermal_delta_T"] = float(value)


def _offer_nz_fix(nz_fix: int | None, key: str) -> None:
    """Button that applies ``nz = nz_fix`` (Expert mode), when it fits the slider."""
    if nz_fix is None:
        return
    if nz_fix > _NZ_SLIDER_MAX:
        st.caption(
            f"Resolving this layup needs nz = {nz_fix}, above the nz slider's "
            f"maximum ({_NZ_SLIDER_MAX}); use a layup with fewer plies for "
            f"the thermal solve.")
        return
    st.button(
        f"Use nz = {nz_fix}", key=key, on_click=_apply_nz_fix, args=(nz_fix,),
        help="Switches on Expert mode and sets the nz slider; then run the "
             "analysis again.",
    )


def _build_thermal_inputs(material_name: str) -> tuple[str, float | None]:
    """Sidebar thermal controls; return ``(thermal_mode, delta_T)``.

    Shown only for a material with lamina CTEs (``material.has_cte``);
    otherwise a caption says why the option is unavailable. ``delta_T``
    has no default: the input starts empty and the Run button stays
    disabled until it is filled, by hand or with the labelled suggestion.
    """
    st.subheader("Thermal residual stress (FE)")
    material = _material(material_name)
    if not material.has_cte:
        with_cte = ", ".join(n for n, m in MATERIALS.items() if m.has_cte) or "none"
        kind = "preset" if material_name in MATERIALS else "material"
        st.caption(
            f"Unavailable for {material_name}: the {kind} has no lamina "
            f"thermal expansion coefficients (alpha_1, alpha_2), and the "
            f"solver does not guess them. Presets with CTEs: {with_cte}.")
        return "off", None
    choice = st.radio(
        "FE thermal load",
        options=list(_THERMAL_OPTIONS),
        index=0,
        key="thermal_choice",
        help=(
            "Cure residual stress of the free-standing laminate under a "
            "uniform temperature change ΔT. 'Add ... to the mechanical case' "
            "superposes it on the FE solve of the loading mode above (the "
            "residual stress forms before the laminate is gripped); 'Thermal "
            "only' solves it alone. The empirical knockdowns do not change."
        ),
    )
    thermal_mode = _THERMAL_OPTIONS[choice]
    if thermal_mode == "off":
        return "off", None
    delta_T = st.number_input(
        "ΔT (K), negative = cool-down",
        min_value=-1000.0, max_value=1000.0, value=None, step=5.0,
        format="%.1f", key="thermal_delta_T", placeholder="required",
        help=(
            "Temperature change from the stress-free state, "
            "T_service − T_stress_free, in K (the same number as the "
            "difference in °C). Negative for the cool-down after cure. "
            "There is no default."
        ),
    )
    suggestion, basis = _delta_T_suggestion(material)
    st.caption(f"Suggestion, not applied: ΔT ≈ {suggestion:g} K ({basis}).")
    st.button(f"Use suggestion ({suggestion:g} K)", key="thermal_use_suggestion",
              on_click=_set_delta_T, args=(suggestion,))
    if delta_T is None:
        st.info("Enter ΔT to run the analysis with the thermal load.")
    return thermal_mode, (None if delta_T is None else float(delta_T))


def _build_fracture_specimen_inputs(loading_mode: str, material_name: str,
                                    n_plies: int, t_ply: float
                                    ) -> tuple[float | None, float | None]:
    """Crack length (and MMB mode ratio) of a fracture specimen; return
    ``(crack_length, mmb_mode_ratio)``, both ``None`` for the other modes."""
    if loading_mode not in _FRACTURE_MODES:
        return None, None
    standard, specimen, a0_default, load = _FRACTURE_MODES[loading_mode]
    # The thermal choice comes later in the sidebar: read it from the
    # session. Thermal only solves the free-standing coupon, not the
    # specimen, so its inputs would change nothing (but the cache key).
    if (_material(material_name).has_cte
            and _THERMAL_OPTIONS.get(st.session_state.get("thermal_choice"))
            == "thermal_only"):
        st.caption(
            f"Thermal only (below): the FE solves the free-standing laminate, "
            f"not the {standard} {specimen}, so the specimen's inputs do not "
            f"apply.")
        return None, None
    st.caption(
        f"FE only, for test planning: the {standard} {specimen} with the "
        f"laminate above (the standards test unidirectional laminates, e.g. "
        f"[0]_24), the insert at the mid-plane. It reports the compliance and "
        f"the critical {load} P_c = λ_c · P; enter the toughness below. The "
        f"default dimensions are a reading of the standard, not checked "
        f"against it.")
    _seed(f"frac_a0_{loading_mode}", float(a0_default))
    crack_length = st.number_input(
        "Crack length a0 (mm)", min_value=1.0, max_value=500.0,
        step=1.0, format="%.1f",
        key=f"frac_a0_{loading_mode}",
        help=("Insert length from the load line (DCB), from the support under "
              "the cracked end (ENF) or from the hinge line (MMB)."),
    )
    mode_ratio = None
    if loading_mode == "mmb":
        _seed("frac_mmb_ratio", float(_D6671_MODE_RATIO))
        mode_ratio = st.number_input(
            "Mode ratio G_II / G_T (MMB lever)", min_value=0.05, max_value=1.0,
            step=0.05, format="%.2f",
            key="frac_mmb_ratio",
            help=("Sets the lever length by beam theory "
                  "(mmb_lever_length); the FE mode mix differs by a few per "
                  "cent and is reported with the results."),
        )
        try:
            material = dataclasses.replace(
                _material(material_name), t_ply=float(t_ply),
                n_plies=int(n_plies) or _material(material_name).n_plies)
            c = mmb_lever_length(material, float(mode_ratio),
                                 crack_length=float(crack_length))
            st.caption(f"Lever length c = {c:.1f} mm (beam theory, "
                       f"unidirectional arms).")
        except ValueError as exc:
            st.caption(f"No lever for this mode ratio: {exc}")
    return float(crack_length), (None if mode_ratio is None else float(mode_ratio))


def _build_strength_degradation_input() -> str:
    """Rule of the FE ply strengths (``FESolver(strength_degradation=)``);
    return its key, ``"empirical"`` (the default) or ``"stiffness"``."""
    choice = st.selectbox(
        "FE strength rule",
        options=list(_STRENGTH_DEGRADATION_LABELS),
        format_func=_STRENGTH_DEGRADATION_LABELS.__getitem__,
        index=0, key="strength_degradation",
        help=("How the local porosity degrades the ply strengths in the FE "
              "solve. Calibrated empirical law (default): each ply strength "
              "follows the Judd-Wright law of its mode at the element's own "
              "void content. Stiffness heuristic: each strength follows the "
              "square root of a stiffness retention, which is not fitted "
              "to tests and loses far less strength than the validation "
              "data. Only the FE failure indices, load factors and "
              "onset check change; the stiffness, the knockdown and the "
              "empirical results do not (theory page: Failure). "
              + research_note("degradation_options", "The stiffness heuristic")),
    )
    if choice == "empirical":
        st.caption(
            "The empirical coefficients were fitted to laminate coupons up to "
            "5 % average void content; here each ply strength takes its "
            "mode's coefficient at the element's local void content. "
            "First-ply failure of a multidirectional laminate in tension "
            "stays below its ultimate strength under either rule.")
    else:
        _mark_research("degradation_options", "The stiffness heuristic")
    return str(choice)


#: Session state: the void shape that came with the stiffness rule, not chosen.
_VOID_SHAPE_SET = "_void_shape_set"
#: The void shape that comes with each stiffness rule (see :func:`_follow_void_shape`).
_RULE_VOID_SHAPES = {**_DEFAULT_VOID_SHAPES, "directional": "flat"}


def _follow_void_shape() -> None:
    """On-change callback of the stiffness rule: give it the void shape it was checked
    with, as the library does for a field without one, unless the user chose a shape.

    So an older rule alone gives the numbers of the release it was the default of.
    The directional one takes flat voids here: it is there for them, and spheres
    would make it the isotropic one.
    """
    state = st.session_state
    shape = state.get("void_shape_select", "flat")
    chosen = shape != state.get(_VOID_SHAPE_SET, _RULE_VOID_SHAPES["long_voids"]) or (
        shape == "flat" and state.get("void_aspect", _VOID_ASPECT_DEFAULT) != _VOID_ASPECT_DEFAULT)
    if not chosen:
        state["void_shape_select"] = state[_VOID_SHAPE_SET] = \
            _RULE_VOID_SHAPES[state["porosity_degradation"]]


def _build_porosity_degradation_input(void_shape: str) -> str:
    """FE porosity degradation mapping (``FESolver(porosity_degradation=)``);
    return its key, ``"long_voids"`` (the default), ``"diluted"``,
    ``"isotropic"`` or ``"directional"``."""
    choice = st.selectbox(
        "FE porosity degradation",
        options=list(_POROSITY_DEGRADATION_LABELS),
        format_func=_POROSITY_DEGRADATION_LABELS.__getitem__,
        index=0, key="porosity_degradation", on_change=_follow_void_shape,
        help=("How the local porosity degrades the ply stiffness in the FE "
              "solve. Long voids (default): they run along the fibres and thicken "
              "the plies; the flatter they are, the less they cost in the plane "
              "and the more through the thickness. Every modulus is that of the "
              "porous laminate at its own thickness, as a test measures it. "
              "Diluted: the voids sit in the resin between the fibres and thicken "
              "the plies. Isotropic: the voids replace resin; every "
              "modulus is that at the thickness of the void-free laminate. "
              "Directional: as isotropic, but the matrix keeps its directions, "
              "so flat (penny) voids lie in the ply plane and weaken E33, G13 "
              "and G23 more than the in-plane moduli; the interlaminar "
              "strengths Z_t, S_13 and S_23 too, but only with the stiffness "
              "heuristic as FE strength rule (theory pages: Micromechanics, "
              "Failure). "
              + research_note("degradation_options", "Directional degradation")
              + " Each rule was checked with voids of one shape: flat for long voids, "
                "spherical for diluted and isotropic. Void shape above follows the rule until you "
                "choose one yourself."),
    )
    if choice in ("long_voids", "diluted"):
        st.caption(
            "Enter the ply thickness of the porous laminate, voids included. "
            "With that of a void-free one the FE stiffness comes out about 1 % "
            "too low per 1 % voids; the isotropic mapping is for that case.")
    elif choice == "isotropic":
        st.caption(
            "Enter the ply thickness of the void-free laminate. The moduli are "
            "then higher than a test on the porous laminate gives, which divides "
            "by its own thickness.")
    else:
        st.caption(
            "Directional degradation is uncalibrated: it has not been checked "
            "against measured out-of-plane constants of porous laminates. FE "
            "only: the empirical knockdowns do not know the void shape."
            + (" Spherical voids give the same results as the isotropic mapping; "
               "it matters for penny and cylindrical voids."
               if void_shape == "spherical" else ""))
        _mark_research("degradation_options", "Directional degradation")
    if choice in ("diluted", "isotropic"):
        st.caption(
            "The voids are spheres, the shape this rule was checked with."
            if void_shape == _DEFAULT_VOID_SHAPES[choice] else
            f"This rule was checked with spherical voids. The run takes the {void_shape} "
            f"ones chosen above"
            + (", so it does not give the numbers of 1.2." if choice == "isotropic" else "."))
    return str(choice)


def _build_onset_inputs() -> tuple[bool, float | None]:
    """Opt-in interface onset check; return ``(onset, x_avg)``."""
    onset = st.checkbox(
        "Interface delamination onset (Brewer-Lagace)", key="onset_on",
        help=("Adds the stress-based onset check of every ply interface to "
              "the FE solve: the interlaminar tractions averaged over x_avg "
              "against porosity-degraded strengths, with the critical "
              "interface, location and onset load factor. Post-processing "
              "only; it needs nz a multiple of the ply count for every "
              "interface to be a node layer."),
    )
    _mark_research("interface_onset", "The onset check")
    if not onset:
        return False, None
    x_avg = st.number_input(
        "Averaging length x_avg (mm)", min_value=0.0, max_value=50.0,
        value=None, step=0.05, format="%.3f", key="onset_x_avg",
        placeholder="one ply thickness",
        help=("Side of the square averaging window. Empty: one ply thickness "
              "(Kim & Soni). A calibration parameter: free-edge values depend "
              "on it and on the mesh."),
    )
    return True, None if x_avg is None else float(x_avg)


def _build_delamination_inputs(loading_mode: str, thermal_mode: str,
                               n_plies: int, t_ply: float
                               ) -> tuple[Delamination | None, bool, str | None]:
    """Opt-in explicit delamination (an NDI indication) of the FE mesh.

    Returns ``(delamination, knockdown_split, problem)``: the
    :class:`Delamination` (``None`` when off), whether to split the
    knockdown by defect, and why the run is blocked (``None`` when it is
    not).
    """
    st.subheader("Delamination (FE)")
    if loading_mode in _FRACTURE_MODES and thermal_mode != "thermal_only":
        st.caption("The fracture specimen's insert is its delamination.")
        return None, False, None
    on = st.checkbox(
        "Add a delamination (NDI indication)", key="delam_on",
        help=("An explicit interlaminar crack at one ply interface, separate "
              "from the porosity: the FE solve reports the energy release "
              "rates along its front and, with toughness data, the load "
              "factor at which it starts to grow."),
    )
    _mark_research("porous_toughness", "The margin of a delamination")
    if not on:
        return None, False, None
    k_max = max(int(n_plies) - 2, 0)
    _seed("delam_interface", max(int(n_plies) // 2 - 1, 0))
    interface = st.number_input(
        "Interface k", min_value=0, max_value=200,
        step=1, key="delam_interface",
        help=("Interface k lies between ply k and ply k + 1 counted from the "
              "bottom, 0-based (plies k + 1 and k + 2 counted from 1). The "
              "mid-plane of an n-ply laminate is n/2 - 1."),
    )
    problem = None
    if n_plies and int(interface) > k_max:
        problem = (f"Interface {int(interface)} does not exist: the "
                   f"{n_plies}-ply laminate has interfaces 0 to {k_max}.")
        st.error(problem)
    elif n_plies:
        h = n_plies * float(t_ply)
        z = (int(interface) + 1) * float(t_ply)
        st.caption(f"Between plies {int(interface) + 1} and {int(interface) + 2} "
                   f"from the bottom: {z:.2f} mm above the bottom face, "
                   f"{h - z:.2f} mm below the top.")
    shape = st.selectbox("Planform", options=list(_DELAMINATION_SHAPES),
                         format_func=_DELAMINATION_SHAPES.__getitem__,
                         key="delam_shape")
    plate = (st.session_state.get("plate_length", _PLATE_DEFAULT[0]),
             st.session_state.get("plate_width", _PLATE_DEFAULT[1]))
    st.caption(f"Position and size in mm on the FE mesh: the {plate[0]:g} × "
               f"{plate[1]:g} mm coupon (x along the load; the ILSS and flexure "
               f"specimens have their own size, in the Overview after a run).")
    c1, c2 = st.columns(2)
    try:
        if shape == "strip":
            with c1:
                _seed("delam_x_start", 20.0)
                x0 = st.number_input("x start (mm)", step=1.0,
                                     format="%.2f", key="delam_x_start")
            with c2:
                _seed("delam_x_end", 30.0)
                x1 = st.number_input("x end (mm)", step=1.0,
                                     format="%.2f", key="delam_x_end")
            delamination = Delamination.strip(int(interface), float(x0), float(x1))
        else:
            with c1:
                _seed("delam_xc", 25.0)
                xc = st.number_input("Centre x (mm)", step=1.0,
                                     format="%.2f", key="delam_xc")
                _seed("delam_lx", 10.0)
                lx = st.number_input("Length along x (mm)", min_value=0.01,
                                     step=1.0, format="%.2f",
                                     key="delam_lx")
            with c2:
                _seed("delam_yc", 10.0)
                yc = st.number_input("Centre y (mm)", step=1.0,
                                     format="%.2f", key="delam_yc")
                _seed("delam_wy", 6.0)
                wy = st.number_input("Width along y (mm)", min_value=0.01,
                                     step=1.0, format="%.2f",
                                     key="delam_wy")
            build = Delamination.ellipse if shape == "ellipse" else Delamination.rectangle
            delamination = build(int(interface), (float(xc), float(yc)),
                                 (0.5 * float(lx), 0.5 * float(wy)))
    except ValueError as exc:
        problem = str(exc)
        st.error(problem)
        return None, False, problem
    if thermal_mode == "thermal_only":
        st.caption("The knockdown split by defect needs a mechanical load; "
                   "thermal only has none, so it is not computed.")
        return delamination, False, problem
    _seed("delam_split", True)
    split = st.checkbox(
        "Split the knockdown by defect (2 more FE solves)",
        key="delam_split",
        help=("Also solves the laminate with the porosity but no delamination, "
              "and with the delamination but no porosity, so the "
              f"{panel_tab('porous_toughness')} tab shows which defect costs "
              "the stiffness (knockdown_decomposition)."),
    )
    return delamination, bool(split), problem


def _build_toughness_inputs(material=None) -> tuple[dict, str | None]:
    """Interlaminar toughness and its porosity knockdown; return the config
    fields and why the run is blocked (``None`` when it is not).

    When the selected ``material`` preset carries toughness (today
    ``IM7_8552_epoxy``), an empty field keeps the preset's value: the
    analysis overrides the preset only with the fields entered here."""
    preset = material if material is not None and material.has_toughness else None
    st.subheader("Interlaminar toughness (FE)")
    if preset is None:
        st.caption(
            "This material preset carries no interlaminar toughness: enter "
            "measured initiation (or precracked) values for your material, in "
            "N/mm (= kJ/m²). Without G_Ic, G_IIc and η the FE reports the "
            "energy release rates only, no fracture load factor.")
    else:
        st.caption(
            f"This preset carries interlaminar toughness: G_Ic {preset.G_Ic:g}, "
            f"G_IIc {preset.G_IIc:g}, G_IIIc {preset.G_IIIc_eff:g} N/mm, "
            f"η {preset.bk_eta:g}. Leave a field empty to keep the preset's "
            "value, or enter one measured for your material (N/mm = kJ/m²).")
    required = "required for λ_c"
    c1, c2 = st.columns(2)
    with c1:
        G_Ic = st.number_input("G_Ic, mode I (N/mm)", min_value=0.001,
                               max_value=20.0, value=None, step=0.01,
                               format="%.4f", key="tough_G_Ic",
                               placeholder=required if preset is None
                               else f"preset: {preset.G_Ic:g}")
        G_IIIc = st.number_input("G_IIIc, mode III (N/mm)", min_value=0.001,
                                 max_value=20.0, value=None, step=0.01,
                                 format="%.4f", key="tough_G_IIIc",
                                 placeholder="= G_IIc" if preset is None
                                 else f"preset: {preset.G_IIIc_eff:g}",
                                 help=("Optional; empty uses G_IIc." if preset is None
                                       else "Optional; empty keeps the preset's G_IIIc "
                                       f"({preset.G_IIIc_eff:g} N/mm), also when G_IIc "
                                       "is entered."))
    with c2:
        G_IIc = st.number_input("G_IIc, mode II (N/mm)", min_value=0.001,
                                max_value=20.0, value=None, step=0.01,
                                format="%.4f", key="tough_G_IIc",
                                placeholder=required if preset is None
                                else f"preset: {preset.G_IIc:g}")
        bk_eta = st.number_input("B-K exponent η", min_value=0.01,
                                 max_value=20.0, value=None, step=0.1,
                                 format="%.3f", key="tough_bk_eta",
                                 placeholder=required if preset is None
                                 else f"preset: {preset.bk_eta:g}",
                                 help=("Benzeggagh-Kenane: G_c = G_Ic + "
                                       "(G_IIc - G_Ic) ψ^η, fitted to mixed-"
                                       "mode bending data."))
    # A field left empty on a preset with toughness keeps the preset's value.
    given = [v is not None or preset is not None for v in (G_Ic, G_IIc, bk_eta)]
    if any(given) and not all(given):
        st.info("Enter G_Ic, G_IIc and η for the fracture load factor.")
    law = st.selectbox(
        "Porosity knockdown of the toughness",
        options=list(_TOUGHNESS_LAW_LABELS),
        format_func=_TOUGHNESS_LAW_LABELS.__getitem__, key="tough_law",
        help=("G_c = G_c0 exp(-b Vp) at the porosity of each front node. The "
              "placeholder coefficients are two-point literature estimates, "
              "flagged uncalibrated in the results; the law never raises the "
              "toughness."),
    )
    if law != "none":
        _mark_research("porous_toughness", "The porosity knockdown of the toughness")
    fields = {"G_Ic": G_Ic, "G_IIc": G_IIc, "G_IIIc": G_IIIc, "bk_eta": bk_eta,
              "toughness_law": law, "toughness_b": None}
    problem = None
    if law == "user":
        c3, c4 = st.columns(2)
        with c3:
            b_I = st.number_input("b_I (per unit Vp)", min_value=0.0,
                                  max_value=1000.0, value=None, step=0.5,
                                  format="%.2f", key="tough_b_I",
                                  placeholder="required")
        with c4:
            b_II = st.number_input("b_II (per unit Vp)", min_value=0.0,
                                   max_value=1000.0, value=None, step=0.5,
                                   format="%.2f", key="tough_b_II",
                                   placeholder="required")
        if b_I is None or b_II is None:
            problem = "Enter b_I and b_II, or pick another toughness knockdown."
            st.info(problem)
        else:
            fields["toughness_b"] = [float(b_I), float(b_II)]
    if all(given):
        fields["fracture_uq"] = _build_fracture_uq_inputs(law)
    return {k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in fields.items()}, problem


#: Sidebar labels of the λ_c band's CoVs, by :data:`_FRACTURE_UQ_FIELDS`.
_FRACTURE_UQ_LABELS = {"G_Ic": "CoV of G_Ic", "G_IIc": "CoV of G_IIc",
                       "bk_eta": "CoV of η", "b_I": "CoV of b_I",
                       "b_II": "CoV of b_II"}


def _build_fracture_uq_inputs(law: str) -> list[float] | None:
    """The opt-in λ_c uncertainty band: one CoV (a fraction) per
    :data:`_FRACTURE_UQ_FIELDS` entry, or ``None`` when it is off or
    nothing scatters (there is no default CoV)."""
    on = st.checkbox(
        "λ_c uncertainty band (toughness scatter)", value=False, key="frac_uq_on",
        help=("Re-evaluates the fracture load factor for "
              f"{_FRACTURE_UQ_SAMPLES} draws of the toughness inputs on the "
              "front of the one FE solve (the analysis is linear, so no "
              "further solve)."))
    if not on:
        return None
    st.caption(
        "Coefficients of variation as fractions (0.05 = 5 %), lognormal. "
        "Nothing scatters unless you enter it: there is no default. Measured "
        "scatter is scarce; for IM7/8552, G_Ic 0.015 to 0.055 (Czabaj and "
        "Ratcliffe) and precracked G_IIc 0.065 to 0.076 (O'Brien et al.). "
        "See the theory page, Uncertainty propagation.")
    no_b = law == "none"
    columns = st.columns(2)
    covs = []
    for i, name in enumerate(_FRACTURE_UQ_FIELDS):
        disabled = no_b and name.startswith("b_")
        with columns[i % 2]:
            _seed(f"frac_uq_{name}", 0.0)
            value = st.number_input(
                _FRACTURE_UQ_LABELS[name], min_value=0.0, max_value=1.0,
                step=0.01, format="%.3f", key=f"frac_uq_{name}", disabled=disabled,
                help=("No coefficient to scatter without a porosity knockdown."
                      if disabled else "Coefficient of variation, a fraction."))
        covs.append(0.0 if disabled else float(value))
    if not any(covs):
        st.info("Enter a CoV for at least one input: nothing scatters until "
                "you do.")
        return None
    return covs


def _load_material_upload() -> None:
    """On-change callback of the material file: make it the custom material.

    A valid file becomes the custom material and is selected; an invalid
    one leaves the inputs alone and says why. The status is stored as
    ``st.session_state["_material_status"] = (level, message)``.
    """
    upload = st.session_state.get("material_upload")
    if upload is None:
        st.session_state.pop("_material_status", None)
        return
    try:
        try:
            document = json.loads(upload.getvalue())
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"not valid JSON ({exc})") from None
        material, name = _material_from_document(document, upload.name)
    except ValueError as exc:
        st.session_state["_material_status"] = ("err", f"Not loaded: {exc}")
        return
    record = custom_material_record(material, name or PurePath(upload.name).stem)
    st.session_state[CUSTOM_MATERIAL_KEY] = record
    st.session_state["material_select"] = custom_material_label(record["name"])
    st.session_state["_material_status"] = (
        "ok", f"Loaded {record['name']}: E11 = {material.E11:g}, E22 = "
              f"{material.E22:g}, G12 = {material.G12:g} MPa. It is selected "
              f"as the material.")


def _remove_custom_material() -> None:
    """On-click callback: drop the custom material and go back to a preset."""
    st.session_state.pop(CUSTOM_MATERIAL_KEY, None)
    st.session_state.pop("_material_status", None)
    st.session_state["material_select"] = next(iter(MATERIALS))


def _build_custom_material_inputs(material_name: str) -> None:
    """Load a material from a JSON file, and download the selected one."""
    with st.expander("Custom material"):
        st.caption(
            "To analyse a material that is not a preset, download the "
            "selected material as a template, change its values and load the "
            "file: it is added to the Material list. Units: MPa, mm, "
            "fractions; 1/K for the thermal expansion and N/mm for the "
            "toughness. The ply thickness and the ply count come from the "
            "inputs below, not from the file.")
        label = material_name.removeprefix("Custom: ")
        st.download_button(
            "Download the selected material (JSON)",
            data=_dumps_json(_material_document(_material(material_name), label)),
            file_name=f"{'_'.join(label.split()) or 'material'}.json",
            mime="application/json",
            **STRETCH,
            key="dl_material_json",
        )
        st.file_uploader("Material file (JSON)", type=["json"],
                         key="material_upload", on_change=_load_material_upload)
        status = st.session_state.get("_material_status")
        if status:
            (st.success if status[0] == "ok" else st.error)(status[1])
        if st.session_state.get(CUSTOM_MATERIAL_KEY):
            st.button("Remove the custom material", key="material_remove",
                      on_click=_remove_custom_material)


def _load_scenario_upload() -> None:
    """On-change callback of the scenario file: restore its inputs.

    The status is stored as ``st.session_state["_scenario_status"] =
    (level, message, notes)``; ``notes`` name the inputs not restored and the
    rules an old scenario leaves out.
    """
    upload = st.session_state.get("scenario_upload")
    if upload is None:
        st.session_state.pop("_scenario_status", None)
        return
    try:
        document = parse_scenario(upload.getvalue())
    except ValueError as exc:
        st.session_state["_scenario_status"] = ("err", f"Not loaded: {exc}", [])
        return
    notes = apply_scenario(document, st.session_state)
    restored = sum(key in SCENARIO_INPUTS for key in document["inputs"]) \
        - sum(not isinstance(note, FilledNote)
              and not note.startswith("The custom material")
              and "not an input" not in note for note in notes)
    # The restored shape counts as the rule's own when it is, so that it follows
    # a later change of the rule (see _follow_void_shape).
    st.session_state[_VOID_SHAPE_SET] = _RULE_VOID_SHAPES[
        st.session_state.get("porosity_degradation", _CFG_DEFAULTS["porosity_degradation"])]
    if document.get("name"):
        st.session_state["scenario_name"] = str(document["name"])
    _validate_layup_inline()
    st.session_state["_scenario_status"] = (
        "warn" if notes else "ok",
        f"Restored {restored} inputs from {upload.name}. Press Run analysis "
        f"to repeat the run.", notes)


def _build_scenario_inputs(cfg: dict | None) -> None:
    """Save the sidebar inputs to a scenario file, and load one.

    ``cfg`` is the config of the inputs, ``None`` when they do not make one
    (an invalid layup): the scenario then holds the inputs only.
    """
    with st.sidebar:
        st.subheader("Scenario")
        with st.expander("Save or load the inputs"):
            st.caption(
                "A scenario file holds every input of the sidebar, a custom "
                "material when one is selected, and the headline numbers of "
                "the run. Loading it restores the inputs; after the next run "
                "the Results tab compares the two runs.")
            name = st.text_input("Scenario name (optional)", key="scenario_name")
            # The numbers of the run, only while the inputs are still its own.
            result = st.session_state.get("result")
            current = result is not None and cfg is not None and \
                _config_to_key(result["config"]) == _config_to_key(cfg)
            document = scenario_document(st.session_state, name,
                                         result if current else None)
            st.download_button(
                "Download scenario (JSON)",
                data=serialise_scenario(document),
                file_name=f"{'_'.join(name.split()) or 'porosity_scenario'}.json",
                mime="application/json",
                **STRETCH,
                key="dl_scenario_json",
                help=("With the results of the last run."
                      if current else
                      "Inputs only: run the analysis first to include its "
                      "results."),
            )
            st.file_uploader("Scenario file (JSON)", type=["json"],
                             key="scenario_upload", on_change=_load_scenario_upload)
            status = st.session_state.get("_scenario_status")
            if status:
                level, message, notes = status
                {"ok": st.success, "warn": st.warning, "err": st.error}[level](message)
                for note in notes:
                    st.caption(note if isinstance(note, FilledNote)
                               else f"Not restored: {note}")


def _build_sidebar_inputs() -> dict | None:
    """Render the sidebar input controls and return the analysis config.

    Returns a dict with keys:
        cfg: the analysis config dict (or None if the layup is invalid),
        layup_str: the raw layup string entered by the user,
        run: bool, True iff the Run button was pressed this rerun.

    Returns None if the layup string fails to parse (an st.error has
    already been emitted, so the caller can `return` immediately).
    """
    with st.sidebar:
        st.header("Inputs")
        # Keyed, with no value= (defaults to off), so the "Use nz = ..."
        # button can switch it on through st.session_state.
        expert = st.toggle(
            "Expert mode",
            key="expert_mode",
            help="Show mesh resolution sliders and other advanced options.",
        )

        st.subheader("Material & laminate")
        materials = material_options(st.session_state)
        if st.session_state.get("material_select") not in materials:
            # No selection yet, or its custom material is gone.
            st.session_state["material_select"] = materials[0]
        material_name = st.selectbox(
            "Material",
            options=materials,
            key="material_select",
        )
        _build_custom_material_inputs(material_name)
        # Keyed, with no value=: _render seeds the default through
        # st.session_state (passing both made Streamlit warn).
        layup_str = st.text_input(
            "Layup",
            key="layup_input",
            on_change=_validate_layup_inline,
            help=(
                "Ply angles in degrees separated by '/'. A subscript on an "
                "angle is a ply count ('0_2' = two 0° plies) and '±45' is "
                "+45/-45; after the brackets '_N' repeats the group N times "
                "and a trailing 's' mirrors it. Examples: [0/45/-45/90]_3s, "
                "[0_2/±45/90]s, [0/90]_6s, 0/0/0/90/90/90."
            ),
        )
        _layup_status = st.session_state.get("_layup_status")
        if _layup_status:
            _level, _msg = _layup_status
            (st.success if _level == "ok" else st.error)(_msg)
        _seed("t_ply_input", 0.183)
        t_ply = st.number_input(
            "Ply thickness (mm)",
            min_value=0.05, max_value=1.00, step=0.01, format="%.3f",
            key="t_ply_input",
        )

        st.subheader("Porosity")
        _seed("vp_input", 3.0)
        Vp = st.number_input(
            "Void content Vp (%)",
            min_value=0.1, max_value=25.0, step=0.5, format="%.1f",
            key="vp_input",
            help=(
                "Enter a percentage: 3.0 means 3 % voids (a volume fraction "
                "of 0.03). Use a measured value: one thick carbon/epoxy prepreg came "
                "out of an autoclave with 0.7–1.0 %, of a vacuum bag alone with 5–6 %, "
                "and with 14–16 % when the plies were not rolled (Zhu et al. 2026). "
                "The empirical knockdown laws are calibrated to 5 %; above it "
                "their results are extrapolated, and the results say so."
            ),
        )
        distribution_label = st.selectbox(
            "Distribution",
            options=list(_DISTRIBUTION_OPTIONS.keys()),
            index=0,
            key="distribution_select",
            help=(
                "Through-thickness shape of the porosity field. All "
                "options renormalize to the same specimen-average Vp, "
                "so the empirical knockdowns (Judd-Wright / power-law / "
                "linear) collapse to identical numbers across the four "
                "shapes — only the FE solve sees the local peak and "
                "diverges. See the 'Porosity Distribution Choice' "
                "section of README.md for the full rationale (issue "
                "#83).\n\n"
                "uniform: constant Vp at every z — first-pass / NCR "
                "default when only specimen-average Vp is known.\n"
                "clustered (midplane): Gaussian peak at the midplane "
                "(sigma = Lz / 6). Use when X-ray CT shows midplane "
                "concentration.\n"
                "clustered (surface): Gaussian peak at the laminate "
                "surface.\n"
                "interface: comb of Gaussians at every ply-to-ply "
                "interface (sigma = 0.35 * t_ply). Use when micrographs show "
                "the voids between the plies.\n\n"
                "Note: there is no preset literally named 'stack' — "
                "the stacked / layered shapes are 'clustered' and "
                "'interface'."
            ),
        )
        void_shape = st.selectbox(
            "Void shape",
            options=list(_VOID_SHAPES),
            index=0,
            key="void_shape_select",
            help=(
                "What sets how much stiffness the voids cost in the FE solve.\n"
                "flat: long along the fibres, wider than high (3 times by "
                "default), as micrographs and CT scans mostly show\n"
                "spherical, cylindrical: as wide as high\n"
                "penny: 10 times as wide as high"
            ),
        )
        void_aspect = None
        if void_shape == "flat":
            _seed("void_aspect", _VOID_ASPECT_DEFAULT)
            ratio = float(st.number_input(
                "Void width over height", min_value=1.0, max_value=50.0, step=0.5,
                key="void_aspect",
                help=("From micrographs across the fibres or a CT scan. Flatter voids "
                      "cost less stiffness in the plane and more through the "
                      "thickness. Three is about what published laminates show "
                      "(theory page on micromechanics).")))
            void_aspect = None if ratio == _VOID_ASPECT_DEFAULT else ratio

        st.subheader("Loading")
        loading_mode = st.selectbox(
            "Loading mode",
            options=list(_LOADING_LABELS),
            format_func=_LOADING_LABELS.__getitem__,
            index=0,
            key="loading_select",
            help=(
                "The empirical knockdowns of compression, tension, shear, "
                "ILSS and transverse tension are always all computed; this "
                "selects the FE "
                "solve and its bar in the chart. ILSS solves the ASTM D2344 "
                "short-beam specimen (span 4h, length 6h, width 2h, roller "
                "supports, loading-nose contact band) instead of the coupon "
                "below. flexure_3pt / flexure_4pt are FE only: ASTM D7264 "
                "procedure A (three-point) / B (four-point, load span half "
                "the support span) on a 32:1 specimen 13 mm wide, reporting "
                "the FE flexural modulus next to the lamination-theory one. "
                "There is no empirical flexure knockdown: flexural strength "
                "is outside the empirical validation (README, Limitations). "
                "dcb / enf / mmb are FE only: the ASTM D5528 / D7905 / D6671 "
                "delamination fracture specimens, for test planning "
                "(compliance and critical load with the toughness below)."
            ),
        )

        # Ply count of the laminate as entered (the analysis replaces the
        # preset's n_plies with it); the preset's when the layup is invalid.
        try:
            n_plies = len(parse_layup(layup_str))
        except ValueError:
            n_plies = 0
        crack_length, mmb_mode_ratio = _build_fracture_specimen_inputs(
            loading_mode, material_name, n_plies, t_ply)

        failure_criterion = st.selectbox(
            "FE failure criterion",
            options=list(_CRITERION_LABELS),
            format_func=_CRITERION_LABELS.__getitem__,
            index=0,
            key="criterion_select",
            help=(
                "Criterion of the FE failure index and first-ply-failure "
                "load factor. Tsai-Wu gives one interactive index; Hashin "
                "and maximum stress separate the failure modes, and Hashin "
                "includes a delamination-onset mode (interlaminar normal "
                "and shear stress at the ply Gauss points against the "
                "porosity-degraded interlaminar tensile and shear "
                "strengths). It screens initiation inside the plies; "
                "an explicit delamination is the Delamination input below. "
                "LaRC04 separates the modes too and takes fibre compression "
                "as kinking: the compressive strength of the porous ply "
                "follows from its shear strength and stiffness (theory page: "
                "Failure). " + research_note("larc04", "LaRC04")
            ),
        )
        if failure_criterion == "larc04":
            _mark_research("larc04", "LaRC04")
        porosity_degradation = _build_porosity_degradation_input(void_shape)
        strength_degradation = _build_strength_degradation_input()
        onset, onset_x_avg = _build_onset_inputs()

        thermal_mode, delta_T = _build_thermal_inputs(material_name)

        delamination, knockdown_split, delam_problem = _build_delamination_inputs(
            loading_mode, thermal_mode, n_plies, t_ply)
        specimen = loading_mode in _FRACTURE_MODES and thermal_mode != "thermal_only"
        toughness, tough_problem = ({}, None)
        if delamination is not None or specimen:
            toughness, tough_problem = _build_toughness_inputs(_material(material_name))

        try:
            entered_layup = parse_layup(layup_str) if n_plies else None
        except ValueError:
            entered_layup = None
        nx0, ny0, nz0 = _default_mesh_resolution(
            n_plies or _material(material_name).n_plies, entered_layup)
        if not n_plies or nz0 == n_plies:
            mesh_note = "one element layer per ply"
        elif not _layers_merge_angles(entered_layup, nz0):
            mesh_note = (f"{nz0} element layers, each within plies of one angle, "
                         f"for the {n_plies}-ply layup")
        else:
            mesh_note = f"nz capped at {nz0} for the {n_plies}-ply layup"

        st.subheader("Mesh")
        # The coupon's in-plane size; the ASTM specimens set their own.
        uses_coupon = thermal_mode == "thermal_only" or loading_mode not in (
            "ilss", *_FLEXURE_MODES, *_FRACTURE_MODES)
        length, width = _PLATE_DEFAULT
        if uses_coupon:
            c1, c2 = st.columns(2)
            with c1:
                _seed("plate_length", _PLATE_DEFAULT[0])
                length = st.number_input(
                    "Plate length (mm)", min_value=5.0, max_value=2000.0,
                    step=5.0, format="%.1f", key="plate_length",
                    help=("In-plane size of the FE coupon along the load (x). "
                          "The default is the 50 mm coupon. The empirical "
                          "knockdowns do not depend on it."))
            with c2:
                _seed("plate_width", _PLATE_DEFAULT[1])
                width = st.number_input(
                    "Plate width (mm)", min_value=2.0, max_value=1000.0,
                    step=5.0, format="%.1f", key="plate_width",
                    help="In-plane size of the FE coupon across the load (y).")
        else:
            st.caption("The plate size does not apply: this loading mode solves "
                       "its ASTM specimen, which sets its own size.")
        if expert:
            _seed("mesh_nx", nx0)
            _seed("mesh_ny", ny0)
            nx = st.slider("nx", min_value=2, max_value=200, step=1, key="mesh_nx")
            ny = st.slider("ny", min_value=2, max_value=100, step=1, key="mesh_ny")
            # Keyed and initialised through st.session_state (not value=) so
            # the "Use nz = ..." button can set it; it follows the layup's
            # default until the user moves it.
            _sync_default_nz(nz0)
            nz = st.slider("nz", min_value=1, max_value=_NZ_SLIDER_MAX, step=1,
                           key="mesh_nz")
        else:
            nx, ny, nz = nx0, ny0, nz0
        # A DCB / ENF / MMB solve meshes the specimen (graded along its
        # length, nx and ny ignored): describe and guard that mesh.
        fracture_size = (
            _fracture_specimen_size(loading_mode, material_name, entered_layup,
                                    t_ply, nz, crack_length, mmb_mode_ratio)
            if specimen and entered_layup else None)
        total_elems = (fracture_size[0] * fracture_size[1] * fracture_size[2]
                       if fracture_size else nx * ny * nz)
        reduce_hint = "Reduce nz" if fracture_size else "Reduce nx, ny or nz"
        if expert:
            if total_elems < 100:
                st.warning(
                    f"⚠ Mesh is very coarse ({total_elems} elements). "
                    f"FE results from meshes below ~100 elements are unreliable. "
                    f"The default ({nx0}×{ny0}×{nz0} = {nx0 * ny0 * nz0} "
                    f"elements, {mesh_note}) is recommended."
                )
            elif total_elems > CompositeMesh._MAX_TOTAL_ELEMENTS:
                st.error(
                    f"Mesh has {total_elems:,} elements, above the "
                    f"{CompositeMesh._MAX_TOTAL_ELEMENTS:,}-element cap. "
                    f"{reduce_hint} to run."
                )
            elif total_elems > 50_000:
                # Very rough time estimate; tune from real benchmarks if available.
                est_min = total_elems / 8000
                st.warning(
                    f"⚠ Mesh is very fine ({total_elems:,} elements). "
                    f"Estimated solve time: ~{est_min:.0f} minutes. "
                    f"Consider reducing for iteration."
                )
        elif not fracture_size:
            st.caption(f"Default mesh: {nx} × {ny} × {nz}, {mesh_note} "
                       f"(enable Expert mode to change).")
        custom_plate = uses_coupon and (float(length), float(width)) != _PLATE_DEFAULT
        if custom_plate:
            st.caption(
                f"Plate {length:g} × {width:g} mm: in-plane elements of "
                f"{length / nx:.2f} × {width / ny:.2f} mm. The mesh does not "
                f"follow the plate size: set nx and ny in Expert mode to keep "
                f"the elements near the default coupon's "
                f"{_PLATE_DEFAULT[0] / nx0:.2f} × {_PLATE_DEFAULT[1] / ny0:.2f} mm.")
        if fracture_size:
            standard, specimen_name = _FRACTURE_MODES[loading_mode][:2]
            fx, fy, fz = fracture_size
            st.caption(
                f"The FE solves the {standard} {specimen_name}, meshed "
                f"{fx} × {fy} × {fz} = {total_elems:,} elements (nz from this "
                f"setting; nx and ny do not apply: the specimen's mesh is "
                f"graded along its length).")
            if not expert and total_elems > 20_000:
                st.warning(
                    f"⚠ The specimen mesh has {total_elems:,} elements: the FE "
                    f"solve can take several minutes.")
        elif loading_mode == "ilss" and thermal_mode != "thermal_only":
            st.caption(_ilss_specimen_caption(n_plies, t_ply, nz))
        elif loading_mode in _FLEXURE_MODES and thermal_mode != "thermal_only":
            st.caption(_flexure_specimen_caption(loading_mode, n_plies, t_ply, nz))

        if thermal_mode != "off":
            # The thermal solve refuses a mesh whose element layers merge
            # plies of different angles (CompositeMesh.layup_discrepancies);
            # say so before the run, with the nz that resolves them.
            merges = (_layers_merge_angles(entered_layup, nz) if entered_layup is not None
                      else bool(n_plies and nz % n_plies))
            if n_plies and merges:
                nz_fix = _resolving_nz(nz, n_plies)
                st.warning(
                    f"Thermal residual stress needs the stacking sequence: "
                    f"nz = {nz} element layers merge plies of different angles "
                    f"in the {n_plies}-ply layup, so the FE solve will refuse "
                    f"it. Use nz = {nz_fix} (a multiple of {n_plies}).")
                _offer_nz_fix(nz_fix, key="nz_fix_sidebar")
        elif (delamination is not None or specimen) and n_plies and nz % n_plies:
            # The same rule for a delamination: every ply interface must be
            # a node layer.
            nz_fix = _resolving_nz(nz, n_plies)
            st.warning(
                f"A delamination needs every ply interface on a node layer: "
                f"nz = {nz} layers do not resolve the {n_plies}-ply layup, so "
                f"the FE solve will be skipped. Use nz = {nz_fix} (a multiple "
                f"of {n_plies}).")
            _offer_nz_fix(nz_fix, key="nz_fix_delamination")

        _layup_bad = st.session_state.get("_layup_status", ("ok", None))[0] == "err"
        _missing_dT = thermal_mode != "off" and delta_T is None
        _defect_problem = delam_problem or tough_problem
        _run_disabled = (
            _layup_bad
            or total_elems > CompositeMesh._MAX_TOTAL_ELEMENTS
            or _missing_dT
            or _defect_problem is not None
        )
        run = st.button(
            "Run analysis",
            type="primary",
            **STRETCH,
            disabled=_run_disabled,
            help=(
                "Fix the layup string above before running." if _layup_bad
                else "Enter ΔT (K) for the thermal load, or switch it off."
                if _missing_dT
                else _defect_problem if _defect_problem is not None
                else "Reduce the mesh size to run." if _run_disabled
                else None
            ),
        )

    # ---- Build config from sidebar state -----------------------------------
    try:
        angles = parse_layup(layup_str)
    except ValueError as exc:
        st.error(f"Invalid layup: {exc}")
        # A scenario can still be loaded (its layup replaces this one).
        _build_scenario_inputs(None)
        return None

    distribution, cluster_location = _DISTRIBUTION_OPTIONS[distribution_label]
    custom = st.session_state.get(CUSTOM_MATERIAL_KEY)
    is_custom = bool(custom) and material_name == custom_material_label(custom["name"])
    cfg = {
        "material_name": material_name,
        "angles": angles,
        "n_plies": len(angles),
        "t_ply": float(t_ply),
        "Vp": float(Vp),
        "distribution": distribution,
        "cluster_location": cluster_location,
        "void_shape": void_shape,
        "void_aspect": void_aspect,
        "loading_mode": loading_mode,
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "thermal_mode": thermal_mode,
        "delta_T": delta_T,
        "failure_criterion": failure_criterion,
        # The opt-in FE porosity degradation, defects and fracture (each at
        # its default when not used, so the cache key of a run without them
        # is unchanged).
        "porosity_degradation": porosity_degradation,
        "strength_degradation": strength_degradation,
        "delamination": delamination,
        "knockdown_split": knockdown_split,
        **toughness,
        "onset": onset,
        "onset_x_avg": onset_x_avg,
        "crack_length": crack_length,
        "mmb_mode_ratio": mmb_mode_ratio,
        # A custom material and a plate size other than the default coupon.
        "material": dict(custom["fields"]) if is_custom else None,
        "length": float(length) if custom_plate else None,
        "width": float(width) if custom_plate else None,
    }
    _build_scenario_inputs(cfg)
    return {"cfg": cfg, "layup_str": layup_str, "run": run}
