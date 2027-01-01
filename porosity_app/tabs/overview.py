"""The Overview tab.

Split out of ``app.py`` (#224); ``app`` re-exports every name.
"""

from __future__ import annotations

import re

import streamlit as st

from porosity_fe import methods

from ..config import (
    _PLATE_DEFAULT,
    _README_URL,
    _cfg_plate,
    _void_shape_text,
    calibration_note,
)
from ..sections import panel_tab
from ..sidebar import _offer_nz_fix
from ..summaries import _crack_front, delamination_text


def _plain(text: str) -> str:
    """``text`` with its Markdown characters escaped, so it shows as written."""
    return re.sub(r"([\\`*_~$\[\]])", r"\\\1", text)


def _build_methods_expander() -> None:
    """Every method with its summary, the two sections side by side."""
    with st.expander("What is established and what is research"):
        meanings = methods.SECTION_MEANING
        for (section, meaning), column in zip(meanings.items(), st.columns(len(meanings)),
                                              strict=True):
            with column:
                st.markdown(f"**{section.capitalize()}**")
                st.caption(meaning)
                st.markdown("\n".join(
                    f"- **{_plain(m.title)}**: {_plain(m.summary)}"
                    for m in methods.METHODS if m.section == section))


def _build_overview_tab(result: dict | None, layup_for_title: str):
    st.markdown(
        """
        **PorosityFE** estimates strength and stiffness knockdown in
        porosity-degraded composite laminates using empirical
        models (Judd–Wright, power law, linear) and a 3D hex finite-element
        solve. Configure the laminate and porosity field in the sidebar and
        press **Run analysis**.

        The empirical knockdowns cover compression, tension, shear, ILSS and
        transverse tension (all five, whichever mode is selected; the chart
        shows the first four, the downloads all). The selected loading mode
        sets the FE solve: ILSS runs on the ASTM D2344 short-beam specimen,
        and the FE-only flexure modes on the ASTM D7264 three- or
        four-point specimen, with the FE flexural modulus shown next to the
        lamination-theory value. The FE-only DCB, ENF and MMB modes solve
        the ASTM D5528, D7905 and D6671 delamination fracture specimens for
        test planning. An explicit delamination (an NDI indication) can be
        added to the FE solve, with the interlaminar toughness you enter.

        - **Profile** — through-thickness porosity distribution
        - **Mesh** — mid-y cross-section of the FE mesh, coloured by the
          solid fraction 1 − Vp (not a stiffness ratio: what the voids cost
          depends on their shape and on the direction; thin
          sections are drawn with the thickness exaggerated, and the axis
          label gives the factor)
        - **Results** — empirical knockdown bar chart with the FE stiffness
          knockdown overlaid, the results of the FE solve (failure,
          short-beam and thermal residual stress), further analyses
          on request, and an optional mesh-convergence check
        - **Stress** — FE stress in the ply axes for a chosen component,
          opening on the one that governs the load case
        - **Export** — download the empirical knockdown sweep as JSON or
          CSV, the FE field as a VTU file for ParaView, or generate an NCR
          validation summary (PDF / Markdown / JSON) with a recommended MRB
          disposition path
        - **Research** — the results of the methods listed as research
          below, such as the flexure and delamination results of the FE
          solve, buckling, failure envelopes and uncertainty: they may be
          right, but are not a basis for accepting a part on their own
        """
    )
    _build_methods_expander()
    if result is None:
        st.info("No results yet. Adjust the sidebar and press **Run analysis**.")
        return
    cfg_r = result["config"]
    thermal = result.get("fe_thermal")
    thermal_note = ""
    if thermal:
        thermal_note = (
            f" FE thermal load: ΔT = {thermal['delta_T']:g} K, "
            + ("thermal only." if thermal["mode"] == "thermal_only"
               else f"residual stress added to {cfg_r['loading_mode']}."))
    spec = result.get("fe_specimen")
    plate = _cfg_plate(cfg_r)
    plate_note = ("" if not plate or spec is not None else
                  f" on a {plate.get('length', _PLATE_DEFAULT[0]):g} × "
                  f"{plate.get('width', _PLATE_DEFAULT[1]):g} mm plate")
    mesh_note = (f"mesh {cfg_r['nx']}×{cfg_r['ny']}×{cfg_r['nz']}{plate_note}"
                 if spec is None
                 else f"FE on the {spec['standard']} {spec['specimen']} "
                      f"({spec['length_mm']:.1f} × {spec['width_mm']:.1f} × "
                      f"{spec['thickness_mm']:.2f} mm, mesh "
                      f"{spec['mesh'].replace('x', '×')})")
    delamination = result.get("delamination")
    delamination_note = ("" if delamination is None else
                         f" Delamination: {delamination_text(delamination)}.")
    st.success(
        f"Last run: {cfg_r['material_name']}, layup {layup_for_title}, "
        f"Vp = {cfg_r['Vp']:.1f}%, {_void_shape_text(cfg_r)}, "
        f"{cfg_r['distribution']}, {mesh_note}."
        + thermal_note + delamination_note
    )
    extrapolated = calibration_note(cfg_r["Vp"])
    if extrapolated:
        st.warning(f"⚠ {extrapolated}")
    front = _crack_front(result)
    if front is not None and front.toughness_uncalibrated:
        st.warning("⚠ The fracture results use the uncalibrated placeholder "
                   f"toughness knockdown ({panel_tab('porous_toughness')} tab, "
                   "Defects).")
    if result.get("fe_skipped_reason"):
        reason = result["fe_skipped_reason"]
        st.warning(
            f"⚠ FE solve was skipped: {reason}\n\n"
            f"**Empirical knockdown results are still valid** and are shown in the "
            f"other tabs. FE would have added per-element stress fields; you don't "
            f"need it for the headline knockdown numbers.\n\n"
            f"To retry with FE: adjust the mesh (Expert mode) or pick a different "
            f"loading mode. See the [README]({_README_URL}) for the FE-supported modes."
        )
        _offer_nz_fix(result.get("fe_nz_suggestion"), key="nz_fix_overview")
