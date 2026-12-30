"""The Export tab: result downloads and the NCR form.

Split out of ``app.py`` (#224); ``app`` re-exports every name.
"""

from __future__ import annotations

import datetime

import streamlit as st

from porosity_fe.material_cards import material_cards
from porosity_fe.reporting import (
    _LOAD_NAMES,
    INDICATION_TYPES,
    STRUCTURAL_CLASSES,
    DispositionPolicy,
    _sanitise_filename_component,
    _serialise_payload_csv,
    _serialise_payload_json,
    build_export_payload,
    build_ncr_record,
    download_filename_stem,
    parse_readings,
    serialise_ncr_json,
    serialise_ncr_markdown,
    serialise_ncr_pdf,
)

from ..config import _CFG_DEFAULTS, _config_to_key
from ..runners import fe_vtu_bytes_cached
from ..summaries import _load_factor_text, ncr_delamination_available
from ..tabs.common import _placeholder_tab

#: Solver formats of the material-card download: label -> (format, suffix).
_CARD_FORMATS = {"Abaqus (.inp)": ("abaqus", ".inp"),
                 "Nastran (.bdf)": ("nastran", ".bdf")}
_CARD_ELEMENTS = ("shell", "solid")


def _material_cards_download(result: dict, export_stem: str) -> None:
    """The degraded ply of the analysed laminate as solver material cards."""
    with st.expander("Material cards for another solver"):
        st.caption(
            "The porosity-degraded ply properties as Abaqus keywords or "
            "Nastran bulk data: one material per distinct ply void content, "
            "with the ply table. The stiffness and the strengths are the "
            "ones the FE solve uses, by the FE strength rule of the sidebar; "
            "neither rule gives an allowable."
        )
        c1, c2 = st.columns(2)
        with c1:
            label = st.selectbox("Solver format", list(_CARD_FORMATS),
                                 key="cards_format")
        with c2:
            element = st.selectbox(
                "Element family", _CARD_ELEMENTS, key="cards_element",
                help=("Shell: *ELASTIC, TYPE=LAMINA with *FAIL STRESS, or "
                      "MAT8. Solid: *ELASTIC, TYPE=ENGINEERING CONSTANTS, or "
                      "MAT9."))
        fmt, suffix = _CARD_FORMATS[label]
        cfg = result["config"]
        try:
            text = material_cards(
                result["material"], result["porosity_field"], fmt,
                ply_angles=cfg["angles"], element=element,
                porosity_degradation=cfg.get(
                    "porosity_degradation", _CFG_DEFAULTS["porosity_degradation"]),
                strength_degradation=cfg.get(
                    "strength_degradation", _CFG_DEFAULTS["strength_degradation"]))
        except ValueError as exc:
            st.warning(f"No material cards for this laminate: {exc}")
            return
        st.download_button(
            "Download material cards",
            data=text,
            file_name=f"{export_stem}_cards{suffix}",
            mime="text/plain",
            use_container_width=True,
            key="dl_export_cards",
        )


def _build_export_tab(result: dict | None, layup_for_title: str):
    if result is None:
        _placeholder_tab()
        return
    payload = build_export_payload(result)
    export_stem = download_filename_stem(payload)
    payload_json = _serialise_payload_json(payload)
    st.download_button(
        "Download JSON",
        data=payload_json,
        file_name=f"{export_stem}.json",
        mime="application/json",
        use_container_width=True,
        key="dl_export_json",
    )
    st.download_button(
        "Download CSV",
        data=_serialise_payload_csv(payload),
        file_name=f"{export_stem}.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_export_csv",
    )
    if result.get("fe_field") is not None:
        fe_slug = result["fe_loading"]
        if (result.get("fe_thermal") or {}).get("mode") == "combined":
            fe_slug += "_residual"
        st.download_button(
            "Download FE results (VTU)",
            data=fe_vtu_bytes_cached(_config_to_key(result["config"]), result),
            file_name=f"{export_stem}_fe_{fe_slug}.vtu",
            mime="application/octet-stream",
            use_container_width=True,
            key="dl_export_vtu",
            help=(
                "Binary VTK XML (.vtu) of the FE mesh for ParaView: "
                "displacement, porosity, element stress and strain, failure "
                "index and ply data, nodal stress and strain recovered "
                "within each ply, and the residual stress of a thermal run."
            ),
        )
    else:
        st.caption("No FE results to download as VTU: the FE solve was skipped.")
    _material_cards_download(result, export_stem)
    with st.expander("Preview JSON"):
        st.code(payload_json, language="json")

    st.divider()
    st.subheader("NCR validation summary")
    st.caption(
        "Generate a concise analysis summary to **attach to an NCR**. "
        "It carries the porosity validation and a *recommended* "
        "disposition path for the MRB — it is not a full NCR form and "
        "does not issue a final disposition. Part/serial/work-order "
        "identification stays on the parent NCR."
        + (" A delamination gets a fracture assessment and no recommended "
           "path: the MRB dispositions it."
           if ncr_delamination_available(result) else "")
    )

    # A delamination of the part with a fracture load factor gets a fracture
    # assessment, never a recommended path (the porosity alone otherwise).
    delamination_ncr = ncr_delamination_available(result)
    if result.get("delamination") is not None and not delamination_ncr:
        st.caption(
            "The delamination has no fracture load factor (no toughness "
            "data), so this summary covers the porosity only.")

    with st.form("ncr_form"):
        c1, c2 = st.columns(2)
        with c1:
            prepared_by = st.text_input(
                "Prepared by", value="",
                help="Engineer preparing this analysis summary.",
            )
            ncr_reference = st.text_input(
                "Parent NCR reference (optional)", value="",
                help="Cross-reference to the NCR this attaches to.",
            )
        with c2:
            structural_class = st.selectbox(
                "Structural classification",
                options=list(STRUCTURAL_CLASSES),
                index=0,
                help=(
                    "Drives required substantiation. Primary "
                    "structure escalates to customer/DER concurrence "
                    "for any Use-As-Is."
                ),
            )
            required_retained = st.number_input(
                "Required retained strength (% of pristine, optional)",
                min_value=1.0, max_value=100.0, value=None, step=1.0,
                format="%.4g", key="ncr_required_retained",
                placeholder="optional",
                help=(
                    "Adds the allowable void content to the summary: the "
                    "largest void content at which every strength mode "
                    "still retains this share of its pristine strength, "
                    "from the empirical knockdown laws. Take it from your "
                    "margin of safety; it does not change the recommended "
                    "path."
                ),
            )
        indication, required = "porosity", None
        if delamination_ncr:
            c3, c4 = st.columns(2)
            with c3:
                indication = st.selectbox(
                    "Indication type", options=list(INDICATION_TYPES),
                    index=list(INDICATION_TYPES).index("combined"),
                    key="ncr_indication",
                    help=("porosity: a recommended path from the void "
                          "content and knockdown. delamination: a fracture "
                          "assessment, λ_c against the required load factor, "
                          "with no recommended path: the MRB dispositions it. "
                          "combined: both; the recommended path covers the "
                          "porosity only."),
                )
            with c4:
                required = st.number_input(
                    "Required load factor", min_value=0.0001, value=None,
                    step=0.1, format="%.4g", key="ncr_required_load_factor",
                    placeholder="required",
                    help=(f"The multiple of the analysis load "
                          f"({_load_factor_text(result, 1.0)}) the part must "
                          f"carry without delamination growth, from your "
                          f"structural substantiation; there is no default. "
                          f"The predicted λ_c multiplies the same load."),
                )
        loads = st.multiselect(
            "Loads the part carries", options=list(result["empirical"]),
            default=list(result["empirical"]), key="ncr_loads",
            format_func=lambda m: _LOAD_NAMES.get(m, m).capitalize(),
            help=(
                "The recommended path follows the lowest strength among these "
                "and names the loads that set it. Leaving one out is a claim "
                "about the part, and the summary asks the MRB to confirm it."
            ),
        )
        readings_text = st.text_area(
            "Void content readings across the panel (%, optional)", value="",
            key="ncr_readings", placeholder="2.1, 2.4, corner: 3.6",
            help=(
                "Several void contents in percent, separated by commas or new "
                "lines, each with an optional place (corner: 3.6). Every "
                "reading gets its own path, and the highest sets the "
                "recommended one instead of the analysis's void content."
            ),
        )
        note = st.text_area(
            "Engineer note (optional)", value="",
            help="Any observation context to record on the summary.",
        )
        make_ncr = st.form_submit_button(
            "Generate summary", type="primary",
            use_container_width=True,
        )

    if not make_ncr:
        return
    if indication != "porosity" and required is None:
        st.error("Enter the required load factor to assess the "
                 "delamination's fracture margin.")
        return

    meta = {
        "prepared_by": prepared_by,
        "ncr_reference": ncr_reference,
        "structural_class": structural_class,
        "note": note,
        "date": datetime.date.today().isoformat(),
        "layup": layup_for_title,
    }
    if indication != "delamination":
        if not loads:
            st.error("Choose at least one load the part carries.")
            return
        meta["loads"] = loads
        try:
            readings = parse_readings(readings_text)
        except ValueError as exc:
            st.error(str(exc))
            return
        if readings:
            meta["readings"] = readings
    if indication != "porosity":
        meta["indication"] = indication
        meta["required_load_factor"] = float(required)
    if required_retained is not None:
        meta["required_knockdown"] = float(required_retained) / 100.0
    ncr = build_ncr_record(result, meta)
    dp = ncr["recommended_disposition"]
    assessment = ncr.get("delamination", {}).get("assessment")
    if dp is not None:
        scope = " (porosity only)" if assessment is not None else ""
        st.warning(
            f"**Recommended disposition path{scope}:** {dp['path']}  \n"
            f"{dp['rationale']}"
        )
        st.caption(
            "Disposition policy: "
            + DispositionPolicy.from_dict(dp["policy"]).describe())
        st.info(dp["disclaimer"])
    if assessment is not None:
        st.warning(
            f"**Delamination: no recommended disposition path.** "
            f"{assessment['statement']}"
        )
        st.info(assessment["disclaimer"])
    allowable = ncr["engineering_analysis"].get("allowable_porosity")
    if allowable is not None:
        st.info(f"**Allowable void content.** {allowable['statement']}  \n"
                f"{allowable['basis']}")

    ncr_md = serialise_ncr_markdown(ncr)
    stem = (
        _sanitise_filename_component(ncr_reference.strip())
        or export_stem
    )
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download PDF",
            data=serialise_ncr_pdf(ncr),
            file_name=f"{stem}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="dl_ncr_pdf",
        )
    with dl2:
        st.download_button(
            "Download Markdown",
            data=ncr_md,
            file_name=f"{stem}.md",
            mime="text/markdown",
            use_container_width=True,
            key="dl_ncr_md",
        )
    with dl3:
        st.download_button(
            "Download JSON",
            data=serialise_ncr_json(ncr),
            file_name=f"{stem}.json",
            mime="application/json",
            use_container_width=True,
            key="dl_ncr_json",
        )
    with st.expander("Preview summary"):
        st.markdown(ncr_md)
