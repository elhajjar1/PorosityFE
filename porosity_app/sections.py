"""Established and research: where a method's inputs and results show.

The one list is :data:`porosity_fe.methods.METHODS`. The tab of a results
panel, the notes at the sidebar inputs and the list in the Overview all read
a method's section from it when the page is drawn, so moving a method there
moves them with it.
"""

from __future__ import annotations

from porosity_fe import methods
from porosity_fe.homogenization import _DEFAULT_VOID_SHAPES

from .config import _CFG_DEFAULTS

#: Names of the two tabs that hold results panels.
RESULTS_TAB = "Results"
RESEARCH_TAB = "Research"


def is_research(key: str) -> bool:
    """Whether the method ``key`` is in the research section."""
    return methods.method(key).section == "research"


def panel_tab(key: str | None) -> str:
    """The tab of a results panel: the one of its method's section.

    ``None`` is a panel that is no method of its own (the mesh-convergence
    check, the scenario comparison): it stays in Results.
    """
    return RESEARCH_TAB if key is not None and is_research(key) else RESULTS_TAB


def research_note(key: str, what: str) -> str:
    """The sentence that marks an input as research; empty when the method
    ``key`` it turns on is established."""
    return f"{what} is a research method: see the Overview tab." if is_research(key) else ""


def research_methods_used(result: dict) -> list[methods.Method]:
    """The research methods behind the numbers that every run reports.

    Those are the empirical knockdowns, the FE knockdown and the FE failure
    results. A panel run on demand is not counted: it shows its own section.
    """
    cfg = result["config"]
    keys = []
    if any(scale > 1.0 for scale in (result.get("layup_scale") or {}).values()):
        keys.append("layup_scaling")
    if result.get("fe_field") is not None:
        if cfg.get("failure_criterion") == "larc04":
            keys.append("larc04")
        if cfg.get("porosity_degradation") == "directional" \
                or cfg.get("strength_degradation", _CFG_DEFAULTS["strength_degradation"]) \
                != _CFG_DEFAULTS["strength_degradation"]:
            keys.append("degradation_options")
        # The shape its stiffness rule was compared with tests with.
        usual = _DEFAULT_VOID_SHAPES[cfg.get("porosity_degradation",
                                             _CFG_DEFAULTS["porosity_degradation"])]
        if cfg.get("distribution", "uniform") != "uniform" \
                or cfg.get("void_aspect") is not None \
                or cfg.get("void_shape", usual) != usual:
            keys.append("porosity_fields")
        if result.get("fe_flexure") is not None:
            keys.append("flexure")
        if result.get("delamination") is not None:
            keys.append("porous_toughness")
    return [methods.method(key) for key in keys if is_research(key)]
