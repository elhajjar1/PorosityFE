"""The established / research split of the app: which tab a panel is in.

The section of a method comes from ``porosity_fe.methods.METHODS`` alone, so
these tests read it from there and never name a method's wording; the ones on
moving a method replace its entry.
"""

import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from porosity_app import plots as app_plots
from porosity_app import runners as app_runners
from porosity_app import sections
from porosity_app.config import _CRITERION_LABELS
from porosity_app.sections import RESEARCH_TAB, RESULTS_TAB, panel_tab
from porosity_app.tabs import overview as app_overview
from porosity_app.tabs import results as app_results
from porosity_fe import Delamination, methods

pytestmark = pytest.mark.filterwarnings("ignore:Mesh has .* highly distorted")

_APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

#: How each panel shows on the page: (element, its label or how it starts).
#: The page of a run holds the ones that apply to it.
_TITLES = {
    "_build_fe_failure_results": ("subheader", "FE failure"),
    "_build_short_beam_results": ("subheader", "FE short-beam shear (ASTM D2344)"),
    "_build_flexure_results": ("subheader", "FE flexure (ASTM D7264"),
    "_build_thermal_results": ("subheader", "FE thermal residual stress"),
    "_build_defect_results": ("subheader", "Defects: delamination and interface onset"),
    "_build_scenario_comparison": ("subheader", "Compared with the loaded scenario"),
    "_build_durability_expander": ("expander", "Fatigue and environment (empirical)"),
    "_build_buckling_expander": ("expander", "Linear buckling (FE)"),
    "_build_envelope_expander": ("expander", "First-ply-failure envelope (FE)"),
    "_build_progressive_expander": ("expander", "Progressive failure, ultimate load (FE)"),
    "_build_open_hole_expander": ("expander", "Open-hole notch (FE)"),
    "_build_hybrid_expander": ("expander", "Hybrid laminate (FE)"),
    "_build_growth_expander": ("expander", "Delamination growth (FE)"),
    "_build_uq_expander": ("expander", "Uncertainty (Latin hypercube sampling)"),
    "_build_fe_uq_expander": ("expander", "FE uncertainty (random porosity fields)"),
    "_build_convergence_expander": ("expander", "Mesh convergence check"),
}


def _cfg(**overrides):
    cfg = {"material_name": "AS4_3501_6_epoxy", "angles": [0.0, 90.0, 90.0, 0.0],
           "n_plies": 4, "t_ply": 0.25, "Vp": 3.0, "distribution": "uniform",
           "cluster_location": "midplane", "void_shape": "flat",
           "loading_mode": "tension", "nx": 8, "ny": 4, "nz": 4}
    cfg.update(overrides)
    return cfg


@pytest.fixture(scope="module")
def delam_result():
    """A run with a delamination, its toughness and the interface onset."""
    return app_runners.run_analysis(_cfg(
        delamination=Delamination.strip(0, 20.0, 30.0), onset=True,
        G_Ic=0.2, G_IIc=0.8, bk_eta=2.0, knockdown_split=True))


def _page(result) -> AppTest:
    """The page with ``result`` as the last run."""
    at = AppTest.from_file(_APP_PATH, default_timeout=120)
    at.session_state["result"] = result
    at.session_state["layup_str"] = "[0/90]s"
    at.run()
    assert not at.exception
    return at


def _tab(at: AppTest, label: str):
    (tab,) = [t for t in at.tabs if t.label == label]
    return tab


def _tabs_with(at: AppTest, builder: str) -> list[str]:
    """The label of the tab of every appearance of a panel."""
    kind, start = _TITLES[builder]
    out = []
    for tab in at.tabs:
        texts = [e.value if kind == "subheader" else e.label for e in tab.get(kind)]
        out += [tab.label] * sum(t.startswith(start) for t in texts)
    return out


def _move(monkeypatch, **moves) -> None:
    """Put methods in another section of the shared list."""
    entries = tuple(dataclasses.replace(m, section=moves.get(m.key, m.section))
                    for m in methods.METHODS)
    monkeypatch.setattr(methods, "METHODS", entries)


def test_every_panel_names_a_method():
    builders = [build.__name__ for _, build in app_results._PANELS]
    assert sorted(builders) == sorted(_TITLES)          # each once, none missing
    keys = {key for key, _ in app_results._PANELS}
    assert keys - {None} <= {m.key for m in methods.METHODS}
    assert [b.__name__ for k, b in app_results._PANELS if k is None] == [
        "_build_scenario_comparison", "_build_convergence_expander"]


def test_the_tab_follows_the_section(monkeypatch):
    assert panel_tab(None) == RESULTS_TAB
    for m in methods.METHODS:
        assert panel_tab(m.key) == {"established": RESULTS_TAB,
                                    "research": RESEARCH_TAB}[m.section]
    _move(monkeypatch, buckling="research", progressive="established")
    assert panel_tab("buckling") == RESEARCH_TAB
    assert panel_tab("progressive") == RESULTS_TAB


def test_each_panel_is_built_once_in_its_tab(monkeypatch):
    """Whatever the sections, the two tabs share the panels out in order."""
    built = []
    monkeypatch.setattr(app_results, "_PANELS", tuple(
        (key, lambda result, i=i: built.append(i))
        for i, (key, _) in enumerate(app_results._PANELS)))
    for moves in ({}, {"progressive": "established", "fe_coupon": "research"}):
        _move(monkeypatch, **moves)
        built.clear()
        app_results._build_panels(RESULTS_TAB, {})
        in_results = list(built)
        app_results._build_panels(RESEARCH_TAB, {})
        in_research = built[len(in_results):]
        assert sorted(built) == list(range(len(app_results._PANELS)))
        assert in_results == sorted(in_results) and in_research == sorted(in_research)
        for i in in_research:
            assert sections.is_research(app_results._PANELS[i][0])


def test_the_panels_of_a_page_are_in_the_tab_of_their_section(delam_result):
    at = _page(delam_result)
    assert [t.label for t in at.tabs] == [
        "Overview", "Profile", "Mesh", "Results", "Stress", "Export", "Research"]
    # What does not apply to this run: another specimen, no thermal load, no
    # scenario loaded.
    absent = {"_build_short_beam_results", "_build_flexure_results",
              "_build_thermal_results", "_build_scenario_comparison"}
    for key, build in app_results._PANELS:
        expected = [] if build.__name__ in absent else [panel_tab(key)]
        assert _tabs_with(at, build.__name__) == expected, build.__name__
    # The tab opens with what research means; the λ_c metric is in it.
    research = _tab(at, RESEARCH_TAB)
    assert methods.SECTION_MEANING["research"] in research.markdown[0].value
    defects_tab = _tab(at, panel_tab("porous_toughness"))
    assert "Fracture load factor λ_c" in {m.label for m in defects_tab.metric}
    # Its captions point to the other panels by their tab.
    captions = " ".join(c.value for c in defects_tab.caption)
    assert f"Linear buckling panel, {panel_tab('buckling')} tab" in captions
    assert f"Delamination growth panel, {panel_tab('delamination_growth')} tab" in captions


@pytest.mark.parametrize("overrides, builders", [
    ({"loading_mode": "ilss", "thermal_mode": "combined", "delta_T": -100.0},
     ("_build_short_beam_results", "_build_thermal_results")),
    ({"loading_mode": "flexure_3pt"}, ("_build_flexure_results",)),
])
def test_the_specimen_and_thermal_panels(overrides, builders):
    at = _page(app_runners.run_analysis(_cfg(**overrides)))
    keys = {build.__name__: key for key, build in app_results._PANELS}
    for builder in builders:
        assert _tabs_with(at, builder) == [panel_tab(keys[builder])]


def test_moving_a_method_moves_its_panel(monkeypatch, delam_result):
    _move(monkeypatch, progressive="established", porous_toughness="established",
          buckling="research", uncertainty="research")
    at = _page(delam_result)
    assert _tabs_with(at, "_build_progressive_expander") == [RESULTS_TAB]
    assert _tabs_with(at, "_build_defect_results") == [RESULTS_TAB]
    assert _tabs_with(at, "_build_buckling_expander") == [RESEARCH_TAB]
    assert _tabs_with(at, "_build_uq_expander") == [RESEARCH_TAB]
    # The Overview's list, the pointer to the Defects and the sidebar follow.
    overview = _tab(at, "Overview")
    assert any("(Results tab, Defects)" in w.value for w in overview.warning)
    assert not any("are in the Research tab" in c.value
                   for c in _tab(at, RESULTS_TAB).caption)
    assert not any(c.value.startswith("The margin of a delamination") for c in at.caption)
    titles = _method_lists(at)
    assert "- **" + app_overview._plain(methods.method("buckling").title) \
        in titles["research"]


def _method_lists(at: AppTest) -> dict[str, str]:
    """The Markdown list of each section in the Overview's expander."""
    (expander,) = [e for e in _tab(at, "Overview").get("expander")
                   if e.label == "What is established and what is research"]
    lists = {}
    for column in expander.columns:
        heading, entries = (m.value for m in column.markdown)
        lists[heading.strip("*").lower()] = entries
    return lists


def test_the_overview_lists_every_method():
    at = AppTest.from_file(_APP_PATH, default_timeout=120).run()      # before any run
    lists = _method_lists(at)
    assert list(lists) == list(methods.SECTION_MEANING)
    for m in methods.METHODS:
        entry = f"- **{app_overview._plain(m.title)}**: {app_overview._plain(m.summary)}"
        assert entry in lists[m.section]
    assert sum(text.count("- **") for text in lists.values()) >= len(methods.METHODS)
    # The Research tab says what it is before a run too.
    research = _tab(at, RESEARCH_TAB)
    assert methods.SECTION_MEANING["research"] in research.markdown[0].value
    assert len(research.info) == 1


def test_plain_text_escapes_markdown():
    assert app_overview._plain("~5 % of G_Ic [N/mm]") == r"\~5 % of G\_Ic \[N/mm\]"


class TestMethodsBehindTheNumbers:
    """The caption at the top of the Results tab."""

    @staticmethod
    def _used(result, **config):
        merged = {**result, "config": {**result["config"], **config}}
        return [m.key for m in sections.research_methods_used(merged)]

    def test_a_default_run_has_none(self):
        # Quasi-isotropic: no layup scaling above the calibration.
        result = app_runners.run_analysis(
            _cfg(angles=[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0], n_plies=8, nz=8))
        assert self._used(result) == []
        assert app_results._research_caption(result) == ""
        assert self._used(result, failure_criterion="larc04") == ["larc04"]
        assert self._used(result, failure_criterion="hashin") == []
        both = {"porosity_degradation": "directional", "strength_degradation": "stiffness",
                "void_shape": "spherical"}
        assert self._used(result, **both) == ["degradation_options"]
        assert self._used(result, porosity_degradation="directional",
                          void_shape="spherical") == ["degradation_options"]
        assert self._used(result, strength_degradation="stiffness") == ["degradation_options"]
        # The older rules are part of the established stiffness, with their own shape.
        for how in ("diluted", "isotropic"):
            assert self._used(result, porosity_degradation=how, void_shape="spherical") == []
        # Another shape than the one a rule was compared with tests with is not.
        assert self._used(result, void_shape="spherical") == ["porosity_fields"]
        assert self._used(result, void_aspect=2.0) == ["porosity_fields"]
        scaled = {**result, "layup_scale": {"tension": 1.2, "shear": 1.0}}
        assert self._used(scaled) == ["layup_scaling"]
        # Without an FE solve only the empirical numbers remain.
        assert self._used({**scaled, "fe_field": None}, failure_criterion="larc04",
                          **both) == ["layup_scaling"]

    def test_the_caption_names_the_methods(self, monkeypatch, delam_result):
        used = sections.research_methods_used(delam_result)
        assert "porous_toughness" in [m.key for m in used]
        at = _page(delam_result)
        (caption,) = [c.value for c in _tab(at, RESULTS_TAB).caption
                      if c.value.startswith("Research methods behind this run's numbers")]
        assert all(m.title in caption for m in used)
        assert "onset results are in the Research tab" in caption
        _move(monkeypatch, **{m.key: "established" for m in used})
        assert app_results._research_caption(delam_result) == ""

    def test_the_onset_alone_only_points_to_its_tab(self):
        result = app_runners.run_analysis(_cfg(
            angles=[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0], n_plies=8, nz=8,
            onset=True))
        assert app_results._research_caption(result) == (
            "The delamination, fracture and interface-onset results are in the "
            "Research tab.")


class TestSidebarMarks:
    @staticmethod
    def _marks(at):
        return [c.value.split(" is a research method")[0] for c in at.sidebar.caption
                if "is a research method" in c.value]

    def test_the_inputs_that_turn_on_research(self):
        at = AppTest.from_file(_APP_PATH, default_timeout=120).run()
        assert self._marks(at) == ["The onset check", "The margin of a delamination"]
        assert "LaRC04 is a research method" in at.selectbox(key="criterion_select").help
        at.selectbox(key="criterion_select").set_value("larc04").run()
        at.selectbox(key="porosity_degradation").set_value("directional").run()
        at.selectbox(key="strength_degradation").set_value("stiffness").run()
        at.checkbox(key="delam_on").check().run()
        assert not at.exception
        assert self._marks(at) == [
            "LaRC04", "Directional degradation", "The stiffness heuristic",
            "The onset check", "The margin of a delamination",
            "The porosity knockdown of the toughness"]
        at.selectbox(key="tough_law").set_value("none").run()
        assert "The porosity knockdown of the toughness" not in self._marks(at)

    def test_an_established_method_has_no_mark(self, monkeypatch):
        _move(monkeypatch, **{m.key: "established" for m in methods.METHODS})
        at = AppTest.from_file(_APP_PATH, default_timeout=120).run()
        at.selectbox(key="criterion_select").set_value("larc04").run()
        assert not at.exception and self._marks(at) == []
        assert "research" not in at.selectbox(key="criterion_select").help


def test_the_chart_of_a_fracture_specimen_names_the_tab(monkeypatch):
    result = app_runners.run_analysis(_cfg(
        loading_mode="dcb", angles=[0.0] * 4, t_ply=0.5, G_Ic=0.2, G_IIc=0.8, bk_eta=2.0))
    assert result["fe_specimen"] is not None

    def note():
        fig = app_plots.plot_results(result, "[0]_4")
        texts = " ".join(t.get_text() for t in fig.axes[0].texts)
        app_plots.plt.close(fig)
        return texts
    assert f"under Defects in the {panel_tab('porous_toughness')} tab" in note()
    _move(monkeypatch, porous_toughness="established")
    assert "under Defects in the Results tab" in note()


def test_the_criterion_choices_are_unchanged():
    """The marks are captions and help text: a scenario's values still load."""
    assert list(_CRITERION_LABELS) == ["tsai_wu", "hashin", "max_stress", "larc04"]
