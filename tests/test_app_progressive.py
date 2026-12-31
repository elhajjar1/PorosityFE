"""The app's progressive-failure panel (headless)."""

import pytest

pytest.importorskip("streamlit")

import matplotlib

matplotlib.use("Agg")

from porosity_app import runners as app_runners
from porosity_app import summaries as app_summaries
from porosity_fe import Calibration

pytestmark = pytest.mark.filterwarnings("ignore:Mesh has .* highly distorted")


def _cfg(**overrides):
    cfg = {"material_name": "T800_epoxy", "angles": [0.0, 90.0, 90.0, 0.0], "n_plies": 4,
           "t_ply": 0.25, "Vp": 3.0, "distribution": "uniform",
           "cluster_location": "midplane", "void_shape": "spherical",
           "loading_mode": "tension", "nx": 10, "ny": 4, "nz": 4,
           "strength_degradation": "empirical"}
    cfg.update(overrides)
    return cfg


@pytest.fixture(scope="module")
def result():
    return app_runners.run_analysis(_cfg())


def test_a_load_path(result):
    out = app_runners.run_progressive(result, "tension")
    assert out.direction == (1.0, 0.0, 0.0) and out.failure_criterion == "max_stress"
    assert out.strength_degradation == "empirical" and out.reserve > 1.5
    rows, table, caption = app_summaries.progressive_summary(out)
    values = {label: value for label, value, _ in rows}
    assert values["Fails by"] == "Fibre tension"
    assert values["Retention"] == f"{out.retention:.3f}"
    assert len(table) == out.n_steps and table[0]["Ply (°)"] == "90"
    assert "maximum-stress criterion" in caption and "an assumption, not a fit" in caption
    assert "hardly lowers" not in caption and "lower bound" not in caption
    cached = app_runners.run_progressive_cached(("progressive-test",), "tension", 0.2, result)
    assert cached.discount.matrix == 0.2


def test_crack_density(result):
    plain = app_runners.run_progressive(result, "tension")
    out = app_runners.run_progressive_cached(
        ("progressive-density",), "tension", 0.001, result, "density")
    assert out.matrix_cracking == "density" and out.ultimate_stress > plain.ultimate_stress
    rows, _, caption = app_summaries.progressive_summary(out)
    assert rows[-1][:2] == ("Matrix cracks", f"{out.crack_density.max():.2g} per mm")
    assert "keeps carrying load between its cracks" in caption and "fraction" not in caption


def test_an_envelope(result):
    out = app_runners.run_progressive(result, "Nx-Ny")
    rows, table, _ = app_summaries.progressive_summary(out)
    assert [r[0] for r in rows] == ["Lowest retention", "Reserve"]
    assert [row["Load"] for row in table] == ["+Nx", "-Nx", "+Ny", "-Ny"]
    assert set(app_runners.PROGRESSIVE_LOADS) == {
        "tension", "compression", "shear", "Nx-Ny", "Nx-Nxy", "Ny-Nxy"}


def test_the_criterion_and_the_default_rule():
    result = app_runners.run_analysis(_cfg(failure_criterion="larc04",
                                           strength_degradation="stiffness"))
    out = app_runners.run_progressive(result, "compression")
    assert out.failure_criterion == "larc04"
    assert "hardly lowers the ply strengths" in app_summaries.progressive_summary(out)[2]


class TestPanel:
    @pytest.fixture(scope="class")
    @staticmethod
    def panel():
        from streamlit.testing.v1 import AppTest

        def script():
            from porosity_app.runners import run_analysis
            from porosity_app.tabs.results import _build_progressive_expander
            _build_progressive_expander(run_analysis({
                "material_name": "T800_epoxy", "angles": [0.0, 90.0, 90.0, 0.0],
                "n_plies": 4, "t_ply": 0.25, "Vp": 3.0, "distribution": "uniform",
                "cluster_location": "midplane", "void_shape": "spherical",
                "loading_mode": "tension", "nx": 6, "ny": 3, "nz": 4}))
        return AppTest.from_function(script, default_timeout=60).run()

    def test_runs_on_demand(self, panel):
        assert not panel.exception and not panel.metric
        panel.button(key="progressive_run").click().run()
        assert not panel.exception and not panel.error
        assert [m.label for m in panel.metric] == [
            "Ultimate stress", "First ply fails at", "Retention", "Fails by"]
        assert not panel.number_input(key="progressive_matrix").disabled
        panel.selectbox(key="progressive_cracking").set_value("density").run()
        assert not panel.metric and panel.number_input(key="progressive_matrix").disabled
        panel.button(key="progressive_run").click().run()
        assert not panel.exception and panel.metric[-1].label == "Matrix cracks"
        panel.selectbox(key="progressive_load").set_value("Nx-Ny").run()
        assert not panel.metric                               # not run for this load yet
        panel.button(key="progressive_run").click().run()
        assert [m.label for m in panel.metric] == ["Lowest retention", "Reserve"]


def test_uncertainty_panel_takes_the_scatter_between_studies():
    """The checkbox replaces the typed CoV and says which one it took."""
    from streamlit.testing.v1 import AppTest

    def script():
        from porosity_app.runners import run_analysis
        from porosity_app.tabs.results import _build_uq_expander
        _build_uq_expander(run_analysis({
            "material_name": "T800_epoxy", "angles": [0.0, 90.0, 90.0, 0.0],
            "n_plies": 4, "t_ply": 0.25, "Vp": 3.0, "distribution": "uniform",
            "cluster_location": "midplane", "void_shape": "spherical",
            "loading_mode": "ilss", "nx": 6, "ny": 3, "nz": 4}))
    panel = AppTest.from_function(script, default_timeout=60).run()
    panel.selectbox(key="uq_mode").set_value("ilss").run()
    # The scatter between the studies is the default; a number is the user's own.
    assert panel.checkbox(key="uq_studies").value
    assert panel.number_input(key="uq_coef_cov").disabled
    panel.button(key="uq_run").click().run()
    assert not panel.exception
    wide = [float(m.value) for m in panel.metric]
    captions = [c.value for c in panel.caption]
    panel.checkbox(key="uq_studies").uncheck().run()
    assert not panel.number_input(key="uq_coef_cov").disabled and not panel.metric
    panel.button(key="uq_run").click().run()
    assert not panel.exception
    narrow = [float(m.value) for m in panel.metric]
    assert not any("between the published studies" in c.value for c in panel.caption)
    assert wide[0] < narrow[0] and wide[2] > narrow[2]
    cov = Calibration.JUDD_WRIGHT_ALPHA_STUDY_COV["ilss"]
    assert any(f"between the published studies: {cov:.2f}" in c for c in captions)


def test_a_mode_without_a_plain_coupon_says_so():
    assert app_runners.envelope_unavailable_reason({"fe_loading": "ilss"})
