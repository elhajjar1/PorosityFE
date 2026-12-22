"""The app's first-ply-failure envelope panel (headless)."""

import pytest

pytest.importorskip("streamlit")

import matplotlib

matplotlib.use("Agg")

import numpy as np

from porosity_app import runners as app_runners
from porosity_app import summaries as app_summaries

pytestmark = pytest.mark.filterwarnings("ignore:Mesh has .* highly distorted")


def _cfg(**overrides):
    cfg = {"material_name": "T800_epoxy", "angles": [0.0, 90.0, 90.0, 0.0], "n_plies": 4,
           "t_ply": 0.25, "Vp": 3.0, "distribution": "uniform",
           "cluster_location": "midplane", "void_shape": "spherical",
           "loading_mode": "tension", "nx": 10, "ny": 4, "nz": 4}
    cfg.update(overrides)
    return cfg


@pytest.fixture(scope="module")
def result():
    return app_runners.run_analysis(_cfg())


@pytest.fixture(scope="module")
def out(result):
    return app_runners.run_envelope(result, "Nx-Ny")


def test_the_envelope_is_of_the_analysis_model(result, out):
    response, envelope = out["response"], out["envelope"]
    mesh = result["mesh"]
    assert (response.length, response.width, response.thickness) == (
        mesh.L_x, mesh.L_y, mesh.L_z)
    assert envelope.plane == ("Nx", "Ny") and envelope.criterion == "tsai_wu"
    assert envelope.strength_degradation == "empirical"
    assert response.summary()["retention"]["Ex"] < 1.0                 # 3 % voids
    # The uniaxial tension point is the analysis' own first-ply failure,
    # but for the free edge the coupon solve has and this model has not.
    r = response.results(resultants=(envelope.axes["+Nx"]["load"], 0.0, 0.0))
    assert r.max_failure_index == pytest.approx(1.0, rel=1e-8)
    cached = app_runners.run_envelope_cached(("envelope-test",), "Nx-Ny", result)
    np.testing.assert_allclose(cached["envelope"].resultants, envelope.resultants,
                               rtol=1e-12)
    assert set(app_runners.ENVELOPE_PLANES) == {"Nx-Ny", "Nx-Nxy", "Ny-Nxy"}


def test_the_criterion_and_the_strength_rule_carry_over():
    result = app_runners.run_analysis(_cfg(failure_criterion="hashin",
                                           strength_degradation="stiffness"))
    envelope = app_runners.run_envelope(result, "Nx-Nxy")["envelope"]
    assert envelope.criterion == "hashin" and envelope.plane == ("Nx", "Nxy")
    assert envelope.strength_degradation == "stiffness"
    # The heuristic hardly moves it, and past the pristine one in places.
    assert np.all(envelope.retention > 0.9) and envelope.retention.max() > 1.0
    _, _, caption = app_summaries.envelope_summary(
        {"response": app_runners.run_envelope(result, "Nx-Nxy")["response"],
         "envelope": envelope})
    assert "Hashin criterion" in caption and "uncalibrated FE strength heuristic" in caption


def test_larc04_carries_over():
    """The criterion of the analysis: the FE failure table names its modes
    and says what kinking is, and the envelope is drawn with it."""
    result = app_runners.run_analysis(_cfg(loading_mode="compression",
                                           failure_criterion="larc04"))
    rows, modes, caption = app_summaries.fe_failure_summary(result)
    values = {label: value for label, value, _ in rows}
    assert values["Criterion"] == "LaRC04"
    assert len(modes) == 6 and "Fibre compression is kinking" in caption
    out = app_runners.run_envelope(result, "Nx-Ny")
    assert out["envelope"].criterion == "larc04"
    assert "LaRC04 criterion" in app_summaries.envelope_summary(out)[2]


@pytest.mark.parametrize("mode", ["ilss", "flexure_3pt"])
def test_unavailable_for_a_specimen(mode):
    reason = app_runners.envelope_unavailable_reason(
        app_runners.run_analysis(_cfg(loading_mode=mode)))
    assert "compression, tension or shear" in reason


def test_unavailable_with_a_delamination(result):
    from porosity_fe import Delamination
    cracked = app_runners.run_analysis(_cfg(delamination=Delamination.strip(1, 20.0, 30.0)))
    assert "no delamination" in app_runners.envelope_unavailable_reason(cracked)
    assert app_runners.envelope_unavailable_reason(result) is None
    assert app_runners.envelope_unavailable_reason(
        app_runners.run_analysis(_cfg(loading_mode="shear"))) is None


def test_summary(out):
    rows, table, caption = app_summaries.envelope_summary(out)
    assert [r[0] for r in rows] == ["Lowest retention", "E_x retention", "E_y retention",
                                    "G_xy retention"]
    lowest, angle = out["envelope"].min_retention()
    assert rows[0][1] == f"{lowest:.3f}" and f"at {angle:.0f}°" in rows[0][2]
    assert [row["Load"] for row in table] == ["+Nx", "-Nx", "+Ny", "-Ny"]
    point = out["envelope"].axes["-Nx"]
    assert table[1]["First-ply failure (N/mm)"] == f"{point['load']:.4g}"
    assert table[1]["As average stress (MPa)"] == \
        f"{point['load'] / out['envelope'].thickness:.4g}"
    assert table[1]["Retention"] == f"{point['retention']:.3f}"
    assert "Tsai-Wu criterion" in caption
    assert f"{out['envelope'].region} elements" in caption
    assert "ply strengths by the calibrated empirical law" in caption
    assert "not the strength of a multidirectional laminate" in caption


def test_the_panel_runs():
    """Headless: the expander offers the plane, runs on the button and shows
    the metrics, the table of the uniaxial points and the plot."""
    from streamlit.testing.v1 import AppTest

    from tests.test_app_streamlit import _APP_PATH, _button, _run_small_analysis
    at = _run_small_analysis(AppTest.from_file(_APP_PATH, default_timeout=120).run())
    assert not at.exception
    assert at.selectbox(key="envelope_plane").value == "Nx-Ny"
    assert not any(m.label == "Lowest retention" for m in at.metric)
    at.selectbox(key="envelope_plane").set_value("Nx-Nxy").run()
    _button(at, "Run envelope").click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Lowest retention" in labels and "G_xy retention" in labels
    tables = [d.value for d in at.dataframe if "Load" in getattr(d.value, "columns", [])]
    assert list(tables[0]["Load"]) == ["+Nx", "-Nx", "+Nxy", "-Nxy"]
    assert any("First-ply failure is not the strength" in c.value for c in at.caption)
    # Another plane waits for its own run.
    at.selectbox(key="envelope_plane").set_value("Ny-Nxy").run()
    assert not any(m.label == "Lowest retention" for m in at.metric)
