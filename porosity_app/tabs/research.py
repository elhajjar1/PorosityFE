"""The Research tab: the results panels whose method is research.

The panels are the ones of :mod:`porosity_app.tabs.results`; which tab a
panel is in follows :data:`porosity_fe.methods.METHODS`.
"""

from __future__ import annotations

import streamlit as st

from porosity_fe.methods import SECTION_MEANING

from ..sections import RESEARCH_TAB
from .common import _placeholder_tab
from .results import _build_panels


def _build_research_tab(result: dict | None):
    st.markdown(f"The results in this tab come from research methods. "
                f"{SECTION_MEANING['research']}")
    if result is None:
        _placeholder_tab()
        return
    _build_panels(RESEARCH_TAB, result)
