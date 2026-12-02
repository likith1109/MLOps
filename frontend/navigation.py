"""Accessible navigation built from supported Streamlit buttons and icons."""

from html import escape

import streamlit as st

from frontend.components import navigate
from frontend.config import Settings

PAGES = (
    ("Dashboard", "space_dashboard", "dashboard"),
    ("Practice", "code", "practice"),
    ("Voice Interview", "mic", "voice"),
    ("My Progress", "insights", "progress"),
    ("MLOps Monitor", "monitoring", "monitor"),
    ("About", "info", "about"),
)


def render_navigation(settings: Settings) -> tuple[str, str]:
    """Return the selected page and explicit evaluation mode; never probe a service."""
    st.session_state.setdefault("navigation", "Dashboard")
    page = st.session_state["navigation"]
    with st.sidebar:
        st.markdown(
            f'<div class="studio-brand"><span class="studio-monogram">is<span>·</span></span>'
            f"<div>{escape(settings.title)}<small>THE PRACTICE WORKSPACE</small></div></div>",
            unsafe_allow_html=True,
        )
        with st.container(key="studio_navigation", gap="small"):
            for index, (label, icon, slug) in enumerate(PAGES):
                if index == 0:
                    st.caption("WORKSPACE")
                elif index == 4:
                    st.caption("PLATFORM")
                state = "active" if page == label else "idle"
                with st.container(key=f"studio_nav_{state}_{slug}", gap=None):
                    st.button(
                        label,
                        icon=f":material/{icon}:",
                        key=f"nav_{slug}",
                        type="primary" if page == label else "secondary",
                        width="stretch",
                        on_click=navigate,
                        args=(label,),
                    )
        st.divider()
        with st.container(border=True, key="studio_mode"):
            st.caption("EVALUATION SOURCE")
            mode = st.selectbox(
                "Evaluation mode",
                ["mock", "api"],
                index=["mock", "api"].index(settings.mode),
                format_func=lambda value: (
                    "Demo · simulated" if value == "mock" else "FastAPI · model"
                ),
                key="mode",
                help="Selecting API mode does not verify connectivity. The request runs only on evaluation.",
            )
            st.caption(
                "User-selected demo category"
                if mode == "mock"
                else "Connection checked on evaluation"
            )
        if mode == "api":
            with st.expander("Connection details"):
                st.text(settings.backend_url)
                st.caption(f"Timeout: {settings.timeout_seconds:g} seconds")
        st.caption("PHASE 3 / FRONTEND PREVIEW")
    return page, mode
