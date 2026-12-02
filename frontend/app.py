"""Run from the repository root with python -m streamlit run frontend/app.py."""

import logging

import streamlit as st

from frontend.components import render_mode_status
from frontend.config import load_settings
from frontend.future import render_integrations, render_progress, render_voice
from frontend.navigation import render_navigation
from frontend.pages import render_help, render_home
from frontend.practice import render_practice
from frontend.question_bank import load_questions
from frontend.theme import apply_theme


def main() -> None:
    """Initialize native navigation, shared presentation and explicit evaluation mode."""
    st.set_page_config(
        page_title="Interview Studio", page_icon="💬", layout="wide", initial_sidebar_state="auto"
    )
    try:
        settings = load_settings()
        questions = load_questions(settings.question_bank_path)
    except ValueError as exc:
        logging.getLogger(__name__).error("Frontend initialization failed: %s", exc)
        st.error(str(exc))
        st.info("Check frontend/params.yaml or FRONTEND_PARAMS, then restart the app.")
        st.stop()
    logging.basicConfig(level=settings.log_level)
    apply_theme()
    page, mode = render_navigation(settings)
    with st.container(key="studio_shell", gap="medium"):
        render_mode_status(mode)
        if page == "Dashboard":
            render_home(settings)
        elif page == "Practice":
            render_practice(settings, questions, mode)
        elif page == "Voice Interview":
            render_voice()
        elif page == "My Progress":
            render_progress()
        elif page == "MLOps Monitor":
            render_integrations()
        else:
            render_help(settings)


if __name__ == "__main__":
    main()
