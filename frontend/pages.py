"""Dashboard and About pages for the interview preparation workspace."""

from html import escape

import streamlit as st

from frontend.components import RISK_DISCLAIMER, render_action, render_page_header
from frontend.config import Settings
from frontend.session import render_activity


def render_home(settings: Settings) -> None:
    """Combine an actionable introduction, feature discovery and real session activity."""
    render_page_header(
        "Workspace / Overview",
        "Dashboard",
        "Your space to think clearly, practice deliberately and prepare with purpose.",
    )
    with st.container(key="studio_hero"):
        intro, loop = st.columns([1.8, 1], gap="large", vertical_alignment="center")
        with intro:
            st.html('<span class="studio-tag accent">DATA STRUCTURES / SELF-PACED</span>')
            st.header("Strong answers start with clear thinking.")
            st.write(
                "Step into a focused practice room. Work through a concept, explain it in your own words, and refine your next answer."
            )
            actions = st.columns([1, 1])
            with actions[0]:
                render_action(
                    "Start Interview", "Practice", "start_practice", primary=True, icon="play_arrow"
                )
            with actions[1]:
                render_action("How it works", "About", "explore_workflow", icon="auto_stories")
            st.caption("Typed, single-question practice · No timer · No sign-in")
        with loop:
            st.html("""<div class="studio-loop"><div class="studio-overline">THE PRACTICE LOOP</div>
                <div class="studio-loop-row"><b>01</b><div><strong>Choose a concept</strong><small>Find a topic to work through.</small></div></div>
                <div class="studio-loop-row"><b>02</b><div><strong>Explain your thinking</strong><small>Build an answer in your own words.</small></div></div>
                <div class="studio-loop-row"><b>03</b><div><strong>Reflect and refine</strong><small>Compare with a curated reference.</small></div></div></div>""")
    st.subheader("Make room for your next breakthrough")
    for column, slug, symbol, title, status, description, action, page in zip(
        st.columns(3),
        ("practice", "voice", "progress"),
        ("</>", "∿", "↗"),
        ("Concept practice", "Voice interview", "Your learning journey"),
        ("AVAILABLE NOW", "COMING NEXT", "SESSION ACTIVITY"),
        (
            "Explore arrays, trees, graphs and more. Build a clear technical explanation.",
            "A dedicated space for spoken answers, with transcript review planned next.",
            "Revisit evaluations from this browser session. Long-term progress charts are planned.",
        ),
        ("Open practice", "Explore voice", "View my progress"),
        ("Practice", "Voice Interview", "My Progress"),
        strict=True,
    ):
        with column, st.container(border=True, key=f"studio_card_feature_{slug}", height="stretch"):
            st.html(f'<span class="studio-feature-icon">{escape(symbol)}</span>')
            st.caption(status)
            st.subheader(title)
            st.write(description)
            render_action(action, page, f"feature_{slug}")
    recent, guide = st.columns([1.7, 1], gap="medium")
    with recent, st.container(border=True, key="studio_card_recent"):
        st.subheader("Recent practice")
        render_activity()
    with guide, st.container(border=True, key="studio_card_onboarding"):
        st.caption("GETTING STARTED")
        st.subheader("A focused first attempt")
        st.markdown(
            "**Choose** a familiar concept.\n\n**Explain** it with one concrete example.\n\n**Reflect** using the reference answer."
        )
        st.caption("API output is experimental. Review it with your own judgment.")
    st.caption(
        f"{settings.title} · Curated educational questions, separate from the Mohler training dataset."
    )


def render_help(settings: Settings) -> None:
    """Describe the actual workflow, data handling and model limitations."""
    render_page_header(
        "Platform / Guide",
        "About",
        "A transparent practice experience. Understand the workflow and its limits.",
    )
    workflow, limits = st.columns(2)
    with workflow, st.container(border=True, key="studio_card_help"):
        st.subheader("From concept to clearer answer")
        st.write("Choose Practice, select a topic, write an answer and press Evaluate Answer.")
        st.write("Results use four categories: " + ", ".join(settings.quality_labels) + ".")
        st.write(
            "In Mock mode, you choose a simulated category to preview the result display. No grading takes place."
        )
        st.write(
            "In API mode, only the backend evaluates answers. The frontend performs no ML inference or scoring."
        )
    with limits, st.container(border=True, key="studio_card_limits"):
        st.subheader("Use the result thoughtfully")
        st.warning(RISK_DISCLAIMER, icon=":material/warning:")
        st.write(
            "The model was trained on narrow-domain Mohler short answers. Generalization to other interview domains is unverified and minority-class recall is weak."
        )
    with st.expander("Your answers and privacy", expanded=True, icon=":material/shield:"):
        st.write(
            "Draft answers and evaluation activity stay in the current Streamlit session. Answers are sent to the backend only when you evaluate in API mode. Reloading or disconnecting may reset the session. Avoid including personal or confidential information."
        )
    with st.expander("Connection settings", icon=":material/settings:"):
        st.write(
            "Set BACKEND_URL, BACKEND_TIMEOUT_SECONDS and FRONTEND_MODE before starting Streamlit. See frontend/README.md for commands and the verified API contract."
        )
