"""Isolated future surfaces without audio capture, charts or monitoring clients."""

import streamlit as st

from frontend.components import render_action, render_page_header
from frontend.session import render_activity


def render_voice() -> None:
    """Design the transcript-first workflow without recording or sending audio."""
    render_page_header(
        "Workspace / Voice",
        "Voice Interview",
        "Practice speaking your thought process. A dedicated voice workspace is coming next.",
    )
    preparation, workflow = st.columns([1.5, 1])
    with preparation, st.container(border=True, key="studio_card_voice"):
        st.html(
            '<div class="studio-empty"><span class="studio-empty-symbol">∿</span>'
            '<p class="studio-coming">COMING NEXT</p><h3>Make your thinking heard</h3>'
            "<p>Voice capture and transcription are not available yet. No audio is recorded or uploaded.</p></div>"
        )
        st.write(
            "The planned flow lets you speak an answer, review the transcript, and decide when to submit it for evaluation."
        )
        render_action(
            "Practice with a typed answer",
            "Practice",
            "voice_practice",
            primary=True,
            icon="keyboard",
        )
    with workflow, st.container(border=True, key="studio_card_voice_flow"):
        st.caption("PLANNED EXPERIENCE")
        st.subheader("Your words. Your control.")
        st.markdown(
            "**Record** your explanation.\n\n**Review** and edit the transcript.\n\n**Submit** the reviewed text for evaluation."
        )
        st.caption(
            "Microphone permissions, transcription and recording controls will be added in a later milestone."
        )


def render_progress() -> None:
    """Show real session activity and a truthful empty state for durable progress."""
    render_page_header(
        "Workspace / Reflection",
        "My Progress",
        "Revisit this session's practice. Long-term progress tracking is planned.",
    )
    with st.container(border=True, key="studio_card_progress"):
        st.html(
            '<div class="studio-empty"><span class="studio-empty-symbol">↗</span>'
            "<h3>Your learning story is still taking shape</h3>"
            "<p>Interview sessions, saved history and progress charts are not implemented. No skill metrics are available.</p></div>"
        )
        render_action("Start a practice answer", "Practice", "progress_practice", primary=True)
    with st.container(border=True, key="studio_card_activity"):
        st.subheader("This session's practice")
        render_activity()
        st.caption(
            "Returned categories describe individual evaluations; they are not measurements of progress or factual correctness."
        )


def render_integrations() -> None:
    """Reserve a reviewed integration boundary without requesting monitoring data."""
    render_page_header(
        "Platform / Integrations",
        "MLOps Monitor",
        "A dedicated home for the team's future operational dashboard.",
    )
    with st.container(border=True, key="studio_card_monitor"):
        st.html('<span class="studio-tag accent">TEAM INTEGRATION LATER</span>')
        st.subheader("Monitoring integration is not connected")
        st.write(
            "This space is reserved for reviewed monitoring interfaces from the responsible team. No service readiness, drift, model history or governance metrics are inferred by the frontend."
        )
        st.info(
            "No monitoring data is fetched or displayed in this milestone.",
            icon=":material/link_off:",
        )
    for column, title, description in zip(
        st.columns(3),
        ("Pipeline monitoring", "Model lifecycle", "Governance"),
        (
            "Awaiting the team's supported monitoring interface.",
            "Awaiting reviewed version and model metadata interfaces.",
            "Awaiting approved governance information and presentation requirements.",
        ),
        strict=True,
    ):
        with (
            column,
            st.container(border=True, key=f"studio_card_monitor_{title.split()[0].lower()}"),
        ):
            st.caption("NOT CONNECTED")
            st.subheader(title)
            st.write(description)
