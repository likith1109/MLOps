"""Typed practice workflow; evaluation is delegated to the unchanged API client."""

import streamlit as st

from frontend.api_client import PredictionError, mock_prediction, predict
from frontend.components import render_answer_guidance, render_feedback, render_page_header
from frontend.config import Settings
from frontend.question_bank import Question
from frontend.session import record_evaluation


def save_draft(question_id: str) -> None:
    """Keep a session-only draft when Streamlit removes an off-page widget."""
    st.session_state.setdefault("drafts", {})[question_id] = st.session_state[
        f"answer_{question_id}"
    ]


def save_question() -> None:
    """Retain topic selection when navigation removes the question widget."""
    st.session_state["selected_question"] = st.session_state["question_id"]


def render_answer_input(settings: Settings, question_id: str) -> None:
    """Render the typed-answer editor, a future extension point for reviewed transcripts."""
    with st.container(key="studio_answer"):
        st.text_area(
            "Your answer",
            height=320,
            max_chars=settings.max_answer_chars,
            placeholder="Start with the core idea. Explain how it works, then add a concrete example…",
            key=f"answer_{question_id}",
            on_change=save_draft,
            args=(question_id,),
        )
    st.caption("Session-only draft · Voice input is planned for a future milestone.")


def render_practice(settings: Settings, questions: list[Question], mode: str) -> None:
    """Collect an answer and display a result only for its matching input snapshot."""
    render_page_header(
        "Workspace / Practice",
        "Practice room",
        "One question. Your own words. A clearer explanation with every attempt.",
    )
    by_id = {question.question_id: question for question in questions}
    if "question_id" not in st.session_state:
        st.session_state["question_id"] = st.session_state.get(
            "selected_question", questions[0].question_id
        )
    context, response = st.columns([1, 1.3], gap="medium")
    with context, st.container(border=True, key="studio_card_question"):
        st.caption("01 / QUESTION CONTEXT")
        question_id = st.selectbox(
            "Choose a question",
            options=list(by_id),
            format_func=lambda key: by_id[key].topic,
            key="question_id",
            on_change=save_question,
        )
        question = by_id[question_id]
        st.subheader(question.question)
        st.caption("DATA STRUCTURES · CURATED PRACTICE")
        with st.expander("Study the reference answer", icon=":material/menu_book:"):
            st.text(question.reference_answer)
        st.divider()
        render_answer_guidance()
    answer_key = f"answer_{question_id}"
    if answer_key not in st.session_state:
        st.session_state[answer_key] = st.session_state.get("drafts", {}).get(question_id, "")
    with response, st.container(border=True, key="studio_card_response"):
        st.caption("02 / YOUR RESPONSE")
        st.subheader("Talk through your approach")
        render_answer_input(settings, question_id)
        candidate_answer = st.session_state[answer_key]
        demo_label = settings.mock_label
        if mode == "mock":
            demo_label = st.selectbox(
                "Simulated result category",
                settings.quality_labels,
                index=settings.quality_labels.index(settings.mock_label),
                key="demo_label",
                help="Chosen by you for the demo. Your answer is not scored.",
            )
        else:
            st.caption("Evaluation sends this question, reference and answer to FastAPI.")
        snapshot = (
            question_id,
            candidate_answer,
            mode,
            demo_label,
            settings.backend_url,
            settings.predict_path,
            settings.timeout_seconds,
        )
        if st.session_state.get("result_snapshot") != snapshot:
            st.session_state.pop("result", None)
        if st.button(
            "Evaluate Answer",
            type="primary",
            icon=":material/auto_awesome:",
            key="evaluate",
            width="stretch",
        ):
            st.session_state.pop("result", None)
            if not candidate_answer.strip():
                st.warning("Please write an answer before evaluating.")
            else:
                try:
                    with st.spinner(
                        "Preparing simulated result…" if mode == "mock" else "Waiting for FastAPI…"
                    ):
                        result = (
                            mock_prediction(demo_label, settings)
                            if mode == "mock"
                            else predict(question, candidate_answer, settings)
                        )
                    st.session_state["result"] = result
                    st.session_state["result_snapshot"] = snapshot
                    record_evaluation(question, result)
                except PredictionError as exc:
                    st.error(str(exc))
                    st.info(
                        "No result was generated. You can retry, or explicitly select Mock mode in the sidebar."
                    )
    result = st.session_state.get("result")
    if result is not None:
        render_feedback(result, question, candidate_answer)
    else:
        with st.container(border=True, key="studio_card_result_empty"):
            st.caption("03 / REFLECTION")
            st.info(
                "Your result will appear here after evaluation. Take your time with your answer.",
                icon=":material/rate_review:",
            )
