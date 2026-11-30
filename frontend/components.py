"""Reusable presentation components; no inference or numerical scoring."""

from html import escape

import streamlit as st

from frontend.api_client import EvaluationResult
from frontend.question_bank import Question

RISK_DISCLAIMER = (
    "Experimental quality prediction, not a factual-correctness check. "
    "Results may be incorrect and require human review."
)


def navigate(page: str) -> None:
    """Move between pages using a button callback before widgets are rendered."""
    st.session_state["navigation"] = page


def render_page_header(section: str, title: str, description: str) -> None:
    """Use a shared, compact page hierarchy with a native accessible title."""
    with st.container(key="studio_page_header", gap=None):
        st.html(f'<div class="studio-overline">{escape(section)}</div>')
        st.title(title)
        st.caption(description)


def render_mode_status(mode: str) -> None:
    """Show the evaluation source without making an unverified readiness claim."""
    if mode == "mock":
        st.warning(
            "MOCK MODE — All evaluation responses are simulated. No model is connected and no answer is scored.",
            icon=":material/science:",
        )
    else:
        st.html(
            '<div class="studio-status"><span class="studio-tag accent">API WORKSPACE</span>'
            "<span>FastAPI evaluation · Connection checked on submit</span></div>"
        )


def render_action(
    label: str, page: str, key: str, *, primary: bool = False, icon: str = "arrow_forward"
) -> None:
    """Render an actual navigation action, never a decorative HTML link."""
    st.button(
        label,
        icon=f":material/{icon}:",
        key=key,
        width="stretch",
        type="primary" if primary else "secondary",
        on_click=navigate,
        args=(page,),
    )


def render_answer_guidance() -> None:
    """Offer a static writing checklist, independent of model output."""
    st.markdown(
        "**A clear answer has a structure**\n\n"
        "Define the idea → explain how it works → give an example → discuss tradeoffs."
    )
    st.caption("Writing guidance only; this checklist does not evaluate your answer.")


def render_feedback(result: EvaluationResult, question: Question, answer: str) -> None:
    """Display the returned category and source alongside an unscored comparison."""
    with st.container(border=True, key="studio_card_result"):
        st.html('<div class="studio-overline">REVIEW / EVALUATION</div>')
        st.subheader("Evaluation result")
        if result.simulated:
            st.warning(
                "SIMULATED RESPONSE · Demo only. This category was selected by you; your answer was not scored.",
                icon=":material/science:",
            )
        else:
            st.caption(f"Source: FastAPI backend · Model version: {result.model_version}")
            st.warning(RISK_DISCLAIMER, icon=":material/warning:")
        result_column, detail_column = st.columns([1, 2])
        with result_column:
            with st.container(key="studio_quality", gap="small"):
                st.html('<div class="studio-result"><p>RETURNED QUALITY CATEGORY</p></div>')
                st.subheader(result.quality_label)
        with detail_column:
            st.write("A starting point for reflection")
            st.caption(
                "The API returns a quality category and model version only. "
                "It does not return a numeric grade, confidence or detailed feedback."
            )
            if result.simulated:
                st.caption("Source: user-selected demo fixture · No model version")
    with st.container(border=True, key="studio_card_comparison"):
        st.subheader("Compare your explanation")
        candidate_column, reference_column = st.columns(2)
        with candidate_column:
            st.markdown("**Your answer**")
            st.text(answer)
        with reference_column:
            st.markdown("**Reference answer**")
            st.text(question.reference_answer)
        st.caption(
            "Review the definition, operations, complexity and tradeoffs. No similarity score is computed here."
        )
    with st.expander("Plan your next revision", icon=":material/edit_note:"):
        st.write(
            "Compare the two explanations yourself. What did you explain clearly? "
            "Which concept or example would you add? Edit your answer above and evaluate again when ready."
        )
        st.caption("Self-review prompts, not personalized model feedback.")
