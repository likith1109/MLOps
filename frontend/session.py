"""Session-only evaluation activity, separate from durable interview history."""

from datetime import datetime, timezone

import streamlit as st

from frontend.api_client import EvaluationResult
from frontend.question_bank import Question


def record_evaluation(question: Question, result: EvaluationResult) -> None:
    """Record real UI activity without storing answer text or inventing measurements."""
    st.session_state.setdefault("practice_activity", []).append(
        {
            "question_id": question.question_id,
            "topic": question.topic,
            "quality_label": result.quality_label,
            "source": "Demo · simulated" if result.simulated else "FastAPI",
            "model_version": result.model_version,
            "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
    )


def render_activity() -> None:
    """Render only actual evaluation events from this browser session."""
    activity = st.session_state.get("practice_activity", [])
    if not activity:
        st.html(
            '<div class="studio-empty"><span class="studio-empty-symbol">↗</span>'
            "<h3>Your first practice starts here</h3>"
            "<p>Evaluate an answer to see it here. No practice activity yet.</p></div>",
        )
    else:
        st.dataframe(
            list(reversed(activity)),
            hide_index=True,
            width="stretch",
            column_order=["topic", "quality_label", "source", "model_version", "evaluated_at"],
            column_config={
                "topic": "Topic",
                "quality_label": "Returned category",
                "source": "Source",
                "model_version": "Model version",
                "evaluated_at": "Evaluated at",
            },
        )
    st.caption(
        "Current browser session only · Demo entries are simulated · No durable interview history"
    )
