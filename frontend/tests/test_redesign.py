"""Regression coverage for the Phase 3 presentation and future extension surfaces."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from streamlit.testing.v1 import AppTest

from frontend.config import load_settings
from frontend.question_bank import load_questions

FRONTEND = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Start the UI independently of local deployment environment settings."""
    for name in ("FRONTEND_PARAMS", "FRONTEND_MODE", "BACKEND_URL", "BACKEND_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    return AppTest.from_file(FRONTEND / "app.py").run()


def test_home_primary_action(app: AppTest) -> None:
    """The home call to action opens an immediately usable answer editor."""
    with patch("frontend.api_client.requests.post") as post:
        app.button(key="start_practice").click().run()
    post.assert_not_called()
    assert not app.exception
    assert app.session_state["navigation"] == "Practice"
    assert app.text_area[0].label == "Your answer"
    assert any("Your result will appear here" in item.value for item in app.info)


def test_home_workflow_action(app: AppTest) -> None:
    """The secondary action opens help including the model-risk disclaimer."""
    app.button(key="explore_workflow").click().run()
    assert not app.exception
    assert app.session_state["navigation"] == "About"
    assert any("Experimental quality prediction" in item.value for item in app.warning)


def test_drafts_survive_topic_and_page_navigation(app: AppTest) -> None:
    """A rerun must not lose typed work when widgets temporarily leave the page."""
    app.button(key="nav_practice").click().run()
    first_question = app.selectbox(key="question_id").value
    app.text_area[0].set_value("My array explanation").run()
    app.selectbox(key="question_id").set_value("practice-stacks").run()
    assert app.text_area[0].value == ""
    app.text_area[0].set_value("My stack explanation").run()
    app.selectbox(key="question_id").set_value(first_question).run()
    assert app.text_area[0].value == "My array explanation"
    app.button(key="nav_dashboard").click().run()
    app.button(key="start_practice").click().run()
    assert not app.exception
    assert app.text_area[0].value == "My array explanation"
    app.selectbox(key="question_id").set_value("practice-stacks").run()
    assert app.text_area[0].value == "My stack explanation"


@pytest.mark.parametrize("label", ["Poor", "Needs Improvement", "Good", "Excellent"])
def test_api_feedback_preserves_contract_and_category(app: AppTest, label: str) -> None:
    """Transport fixtures test presentation; labels come directly from the response."""
    app.button(key="nav_practice").click().run()
    app.selectbox(key="mode").set_value("api").run()
    answer = "<script>example</script> My explanation"
    app.text_area[0].set_value(answer)
    settings = load_settings()
    question = load_questions(settings.question_bank_path)[0]
    response = Mock(status_code=200)
    response.json.return_value = {"predicted_quality": label, "model_version": "ui-fixture"}
    with patch("frontend.api_client.requests.post", return_value=response) as post:
        app.button(key="evaluate").click().run()
    assert not app.exception
    post.assert_called_once_with(
        settings.backend_url + settings.predict_path,
        json={
            "question": question.question,
            "reference_answer": question.reference_answer,
            "candidate_answer": answer,
        },
        timeout=settings.timeout_seconds,
        allow_redirects=False,
    )
    assert label in [item.value for item in app.subheader]
    assert any("Model version: ui-fixture" in item.value for item in app.caption)
    assert any("Experimental quality prediction" in item.value for item in app.warning)
    assert answer in [item.value for item in app.text]
    assert not any("SIMULATED RESPONSE" in item.value for item in app.warning)
    # Changing modes invalidates the real result before showing a demo.
    app.selectbox(key="mode").set_value("mock").run()
    assert "Evaluation result" not in [item.value for item in app.subheader]


@pytest.mark.parametrize(
    "page, slug",
    [("Voice Interview", "voice"), ("My Progress", "progress"), ("MLOps Monitor", "monitor")],
)
def test_future_surfaces_are_explicit_and_offline(app: AppTest, page: str, slug: str) -> None:
    """Planned features expose no recording controls, fake charts or network calls."""
    with patch("frontend.api_client.requests.post") as post, patch("requests.get") as get:
        app.button(key=f"nav_{slug}").click().run()
    post.assert_not_called()
    get.assert_not_called()
    assert not app.exception
    assert page in [item.value for item in app.title]
    assert not app.get("audio_input")
    assert not app.get("arrow_vega_lite_chart")
    assert not app.get("metric")
    if page == "Voice Interview":
        assert any("No audio is recorded" in item.value for item in app.get("html"))
    elif page == "My Progress":
        assert any("No skill metrics are available" in item.value for item in app.get("html"))
    else:
        assert any("No monitoring data" in item.value for item in app.info)


def test_backend_setting_change_invalidates_result(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A category cannot be attributed to a newly configured API endpoint."""
    app.button(key="nav_practice").click().run()
    app.text_area[0].set_value("Draft answer")
    app.button(key="evaluate").click().run()
    assert "Evaluation result" in [item.value for item in app.subheader]
    monkeypatch.setenv("BACKEND_URL", "http://example.test:8000")
    app.run()
    assert not app.exception
    assert "Evaluation result" not in [item.value for item in app.subheader]


def test_native_navigation_active_state_and_sections(app: AppTest) -> None:
    """Every destination is a real icon button; only the current one is active."""
    destinations = {
        "dashboard": "Dashboard",
        "practice": "Practice",
        "voice": "Voice Interview",
        "progress": "My Progress",
        "monitor": "MLOps Monitor",
        "about": "About",
    }
    assert not app.radio
    assert app.session_state["navigation"] == "Dashboard"
    for slug, label in destinations.items():
        app.button(key=f"nav_{slug}").click().run()
        assert not app.exception
        assert app.session_state["navigation"] == label
        for other in destinations:
            button = app.button(key=f"nav_{other}")
            assert button.proto.type == ("primary" if other == slug else "secondary")
            assert button.proto.icon.startswith(":material/")
    assert "WORKSPACE" in [item.value for item in app.caption]
    assert "PLATFORM" in [item.value for item in app.caption]


def test_dashboard_feature_actions(app: AppTest) -> None:
    """Feature cards navigate to implemented pages rather than acting as fake links."""
    for key, page in (
        ("feature_practice", "Practice"),
        ("feature_voice", "Voice Interview"),
        ("feature_progress", "My Progress"),
    ):
        app.button(key="nav_dashboard").click().run()
        app.button(key=key).click().run()
        assert not app.exception
        assert app.session_state["navigation"] == page


def test_topic_selection_and_draft_survive_navigation(app: AppTest) -> None:
    """Returning from the dashboard resumes the selected question and its answer."""
    app.button(key="nav_practice").click().run()
    app.selectbox(key="question_id").set_value("practice-stacks").run()
    app.text_area[0].set_value("A stack explanation to resume").run()
    app.button(key="nav_dashboard").click().run()
    app.button(key="start_practice").click().run()
    assert not app.exception
    assert app.selectbox(key="question_id").value == "practice-stacks"
    assert app.text_area[0].value == "A stack explanation to resume"


def test_recent_activity_starts_empty_and_records_only_submissions(app: AppTest) -> None:
    """Real UI activity appears with its source; reruns do not invent more entries."""
    assert not app.dataframe
    assert any("No practice activity yet" in item.value for item in app.get("html"))
    app.button(key="nav_practice").click().run()
    app.text_area[0].set_value("My demo answer")
    app.selectbox(key="demo_label").set_value("Poor")
    app.button(key="evaluate").click().run()
    app.run()
    app.button(key="nav_dashboard").click().run()
    assert not app.exception
    activity = app.dataframe[0].value
    assert len(activity) == 1
    assert activity.iloc[0]["quality_label"] == "Poor"
    assert activity.iloc[0]["source"] == "Demo · simulated"
    assert not activity.iloc[0]["model_version"]
    assert "UTC" in activity.iloc[0]["evaluated_at"]
    app.button(key="nav_practice").click().run()
    app.selectbox(key="mode").set_value("api").run()
    response = Mock(status_code=200)
    response.json.return_value = {
        "predicted_quality": "Needs Improvement",
        "model_version": "activity-fixture",
    }
    with patch("frontend.api_client.requests.post", return_value=response):
        app.button(key="evaluate").click().run()
    app.button(key="nav_progress").click().run()
    activity = app.dataframe[0].value
    assert len(activity) == 2
    assert activity.iloc[0]["quality_label"] == "Needs Improvement"
    assert activity.iloc[0]["source"] == "FastAPI"
    assert activity.iloc[0]["model_version"] == "activity-fixture"
    assert not app.get("metric")
    assert not app.get("arrow_vega_lite_chart")


def test_failed_and_blank_evaluations_do_not_create_activity(app: AppTest) -> None:
    """Empty input and unavailable APIs never become completed practice events."""
    import requests

    app.button(key="nav_practice").click().run()
    app.button(key="evaluate").click().run()
    assert app.warning
    app.selectbox(key="mode").set_value("api").run()
    app.text_area[0].set_value("My answer")
    with patch("frontend.api_client.requests.post", side_effect=requests.ConnectionError):
        app.button(key="evaluate").click().run()
    assert app.error
    app.button(key="nav_dashboard").click().run()
    assert not app.exception
    assert not app.dataframe
    assert any("No practice activity yet" in item.value for item in app.get("html"))


def test_voice_practice_action_does_not_capture_audio(app: AppTest) -> None:
    """The voice page offers a functioning typed alternative, without recording controls."""
    app.button(key="nav_voice").click().run()
    assert not app.get("audio_input")
    with patch("frontend.api_client.requests.post") as post:
        app.button(key="voice_practice").click().run()
    post.assert_not_called()
    assert not app.exception
    assert app.session_state["navigation"] == "Practice"
    assert app.text_area[0].label == "Your answer"
