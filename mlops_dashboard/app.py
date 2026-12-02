"""Run from the repository root with python -m streamlit run mlops_dashboard/app.py --server.port 8502."""

from __future__ import annotations

import logging

import streamlit as st

from mlops_dashboard.api_client import BackendAPIClient
from mlops_dashboard.config import (
    ConfigurationError,
    DashboardSettings,
    load_settings,
    verify_dashboard_access_token,
)
from mlops_dashboard.views import (
    render_audit_trail,
    render_models_and_governance,
    render_monitoring_and_drift,
    render_overview,
)

PAGES = (
    "Overview",
    "Models & Governance",
    "Monitoring & Drift",
    "Audit Trail",
)


def render_access_gate(settings: DashboardSettings) -> None:
    """Require server-side verification of MLOPS_DASHBOARD_ACCESS_TOKEN before rendering UI."""
    st.title(settings.title)
    st.caption(settings.subtitle)
    st.info(
        "Administrator access required. Enter the dashboard access token configured on the server."
    )
    with st.form("dashboard_access_gate", clear_on_submit=True):
        submitted_token = st.text_input(
            "Dashboard access token",
            type="password",
            key="gate_token_input",
            help="Validated server-side against MLOPS_DASHBOARD_ACCESS_TOKEN.",
        )
        submitted = st.form_submit_button("Unlock Dashboard", type="primary")
    if submitted:
        if verify_dashboard_access_token(submitted_token, settings):
            st.session_state["dashboard_authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid dashboard access token.")


def _sign_out() -> None:
    """Clear authenticated dashboard session state before the script body reruns."""
    st.session_state["dashboard_authenticated"] = False


def render_sidebar(settings: DashboardSettings) -> str:
    """Render authenticated navigation, backend target summary, and external links."""
    with st.sidebar:
        st.title(settings.title)
        st.caption(settings.subtitle)
        page = st.radio("Navigation", list(PAGES), key="dashboard_navigation")
        st.divider()
        st.caption(f"Backend URL: {settings.backend_url}")
        st.caption(f"Timeout: {settings.timeout_seconds:g}s")
        if st.button("Refresh Data", key="refresh_dashboard"):
            st.rerun()
        st.button("Sign Out", key="sign_out_dashboard", on_click=_sign_out)
        st.divider()
        st.subheader("Observability & Registry")
        if settings.grafana_url:
            st.markdown(f"- [Grafana Dashboards]({settings.grafana_url})")
        if settings.prometheus_url:
            st.markdown(f"- [Prometheus UI]({settings.prometheus_url})")
        if settings.wandb_dashboard_url:
            st.markdown(f"- [W&B Experiments]({settings.wandb_dashboard_url})")
        else:
            st.caption("W&B Dashboard URL not configured (`WANDB_DASHBOARD_URL`).")
        if settings.wandb_registry_model:
            st.caption(f"W&B Registry: `{settings.wandb_registry_model}`")
        st.markdown(f"- [FastAPI Swagger Docs]({settings.backend_url}/docs)")
    return str(page)


def main() -> None:
    """Initialize configuration, enforce fail-closed access gate, and route pages."""
    st.set_page_config(page_title="MLOps Control Center", page_icon="🛡️", layout="wide")
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        logging.getLogger(__name__).error("Dashboard configuration error: %s", exc)
        st.title("MLOps Control Center")
        st.error(f"Dashboard startup blocked (fail-closed): {exc}")
        st.info(
            "Configure separate MLOPS_ADMIN_TOKEN and MLOPS_DASHBOARD_ACCESS_TOKEN environment "
            "variables on the server, then restart the dashboard."
        )
        st.stop()
        return

    logging.basicConfig(level=settings.log_level)

    if st.session_state.get("dashboard_authenticated") is not True:
        render_access_gate(settings)
        st.stop()
        return

    client = BackendAPIClient(settings)
    page = render_sidebar(settings)

    if page == "Overview":
        render_overview(client, settings)
    elif page == "Models & Governance":
        render_models_and_governance(client, settings)
    elif page == "Monitoring & Drift":
        render_monitoring_and_drift(client, settings)
    else:
        render_audit_trail(client, settings)


if __name__ == "__main__":
    main()
