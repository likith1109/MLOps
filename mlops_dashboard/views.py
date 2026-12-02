"""Streamlit views for model governance, monitoring, drift, and audit operations."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from mlops_dashboard.api_client import BackendAPIClient, DashboardAPIError
from mlops_dashboard.config import DashboardSettings


def render_api_error(section_label: str, error: DashboardAPIError) -> None:
    """Display sanitized backend errors and highlight unmerged Phase 3 dependencies."""
    if error.endpoint_unavailable:
        st.warning(
            f"{section_label}: endpoint unavailable (HTTP {error.status_code}, `{error.code}`). "
            "The connected backend may not yet include this Phase 3 route."
        )
    elif error.status_code in {401, 403}:
        st.error(
            f"{section_label}: administrative authentication failed (`{error.code}`). "
            "Verify server-side MLOPS_ADMIN_TOKEN configuration."
        )
    elif error.status_code == 409:
        st.warning(f"{section_label}: conflict (`{error.code}`) — {error.message}")
    elif error.status_code == 429:
        st.warning(f"{section_label}: capacity limit reached (`{error.code}`) — {error.message}")
    elif error.status_code == 503:
        st.warning(f"{section_label}: service unavailable (`{error.code}`) — {error.message}")
    else:
        st.error(f"{section_label}: {error.message} (`{error.code}`)")


def format_value(value: Any, fallback: str = "N/A") -> str:
    """Render nullable values explicitly without substituting zeros for missing data."""
    if value is None or value == "":
        return fallback
    return str(value)


def format_ratio(value: Any, decimals: int = 4) -> str:
    """Format a nullable metric ratio in [0, 1] without zero-filling missing values."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "N/A"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def _sanitized_table_rows(
    items: list[dict[str, Any]],
    columns: tuple[str, ...],
    *,
    ratio_columns: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Normalize API record dictionaries into display rows with explicit N/A nulls."""
    rows: list[dict[str, str]] = []
    for item in items:
        row: dict[str, str] = {}
        for col in columns:
            val = item.get(col)
            row[col] = format_ratio(val) if col in ratio_columns else format_value(val)
        rows.append(row)
    return rows


def _render_pagination(key_prefix: str, total: int, limit: int) -> int:
    """Manage offset state and Prev/Next pagination controls for paginated endpoints."""
    offset_key = f"{key_prefix}_offset"
    current_offset = int(st.session_state.get(offset_key, 0))
    if total == 0:
        current_offset = 0
    elif current_offset >= total:
        current_offset = max(0, ((total - 1) // limit) * limit)
    st.session_state[offset_key] = current_offset

    prev_col, info_col, next_col = st.columns([1, 2, 1])
    if prev_col.button(
        "Previous Page",
        key=f"{key_prefix}_prev",
        disabled=current_offset <= 0,
    ):
        st.session_state[offset_key] = max(0, current_offset - limit)
        st.rerun()

    start_idx = current_offset + 1 if total > 0 else 0
    end_idx = min(current_offset + limit, total)
    info_col.caption(f"Showing {start_idx}-{end_idx} of {total} total records")

    if next_col.button(
        "Next Page",
        key=f"{key_prefix}_next",
        disabled=current_offset + limit >= total,
    ):
        st.session_state[offset_key] = current_offset + limit
        st.rerun()

    return int(st.session_state[offset_key])


def render_overview(client: BackendAPIClient, settings: DashboardSettings) -> None:
    """Show live backend liveness, active runtime state, and public model metadata."""
    st.title("System Overview")
    st.caption("Live status retrieved from the shared FastAPI backend.")

    health_data: dict[str, Any] | None = None
    active_data: dict[str, Any] | None = None
    info_data: dict[str, Any] | None = None

    with st.spinner("Loading backend health and active model status..."):
        try:
            health_data = client.get_health()
        except DashboardAPIError as exc:
            render_api_error("Backend health (`GET /health`)", exc)

        try:
            active_data = client.get_active_model()
        except DashboardAPIError as exc:
            render_api_error("Active model (`GET /models/active`)", exc)

        try:
            info_data = client.get_model_info()
        except DashboardAPIError as exc:
            render_api_error("Public model info (`GET /model/info`)", exc)

    col1, col2, col3, col4 = st.columns(4)
    if health_data is not None:
        col1.metric("Backend Status", format_value(health_data.get("status")))
        col2.metric(
            "Model Ready",
            "Ready" if health_data.get("model_ready") is True else "Degraded",
        )
    else:
        col1.metric("Backend Status", "Unavailable")
        col2.metric("Model Ready", "Unknown")

    if active_data is not None:
        col3.metric(
            "Active Model Version",
            format_value(active_data.get("model_version"), "None (Degraded)"),
        )
        col4.metric(
            "Registry Sync",
            format_value(active_data.get("registry_sync_status")),
        )
    elif info_data is not None:
        col3.metric("Active Model Version", format_value(info_data.get("model_version")))
        col4.metric("Registry Sync", "Awaiting /models/active")
    else:
        col3.metric("Active Model Version", "N/A")
        col4.metric("Registry Sync", "N/A")

    if active_data is not None:
        if active_data.get("model_ready") is False:
            st.warning(
                "Backend is in degraded mode (`model_ready=false`). "
                f"Persisted target version: `{format_value(active_data.get('persisted_target_version'))}`."
            )
        st.subheader("Active Runtime State")
        with st.container(border=True):
            st.json(
                {
                    "model_version": active_data.get("model_version"),
                    "configuration_id": active_data.get("configuration_id"),
                    "previous_model_version": active_data.get("previous_model_version"),
                    "persisted_target_version": active_data.get("persisted_target_version"),
                    "activated_at": active_data.get("activated_at"),
                    "model_ready": active_data.get("model_ready"),
                    "registry_sync_status": active_data.get("registry_sync_status"),
                }
            )

    if info_data is not None:
        st.subheader("Public Model Metadata & Limitations")
        with st.container(border=True):
            st.write(
                "**Supported classes:** "
                + ", ".join(str(item) for item in info_data.get("supported_classes", []))
            )
            st.write(
                f"**Question used as feature:** `{info_data.get('question_used_as_feature')}`"
            )
            limitations = info_data.get("limitations") or []
            if limitations:
                st.markdown("**Reviewed limitations:**")
                for item in limitations:
                    st.markdown(f"- {item}")

    st.caption("Configured quality labels: " + ", ".join(settings.quality_labels))


def _render_model_registry_section(models: list[dict[str, Any]] | None) -> None:
    """Display model catalog entries from GET /models without fabricating missing items."""
    st.subheader("Registered & Local Models")
    if models is None:
        return
    if not models:
        st.info("No models returned by `/models`.")
        return

    columns = (
        "model_version",
        "configuration_id",
        "algorithm",
        "approval_status",
        "available_locally",
        "is_active",
        "registry_artifact",
    )
    st.dataframe(_sanitized_table_rows(models, columns), hide_index=True)


def _render_confusion_matrix(
    matrix: Any,
    labels: tuple[str, ...],
) -> None:
    """Render the 4x4 confusion matrix in canonical quality-class order."""
    if not isinstance(matrix, list) or len(matrix) != len(labels):
        st.caption("Confusion matrix: N/A")
        return
    rows: list[dict[str, Any]] = []
    for actual_label, row_values in zip(labels, matrix, strict=True):
        if not isinstance(row_values, list) or len(row_values) != len(labels):
            st.caption("Confusion matrix: N/A")
            return
        row_dict: dict[str, Any] = {"Actual \\ Predicted": actual_label}
        for pred_label, count in zip(labels, row_values, strict=True):
            row_dict[pred_label] = format_value(count)
        rows.append(row_dict)
    st.markdown("**Confusion Matrix (rows = actual, columns = predicted)**")
    st.dataframe(rows, hide_index=True)


def _render_evaluation_section(
    client: BackendAPIClient,
    settings: DashboardSettings,
    models: list[dict[str, Any]] | None,
) -> None:
    """Display stored evaluation summaries and per-class metrics from GET /models/evaluation."""
    st.subheader("Model Evaluation Summaries")
    known_versions = [str(m.get("model_version")) for m in (models or []) if m.get("model_version")]
    filter_options = ["All versions", *known_versions]
    selected_filter = st.selectbox(
        "Filter evaluations by model version",
        options=filter_options,
        key="eval_version_filter",
    )
    query_version = None if selected_filter == "All versions" else selected_filter

    try:
        with st.spinner("Loading model evaluation summaries..."):
            eval_payload = client.get_model_evaluations(model_version=query_version)
    except DashboardAPIError as exc:
        render_api_error("Model evaluations (`GET /models/evaluation`)", exc)
        return

    items = eval_payload.get("items")
    if not isinstance(items, list) or not items:
        st.info("No evaluation summaries available for the selected filter.")
        return

    for idx, summary in enumerate(items):
        version_label = format_value(summary.get("model_version"))
        split_label = format_value(summary.get("evaluation_split"))
        dataset_id = format_value(summary.get("dataset_split_id"))
        with st.container(border=True):
            st.markdown(
                f"### Version `{version_label}` · Split: `{split_label}` · Dataset ID: `{dataset_id}`"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", format_ratio(summary.get("accuracy")))
            m2.metric("Macro-F1", format_ratio(summary.get("macro_f1")))
            m3.metric("Weighted-F1", format_ratio(summary.get("weighted_f1")))
            m4.metric("Balanced Accuracy", format_ratio(summary.get("balanced_accuracy")))

            wandb_url = summary.get("wandb_run_url")
            if isinstance(wandb_url, str) and wandb_url.strip():
                st.markdown(f"**W&B Run:** [{wandb_url}]({wandb_url})")
            else:
                st.caption("W&B Run URL: N/A")

            per_class = summary.get("per_class_metrics")
            if isinstance(per_class, list) and per_class:
                st.markdown("**Per-Class Metrics**")
                st.dataframe(
                    _sanitized_table_rows(
                        per_class,
                        ("quality_class", "precision", "recall", "f1", "support"),
                        ratio_columns=frozenset({"precision", "recall", "f1"}),
                    ),
                    hide_index=True,
                    key=f"per_class_table_{idx}",
                )
            else:
                st.caption("Per-class metrics: N/A")

            _render_confusion_matrix(summary.get("confusion_matrix"), settings.quality_labels)


def _render_promotion_and_rollback_section(
    client: BackendAPIClient,
    settings: DashboardSettings,
    models: list[dict[str, Any]] | None,
    active_data: dict[str, Any] | None,
) -> None:
    """Render guarded model promotion and rollback forms using POST /models/promote & /rollback."""
    st.subheader("Model Promotion & Rollback")

    current_active = active_data.get("model_version") if active_data else None
    previous_active = active_data.get("previous_model_version") if active_data else None
    st.info(
        f"Current serving version: `{format_value(current_active, 'None (Degraded)')}` · "
        f"Previous persisted version: `{format_value(previous_active)}`"
    )

    last_op = st.session_state.pop("last_model_management_result", None)
    if isinstance(last_op, dict):
        st.success(
            f"{last_op['operation']} succeeded: `{format_value(last_op.get('previous_model_version'), 'None')}` "
            f"-> `{last_op.get('active_model_version')}` · "
            f"Audit ID: `{last_op.get('audit_id')}` · "
            f"Registry Sync: `{last_op.get('registry_sync_status')}`"
        )

    promote_col, rollback_col = st.columns(2)

    with promote_col, st.container(border=True):
        st.markdown("#### Promote Model")
        catalog_versions = [
            str(item["model_version"])
            for item in (models or [])
            if item.get("model_version") is not None
        ]
        if catalog_versions:
            target_version = st.selectbox(
                "Target model version",
                options=catalog_versions,
                key="promote_target_version_select",
            )
            matched = next(
                (item for item in (models or []) if str(item.get("model_version")) == target_version),
                None,
            )
            if matched and (
                matched.get("approval_status") != "approved" or not matched.get("available_locally")
            ):
                st.warning(
                    f"Selected version `{target_version}` has approval=`{matched.get('approval_status')}` "
                    f"and available_locally=`{matched.get('available_locally')}`. "
                    "Backend promotion gate rejects unapproved or unavailable models."
                )
        else:
            target_version = st.text_input(
                "Target model version",
                key="promote_target_version_text",
                placeholder="e.g. 2.0.0",
            )

        promote_recovery = st.checkbox(
            "Recovery mode (`expected_active_version = null`, only when no runtime is serving)",
            value=current_active is None,
            key="promote_recovery_null",
        )
        expected_for_promote = None if promote_recovery else current_active
        st.caption(
            f"Precondition `expected_active_version`: `{format_value(expected_for_promote, 'null')}`"
        )

        promote_reason = st.text_area(
            "Promotion reason",
            max_chars=settings.max_reason_chars,
            key="promote_reason_input",
            placeholder="Document evaluation approval and compatibility verification...",
        )
        promote_confirmed = st.checkbox(
            "I confirm activating this model version via POST /models/promote",
            key="promote_confirm_checkbox",
        )
        if st.button("Promote Model", type="primary", key="promote_submit_button"):
            if not promote_confirmed:
                st.warning("Check the confirmation box before promoting.")
            elif not promote_reason.strip():
                st.warning("Enter a non-empty reason before promoting.")
            elif not target_version.strip():
                st.warning("Select or enter a target model version.")
            else:
                try:
                    with st.spinner("Promoting model via backend..."):
                        result = client.promote_model(
                            model_version=target_version,
                            reason=promote_reason,
                            expected_active_version=expected_for_promote,
                        )
                    st.session_state["last_model_management_result"] = {
                        "operation": "Promotion",
                        **result,
                    }
                    st.rerun()
                except DashboardAPIError as exc:
                    render_api_error("Model promotion (`POST /models/promote`)", exc)

    with rollback_col, st.container(border=True):
        st.markdown("#### Rollback Model")
        rollback_recovery = st.checkbox(
            "Recovery mode (`expected_active_version = null`, only when no runtime is serving)",
            value=current_active is None,
            key="rollback_recovery_null",
        )
        expected_for_rollback = None if rollback_recovery else current_active
        st.caption(
            f"Precondition `expected_active_version`: `{format_value(expected_for_rollback, 'null')}`"
        )
        rollback_reason = st.text_area(
            "Rollback reason",
            max_chars=settings.max_reason_chars,
            key="rollback_reason_input",
            placeholder="Document why the previous approved version is being restored...",
        )
        rollback_confirmed = st.checkbox(
            "I confirm rolling back via POST /models/rollback",
            key="rollback_confirm_checkbox",
        )
        if st.button("Rollback Model", key="rollback_submit_button"):
            if not rollback_confirmed:
                st.warning("Check the confirmation box before rolling back.")
            elif not rollback_reason.strip():
                st.warning("Enter a non-empty reason before rolling back.")
            else:
                try:
                    with st.spinner("Rolling back model via backend..."):
                        result = client.rollback_model(
                            reason=rollback_reason,
                            expected_active_version=expected_for_rollback,
                        )
                    st.session_state["last_model_management_result"] = {
                        "operation": "Rollback",
                        **result,
                    }
                    st.rerun()
                except DashboardAPIError as exc:
                    render_api_error("Model rollback (`POST /models/rollback`)", exc)


def render_models_and_governance(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render Model Registry, Evaluation Metrics, and Promotion/Rollback controls."""
    st.title("Models, Evaluation & Promotion")
    st.caption("All registry, evaluation, promotion, and rollback actions execute server-side on FastAPI.")

    models: list[dict[str, Any]] | None = None
    active_data: dict[str, Any] | None = None

    with st.spinner("Loading model catalog and active runtime state..."):
        try:
            models_resp = client.list_models()
            raw_models = models_resp.get("models")
            models = raw_models if isinstance(raw_models, list) else []
        except DashboardAPIError as exc:
            render_api_error("Model catalog (`GET /models`)", exc)

        try:
            active_data = client.get_active_model()
        except DashboardAPIError as exc:
            render_api_error("Active model (`GET /models/active`)", exc)

    tab_registry, tab_eval, tab_manage = st.tabs(
        ["Model Registry", "Evaluation Metrics", "Promotion & Rollback"]
    )
    with tab_registry:
        _render_model_registry_section(models)
    with tab_eval:
        _render_evaluation_section(client, settings, models)
    with tab_manage:
        _render_promotion_and_rollback_section(client, settings, models, active_data)


def _render_monitoring_status_tab(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render GET /monitoring/status and GET /monitoring/history."""
    st.subheader("Drift & Performance Status")
    col_v, col_s = st.columns(2)
    version_filter = col_v.text_input(
        "Model version filter (leave blank for serving version)",
        key="mon_status_version",
        placeholder="e.g. 1.0.0",
    ).strip()
    source_options = ["Default (user)", *settings.monitoring_sources]
    selected_source = col_s.selectbox(
        "Traffic source partition",
        options=source_options,
        key="mon_status_source",
    )
    source_filter = None if selected_source == "Default (user)" else selected_source

    try:
        with st.spinner("Loading monitoring status..."):
            status_data = client.get_monitoring_status(
                model_version=version_filter or None,
                source=source_filter,
            )
    except DashboardAPIError as exc:
        render_api_error("Monitoring status (`GET /monitoring/status`)", exc)
        status_data = None

    if status_data is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Version", format_value(status_data.get("model_version")))
        m2.metric("Data Drift", format_value(status_data.get("data_drift_status")))
        m3.metric("Prediction Drift", format_value(status_data.get("prediction_drift_status")))
        m4.metric("Sample Size", format_value(status_data.get("sample_size")))

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Drifted Features", format_value(status_data.get("drifted_feature_count")))
        d2.metric("Monitored Features", format_value(status_data.get("total_monitored_features")))
        d3.metric("Drifted Share", format_ratio(status_data.get("drifted_feature_share")))
        d4.metric("Schema Version", format_value(status_data.get("feature_schema_version")))

        st.caption(
            f"Reference dataset: `{format_value(status_data.get('reference_dataset_id'))}` · "
            f"Last checked: `{format_value(status_data.get('last_checked_at'))}`"
        )

        features = status_data.get("features")
        if isinstance(features, list) and features:
            st.markdown("**Feature-Level Drift Breakdown**")
            st.dataframe(
                _sanitized_table_rows(
                    features,
                    ("name", "statistical_method", "score", "threshold", "drift_detected"),
                    ratio_columns=frozenset({"score", "threshold"}),
                ),
                hide_index=True,
            )
            st.caption(
                "Note: Do not compare raw drift scores directly across different statistical methods."
            )
        else:
            st.info("No feature-level drift statistics available yet for this partition.")

        perf = status_data.get("performance")
        if isinstance(perf, dict):
            st.markdown("**Labeled Performance Metrics**")
            p1, p2, p3 = st.columns(3)
            p1.metric("Labeled Samples", format_value(perf.get("labeled_sample_count")))
            p2.metric("Accuracy", format_ratio(perf.get("accuracy")))
            p3.metric("Macro-F1", format_ratio(perf.get("macro_f1")))
            recalls = perf.get("per_class_recall")
            if isinstance(recalls, dict) and recalls:
                recall_rows = [
                    {"quality_class": label, "recall": format_ratio(recalls.get(label))}
                    for label in settings.quality_labels
                ]
                st.dataframe(recall_rows, hide_index=True)

    st.divider()
    st.subheader("Monitoring Assessment History")
    try:
        limit = int(
            st.selectbox(
                "History page size",
                options=[10, 25, 50, 100],
                index=2,
                key="mon_history_limit",
            )
        )
        offset = int(st.session_state.get("mon_history_offset", 0))
        history_payload = client.get_monitoring_history(
            model_version=version_filter or None,
            source=source_filter,
            limit=limit,
            offset=offset,
        )
    except DashboardAPIError as exc:
        render_api_error("Monitoring history (`GET /monitoring/history`)", exc)
        return

    total = int(history_payload.get("total", 0))
    _render_pagination("mon_history", total, limit)
    items = history_payload.get("items") or []
    if not items:
        st.info("No historical monitoring assessments recorded for the selected filters.")
        return

    flattened: list[dict[str, str]] = []
    for item in items:
        window = item.get("window") if isinstance(item.get("window"), dict) else {}
        flattened.append(
            {
                "result_id": format_value(item.get("result_id")),
                "model_version": format_value(item.get("model_version")),
                "source": format_value(item.get("source")),
                "scenario": format_value(item.get("scenario")),
                "data_drift_status": format_value(item.get("data_drift_status")),
                "prediction_drift_status": format_value(item.get("prediction_drift_status")),
                "sample_size": format_value(item.get("sample_size")),
                "drifted_feature_share": format_ratio(item.get("drifted_feature_share")),
                "reference_dataset_id": format_value(item.get("reference_dataset_id")),
                "feature_schema_version": format_value(item.get("feature_schema_version")),
                "window_start": format_value(window.get("start_time")),
                "window_end": format_value(window.get("end_time")),
            }
        )
    st.dataframe(flattened, hide_index=True)


def _render_simulations_and_reset_tab(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render normal/drift simulation triggers, run status polling, and monitoring reset."""
    st.subheader("Controlled Simulations & Window Reset")

    norm_col, drift_col = st.columns(2)
    with norm_col, st.container(border=True):
        st.markdown("#### Run Normal Baseline Batch")
        norm_batch = int(
            st.number_input(
                "Batch size",
                min_value=1,
                value=settings.default_simulation_batch_size,
                step=10,
                key="sim_normal_batch_size",
            )
        )
        norm_seed = int(
            st.number_input(
                "Seed",
                min_value=0,
                max_value=4294967295,
                value=settings.default_simulation_seed,
                step=1,
                key="sim_normal_seed",
            )
        )
        if st.button("Run Normal Batch", type="primary", key="sim_normal_submit"):
            try:
                with st.spinner("Submitting normal batch job..."):
                    accepted = client.run_normal_monitoring(batch_size=norm_batch, seed=norm_seed)
                st.session_state["active_monitoring_run_id"] = accepted.get("run_id")
                st.session_state["sim_run_id_lookup"] = str(accepted.get("run_id") or "")
                st.session_state["last_simulation_notice"] = (
                    f"Normal batch accepted: run_id=`{accepted.get('run_id')}`, "
                    f"status=`{accepted.get('status')}`, model_version=`{accepted.get('model_version')}`."
                )
            except DashboardAPIError as exc:
                render_api_error("Normal batch (`POST /monitoring/run-normal`)", exc)

    with drift_col, st.container(border=True):
        st.markdown("#### Induce Controlled Drift Batch")
        scenario = st.selectbox(
            "Drift scenario",
            options=list(settings.drift_scenarios),
            key="sim_drift_scenario",
        )
        drift_batch = int(
            st.number_input(
                "Drift batch size",
                min_value=1,
                value=settings.default_simulation_batch_size,
                step=10,
                key="sim_drift_batch_size",
            )
        )
        drift_seed = int(
            st.number_input(
                "Drift seed",
                min_value=0,
                max_value=4294967295,
                value=settings.default_simulation_seed,
                step=1,
                key="sim_drift_seed",
            )
        )
        if st.button("Induce Drift Batch", key="sim_drift_submit"):
            try:
                with st.spinner("Submitting drift simulation job..."):
                    accepted = client.induce_drift(
                        scenario=scenario,
                        batch_size=drift_batch,
                        seed=drift_seed,
                    )
                st.session_state["active_monitoring_run_id"] = accepted.get("run_id")
                st.session_state["sim_run_id_lookup"] = str(accepted.get("run_id") or "")
                st.session_state["last_simulation_notice"] = (
                    f"Drift batch `{scenario}` accepted: run_id=`{accepted.get('run_id')}`, "
                    f"status=`{accepted.get('status')}`, model_version=`{accepted.get('model_version')}`."
                )
            except DashboardAPIError as exc:
                render_api_error("Drift simulation (`POST /monitoring/induce-drift`)", exc)

    notice = st.session_state.get("last_simulation_notice")
    if isinstance(notice, str) and notice:
        st.success(notice)

    st.divider()
    st.subheader("Simulation Run Progress & Results")
    st.session_state.setdefault(
        "sim_run_id_lookup",
        str(st.session_state.get("active_monitoring_run_id") or ""),
    )
    run_id_input = st.text_input(
        "Simulation run ID",
        key="sim_run_id_lookup",
        placeholder="Enter run_id from an accepted simulation job",
    ).strip()

    if st.button("Check Run Status", key="sim_check_run_status"):
        if not run_id_input:
            st.warning("Enter a simulation run ID first.")
        else:
            try:
                with st.spinner("Fetching simulation run progress..."):
                    run_status = client.get_monitoring_run(run_id_input)
                st.session_state["last_run_status_payload"] = run_status
            except DashboardAPIError as exc:
                render_api_error("Simulation run (`GET /monitoring/runs/{run_id}`)", exc)

    last_run = st.session_state.get("last_run_status_payload")
    if isinstance(last_run, dict):
        processed = int(last_run.get("processed") or 0)
        total = max(int(last_run.get("total") or 0), 0)
        ratio = min(1.0, processed / total) if total > 0 else 0.0
        st.progress(ratio, text=f"Status: {last_run.get('status')} ({processed}/{total})")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Run Status", format_value(last_run.get("status")))
        r2.metric("Processed", f"{processed}/{total}")
        r3.metric("Model Version", format_value(last_run.get("model_version")))
        r4.metric("Result ID", format_value(last_run.get("result_id")))
        if last_run.get("error_code"):
            st.error(f"Simulation run reported error_code: `{last_run.get('error_code')}`")

    st.divider()
    st.subheader("Reset Simulation Monitoring Window")
    with st.container(border=True):
        st.write(
            "Starts a fresh simulation monitoring window for `simulation_normal` and "
            "`simulation_drift`. Retained prediction records and historical drift evidence are preserved."
        )
        reset_confirmed = st.checkbox(
            "I confirm resetting simulation monitoring windows via POST /monitoring/reset",
            key="sim_reset_confirm_checkbox",
        )
        if st.button("Reset Simulation Window", key="sim_reset_submit"):
            if not reset_confirmed:
                st.warning("Check the confirmation box before resetting simulation windows.")
            else:
                try:
                    with st.spinner("Resetting simulation monitoring window..."):
                        reset_resp = client.reset_monitoring()
                    st.success(
                        f"Simulation window reset (`status={reset_resp.get('status')}`, "
                        f"reset_at=`{format_value(reset_resp.get('reset_at'))}`)."
                    )
                except DashboardAPIError as exc:
                    render_api_error("Monitoring reset (`POST /monitoring/reset`)", exc)


def _render_predictions_tab(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render paginated privacy-safe prediction telemetry from GET /monitoring/predictions."""
    st.subheader("Privacy-Safe Prediction Logs")
    c1, c2, c3, c4 = st.columns(4)
    version_filter = c1.text_input(
        "Model version",
        key="pred_log_version",
        placeholder="All versions",
    ).strip()
    quality_filter = c2.selectbox(
        "Predicted quality",
        options=["All", *settings.quality_labels],
        key="pred_log_quality",
    )
    source_filter = c3.selectbox(
        "Source",
        options=["All", *settings.monitoring_sources],
        key="pred_log_source",
    )
    limit = int(
        c4.selectbox(
            "Page size",
            options=[20, 50, 100, 200],
            index=1,
            key="pred_log_limit",
        )
    )
    t1, t2 = st.columns(2)
    start_time = t1.text_input(
        "Start time (UTC RFC 3339, inclusive)",
        key="pred_log_start_time",
        placeholder="e.g. 2026-12-01T00:00:00Z",
    ).strip()
    end_time = t2.text_input(
        "End time (UTC RFC 3339, exclusive)",
        key="pred_log_end_time",
        placeholder="e.g. 2026-12-02T00:00:00Z",
    ).strip()

    offset = int(st.session_state.get("pred_logs_offset", 0))
    try:
        with st.spinner("Loading prediction telemetry..."):
            payload = client.get_monitoring_predictions(
                limit=limit,
                offset=offset,
                model_version=version_filter or None,
                predicted_quality=None if quality_filter == "All" else quality_filter,
                source=None if source_filter == "All" else source_filter,
                start_time=start_time or None,
                end_time=end_time or None,
            )
    except DashboardAPIError as exc:
        render_api_error("Prediction logs (`GET /monitoring/predictions`)", exc)
        return

    total = int(payload.get("total", 0))
    _render_pagination("pred_logs", total, limit)
    items = payload.get("items") or []
    if not items:
        st.info("No prediction logs matched the selected filters.")
        return

    columns = (
        "prediction_id",
        "timestamp",
        "model_version",
        "predicted_quality",
        "latency_ms",
        "source",
        "scenario",
        "batch_id",
        "ground_truth",
        "status",
        "error_code",
        "candidate_word_count",
        "candidate_char_count",
        "reference_word_count",
        "reference_char_count",
        "lexical_similarity",
        "lexical_oov_ratio",
        "feature_schema_version",
    )
    st.dataframe(
        _sanitized_table_rows(
            items,
            columns,
            ratio_columns=frozenset({"lexical_similarity", "lexical_oov_ratio"}),
        ),
        hide_index=True,
    )


def render_monitoring_and_drift(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render Drift Status, Simulations & Reset, and Prediction Logs."""
    st.title("Prediction & Drift Monitoring")
    st.caption("Privacy-safe telemetry, Evidently drift assessments, and controlled simulations.")

    tab_status, tab_sim, tab_preds = st.tabs(
        ["Drift Status & History", "Simulations & Reset", "Prediction Logs"]
    )
    with tab_status:
        _render_monitoring_status_tab(client, settings)
    with tab_sim:
        _render_simulations_and_reset_tab(client, settings)
    with tab_preds:
        _render_predictions_tab(client, settings)


def render_audit_trail(
    client: BackendAPIClient,
    settings: DashboardSettings,
) -> None:
    """Render paginated governance audit records from GET /governance/audit."""
    st.title("Governance & Audit Trail")
    st.caption("Immutable audit log of model approvals, promotions, rollbacks, and rejections.")

    c1, c2, c3 = st.columns(3)
    version_filter = c1.text_input(
        "Model version filter",
        key="audit_version_filter",
        placeholder="Matches previous/requested/resulting",
    ).strip()
    action_filter = c2.selectbox(
        "Action filter",
        options=["All", *settings.audit_actions],
        key="audit_action_filter",
    )
    limit = int(
        c3.selectbox(
            "Page size",
            options=[20, 50, 100, 200],
            index=1,
            key="audit_limit",
        )
    )

    offset = int(st.session_state.get("gov_audit_offset", 0))
    try:
        with st.spinner("Loading governance audit trail..."):
            payload = client.get_governance_audit(
                limit=limit,
                offset=offset,
                model_version=version_filter or None,
                action=None if action_filter == "All" else action_filter,
            )
    except DashboardAPIError as exc:
        render_api_error("Governance audit (`GET /governance/audit`)", exc)
        return

    total = int(payload.get("total", 0))
    _render_pagination("gov_audit", total, limit)
    items = payload.get("items") or []
    if not items:
        st.info("No governance audit records matched the selected filters.")
    else:
        columns = (
            "audit_id",
            "timestamp",
            "action",
            "actor",
            "previous_model_version",
            "requested_model_version",
            "resulting_model_version",
            "outcome",
            "error_code",
            "registry_sync_status",
            "reason",
        )
        st.dataframe(_sanitized_table_rows(items, columns), hide_index=True)

    st.divider()
    with st.expander("Governance Policy & External Observability Links"):
        st.write(
            "- Model promotion requires explicit approval, compatibility checks, and optimistic "
            "concurrency verification via `expected_active_version`."
        )
        st.write(
            "- Audit records omit raw answers, credentials, tokens, and private filesystem paths."
        )
        if settings.grafana_url:
            st.markdown(f"- Grafana: [{settings.grafana_url}]({settings.grafana_url})")
        if settings.prometheus_url:
            st.markdown(f"- Prometheus: [{settings.prometheus_url}]({settings.prometheus_url})")
        if settings.wandb_dashboard_url:
            st.markdown(
                f"- W&B Dashboard: [{settings.wandb_dashboard_url}]({settings.wandb_dashboard_url})"
            )


PageRenderer = Callable[[BackendAPIClient, DashboardSettings], None]
