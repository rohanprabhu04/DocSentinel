"""DocSentinel Phase 1 Streamlit Presentation Layer.

Connects the interactive review dashboard to `src/pipeline.py`, `src/database.py`,
and `src/ingestion.render_preview_pages()`. Contains no OCR logic, ML inference,
regex parsing, or raw SQL queries.
"""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ALLOWED_EXTENSIONS,
    DEMO_SAMPLES,
    FINANCIAL_DOC_CLASSES,
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
    REVIEW_STATUSES,
    RISK_LEVELS,
    SAMPLES_DIR,
    DocSentinelError,
)
from src.database import (
    ensure_database_ready,
    get_document,
    get_vendor_history,
    list_documents,
    update_review_status,
)
from src.ingestion import render_preview_pages
from src.pipeline import analyze_document, health_check


@st.cache_resource
def _warmup_backend_resources() -> dict[str, Any]:
    """Initialize SQLite schema, ML models, and RapidOCR once per process."""
    return health_check()["data"]


def _init_session_state() -> None:
    """Initialize per-session UI state keys once."""
    st.session_state.setdefault("last_upload_token", None)
    st.session_state.setdefault("active_document_id", None)
    st.session_state.setdefault("active_error", None)
    st.session_state.setdefault("active_previews", [])
    st.session_state.setdefault("last_elapsed_seconds", None)
    st.session_state.setdefault("drawer_document_id", None)


def _format_currency(amount: float | None, currency: str) -> str:
    if amount is None:
        return "Not Detected"
    return f"{currency} {amount:,.2f}"


def _escape_markdown(text: str) -> str:
    """Escape Markdown metacharacters in untrusted OCR strings displayed in st.table."""
    return re.sub(r"([\\`*_{}\[\]()#+\-!|])", r"\\\1", text)


def _render_extracted_fields_table(fields: dict[str, Any], alt_text: str) -> None:
    """Render extracted financial entities in a compact key-value table."""
    currency = fields.get("currency") or "INR"
    vendor_name = fields.get("vendor_name")
    doc_number = fields.get("document_number")
    doc_date = fields.get("date")
    st.table(
        {
            "Vendor / merchant": _escape_markdown(str(vendor_name))
            if vendor_name
            else "Not Detected",
            "Document / invoice ID": _escape_markdown(str(doc_number))
            if doc_number
            else "Not Detected",
            "Document date": _escape_markdown(str(doc_date)) if doc_date else "Not Detected",
            "Total amount": _format_currency(fields.get("total_amount"), currency),
            "Tax amount": _format_currency(fields.get("tax_amount"), currency),
            "Currency": _escape_markdown(str(currency)),
        },
        border="horizontal",
        width="stretch",
        alt=alt_text,
    )


def _render_risk_flags(flags: list[dict[str, str]]) -> None:
    """Render risk explanation flags or a clean Low-risk confirmation alert."""
    if not flags:
        st.success(
            "No duplicate records or statistical amount anomalies detected.",
            title="Low risk verification",
            icon=":material/check_circle:",
        )
        return

    for flag in flags:
        sev = flag["severity"]
        if sev == "High":
            st.error(flag["message"], title=flag["flag_code"], icon=":material/gpp_bad:")
        elif sev == "Medium":
            st.warning(flag["message"], title=flag["flag_code"], icon=":material/warning:")
        else:
            st.info(flag["message"], title=flag["flag_code"], icon=":material/info:")


def _build_vendor_chart_dataframe(
    recent_transactions: list[dict[str, Any]],
    current_label: str,
    current_amount: float | None,
) -> pd.DataFrame:
    """Build a chronological DataFrame for the vendor baseline ECharts comparison."""
    ordered = list(reversed(recent_transactions))
    rows: list[dict[str, Any]] = []
    seen_labels: dict[str, int] = {}
    for tx in ordered:
        doc_num = tx.get("doc_number") or f"TX-{tx['id']}"
        base_label = f"{tx['transaction_date']} · {doc_num}"
        count = seen_labels.get(base_label, 0) + 1
        seen_labels[base_label] = count
        label = base_label if count == 1 else f"{base_label} ({count})"
        rows.append(
            {
                "Transaction": label,
                "Historical baseline": float(tx["total_amount"]),
                "Current document": None,
            }
        )

    if current_amount is not None:
        rows.append(
            {
                "Transaction": f"Current · {current_label}",
                "Historical baseline": None,
                "Current document": float(current_amount),
            }
        )
    return pd.DataFrame(rows)


def _render_vendor_history_context(active_doc: dict[str, Any]) -> None:
    """Render vendor historical baseline KPIs, chart, and recent transactions (F9)."""
    predicted_class = active_doc["classification"]["predicted_class"]
    fields = active_doc["extracted_fields"]
    vendor_id = fields.get("vendor_id")
    if predicted_class not in FINANCIAL_DOC_CLASSES and vendor_id is None:
        return

    currency = fields.get("currency") or "INR"
    current_amount = fields.get("total_amount")
    doc_id = active_doc["document_id"]

    with st.container(border=True):
        st.subheader("Vendor history context", anchor=False)
        if vendor_id is None:
            st.info(
                "No matched vendor record was found in SQLite for this document.",
                title="Vendor baseline unavailable",
                icon=":material/store:",
            )
            return

        history = get_vendor_history(
            int(vendor_id),
            recent_limit=10,
            exclude_document_id=doc_id,
            exclude_flagged=True,
        )
        if history is None or history["summary"]["transaction_count"] == 0:
            vendor_label = fields.get("vendor_name") or "this vendor"
            st.info(
                f"No prior historical transactions exist yet for {vendor_label}. "
                f"Current document amount: {_format_currency(current_amount, currency)}.",
                title="New vendor (cold start)",
                icon=":material/new_releases:",
            )
            return

        summary = history["summary"]
        recent = history["recent_transactions"]
        avg_amount = float(summary["avg_amount"])
        max_amount = float(summary["max_amount"])
        min_amount = float(summary["min_amount"])
        tx_count = int(summary["transaction_count"])

        st.caption(
            f"Historical baseline for {history['vendor_name']} "
            f"(excluding the active document) compared against the current upload."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Past transactions",
            str(tx_count),
            border=True,
            height="stretch",
        )
        m2.metric(
            "Historical average",
            _format_currency(avg_amount, currency),
            border=True,
            height="stretch",
        )
        m3.metric(
            "Historical max",
            _format_currency(max_amount, currency),
            delta=f"Min: {_format_currency(min_amount, currency)}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        if current_amount is not None and avg_amount > 0:
            ratio = float(current_amount) / avg_amount
            pct_diff = (ratio - 1.0) * 100.0
            delta_text = f"{pct_diff:+.0f}% vs avg ({ratio:.1f}x)"
            delta_color = "inverse" if ratio >= 2.0 else "off"
        else:
            delta_text = None
            delta_color = "off"
        m4.metric(
            "Current document",
            _format_currency(current_amount, currency),
            delta=delta_text,
            delta_color=delta_color,
            border=True,
            height="stretch",
        )

        current_label = fields.get("document_number") or active_doc["filename"]
        chart_df = _build_vendor_chart_dataframe(
            recent_transactions=recent,
            current_label=str(current_label),
            current_amount=float(current_amount) if current_amount is not None else None,
        )

        chart_col, table_col = st.columns([1.35, 1.0], gap="medium")
        with chart_col:
            st.markdown("**Amount vs. vendor historical baseline**")
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "localized"},
                    "grid": {"left": "4%", "right": "4%", "bottom": "18%", "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {
                        "type": "category",
                        "axisLabel": {"rotate": 25, "interval": 0},
                    },
                    "yAxis": {"type": "value", "name": currency},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Historical baseline",
                            "barGap": "-100%",
                            "encode": {"x": "Transaction", "y": "Historical baseline"},
                            "markLine": {
                                "silent": True,
                                "data": [
                                    {
                                        "yAxis": avg_amount,
                                        "name": "Historical avg",
                                        "label": {"formatter": f"Avg: {avg_amount:,.0f}"},
                                    }
                                ],
                            },
                        },
                        {
                            "type": "bar",
                            "name": "Current document",
                            "encode": {"x": "Transaction", "y": "Current document"},
                        },
                    ],
                },
                height=300,
                key=f"vendor_history_chart_{doc_id}",
                alt=(
                    f"Bar chart comparing {history['vendor_name']} recent historical "
                    f"amounts against the current document amount"
                ),
            )

        with table_col:
            st.markdown("**Recent prior transactions**")
            recent_rows = [
                {
                    "Date": tx["transaction_date"],
                    "Document ID": _escape_markdown(str(tx["doc_number"]))
                    if tx["doc_number"]
                    else "Not Detected",
                    "Type": tx["doc_type"],
                    "Amount": _format_currency(tx["total_amount"], currency),
                    "Source": "Seeded" if tx["is_seeded"] else "Uploaded",
                }
                for tx in recent[:6]
            ]
            st.table(
                recent_rows,
                border="horizontal",
                width="stretch",
                alt=f"Recent historical transactions for {history['vendor_name']}",
            )


def _run_document_analysis(file_bytes: bytes, filename: str) -> None:
    """Run pipeline analysis + preview rendering and update active session state."""
    with st.spinner(
        "Running OCR/text extraction, ML classification, and risk scoring..."
    ):
        t0 = time.perf_counter()
        result = analyze_document(file_bytes, filename)
        elapsed = time.perf_counter() - t0

    st.session_state["last_elapsed_seconds"] = elapsed
    if result["status"] == "success":
        st.session_state["active_document_id"] = result["data"]["document_id"]
        st.session_state["active_error"] = None
        try:
            st.session_state["active_previews"] = render_preview_pages(
                file_bytes, filename
            )
        except DocSentinelError:
            st.session_state["active_previews"] = []
    else:
        st.session_state["active_error"] = result["error"]
        st.session_state["active_document_id"] = None
        st.session_state["active_previews"] = []


def _load_demo_sample(sample_filename: str) -> None:
    """Read a curated sample file from data/samples/ and analyze it."""
    sample_path = SAMPLES_DIR / sample_filename
    if not sample_path.is_file():
        st.session_state["active_error"] = {
            "code": "NOT_FOUND",
            "message": f"Built-in sample file '{sample_filename}' was not found in data/samples/.",
            "http_status": 404,
        }
        st.session_state["active_document_id"] = None
        st.session_state["active_previews"] = []
        return

    try:
        sample_bytes = sample_path.read_bytes()
    except OSError as exc:
        st.session_state["active_error"] = {
            "code": "INTERNAL_ERROR",
            "message": f"Unable to read sample '{sample_filename}': {exc}",
            "http_status": 500,
        }
        st.session_state["active_document_id"] = None
        st.session_state["active_previews"] = []
        return

    _run_document_analysis(sample_bytes, sample_filename)


def _handle_review_action(doc_id: str, new_status: str) -> None:
    """Persist an Approve or Flag audit decision in SQLite."""
    try:
        update_review_status(doc_id, new_status)
        st.session_state["active_error"] = None
    except DocSentinelError as exc:
        st.session_state["active_error"] = exc.to_dict()["error"]


def _on_queue_inspect_click(doc_ids: list[str]) -> None:
    """Store the clicked queue row's document_id so the detail drawer opens."""
    click = st.session_state.get("queue_inspect_click")
    if click is None:
        return
    row_idx = int(click["row"])
    if 0 <= row_idx < len(doc_ids):
        st.session_state["drawer_document_id"] = doc_ids[row_idx]


@st.dialog("Document audit details", width="large", position="right")
def _show_document_drawer(doc_id: str) -> None:
    """Render full inspection details and audit actions in a right-side drawer (F8)."""
    doc = get_document(doc_id)
    if doc is None:
        st.error(
            f"Document '{doc_id}' was not found in SQLite.",
            title="Document not found",
            icon=":material/error:",
        )
        return

    classification = doc["classification"]
    fields = doc["extracted_fields"]
    risk = doc["risk"]
    currency = fields.get("currency") or "INR"

    st.caption(
        f"File: {doc['filename']} | Type: {doc['file_type'].upper()} | "
        f"Pages: {doc['page_count']} | Source: {doc['extraction_source']} | "
        f"Processed: {doc['created_at']}"
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Class", classification["predicted_class"], border=True, height="stretch")
    d2.metric(
        "Confidence",
        f"{classification['confidence'] * 100:.1f}%",
        border=True,
        height="stretch",
    )
    d3.metric(
        "Risk score",
        f"{int(risk['score'])} / 100 ({risk['level']})",
        border=True,
        height="stretch",
    )
    d4.metric("Review", doc["review_status"], border=True, height="stretch")

    st.markdown("**Extracted financial fields**")
    _render_extracted_fields_table(fields, alt_text=f"Extracted fields for {doc['filename']}")

    st.markdown("**Risk explanation flags**")
    _render_risk_flags(risk.get("flags", []))

    vendor_hist = risk.get("vendor_history")
    if vendor_hist is not None:
        st.caption(
            f"Vendor baseline — Past transactions: {vendor_hist.get('past_count', 0)} | "
            f"Avg: {_format_currency(vendor_hist.get('avg_amount'), currency)} | "
            f"Max: {_format_currency(vendor_hist.get('max_amount'), currency)}"
        )

    st.markdown("**Extracted text**")
    st.code(doc["raw_text"] or "No text available.", language="text")

    st.divider()
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            "Approve",
            type="primary",
            icon=":material/check_circle:",
            key=f"drawer_approve_{doc_id}",
        ):
            _handle_review_action(doc_id, "Approved")
            st.rerun()

        if st.button(
            "Flag",
            type="secondary",
            icon=":material/flag:",
            key=f"drawer_flag_{doc_id}",
        ):
            _handle_review_action(doc_id, "Flagged")
            st.rerun()

        if st.button(
            "Load in main view",
            type="tertiary",
            icon=":material/open_in_new:",
            key=f"drawer_load_{doc_id}",
        ):
            st.session_state["active_document_id"] = doc_id
            st.session_state["active_previews"] = []
            st.session_state["active_error"] = None
            st.session_state["last_elapsed_seconds"] = None
            st.rerun()


st.set_page_config(
    page_title="DocSentinel — Document intelligence & risk review",
    page_icon=":material/verified_user:",
    layout="wide",
)

_init_session_state()
health = _warmup_backend_resources()
if not (
    health.get("database_ready")
    and health.get("classifier_loaded")
    and health.get("anomaly_model_loaded")
    and health.get("ocr_ready")
):
    _warmup_backend_resources.clear()
    health = _warmup_backend_resources()

db_error_message: str | None = None
try:
    # Ensure database remains initialized even if deleted after initial warmup.
    ensure_database_ready()
except Exception:
    db_error_message = (
        "Unable to initialize the local SQLite database. Please check file permissions."
    )

# Sidebar: Live system readiness + MVP workflow guide
with st.sidebar:
    st.header("System readiness", anchor=False)
    st.caption("Live local CPU pipeline status (SQLite, ML models, RapidOCR).")
    st.table(
        {
            ":material/database: SQLite database": (
                "Ready" if health.get("database_ready") else "Offline"
            ),
            ":material/category: 4-class classifier": (
                "Loaded" if health.get("classifier_loaded") else "Missing"
            ),
            ":material/analytics: Isolation Forest": (
                "Loaded" if health.get("anomaly_model_loaded") else "Missing"
            ),
            ":material/document_scanner: OCR engine": (
                "Ready" if health.get("ocr_ready") else "Offline"
            ),
            ":material/store: Seeded vendors": str(health.get("seeded_vendors_count", 0)),
        },
        border="horizontal",
        width="stretch",
        alt="Live system readiness status for database, models, and OCR",
    )

    st.divider()
    st.subheader("Quick-demo samples", anchor=False)
    st.caption("Load a curated test case from data/samples/ in one click.")
    for sample in DEMO_SAMPLES:
        if st.button(
            sample["label"],
            icon=sample["icon"],
            help=sample["description"],
            key=f"sample_btn_{sample['filename']}",
            width="stretch",
        ):
            _load_demo_sample(sample["filename"])

    st.divider()
    st.subheader("Review workflow", anchor=False)
    st.caption(
        "1. Upload one PDF (up to 5 pages) or image (PNG/JPG/JPEG, max 10 MB), "
        "or click a Quick-demo sample.\n"
        "2. Inspect predicted class, extracted fields, risk flags, and vendor history.\n"
        "3. Click Approve or Flag to persist the audit decision in SQLite."
    )

# Main Header
st.title("DocSentinel", anchor=False)
st.caption(
    "Automated enterprise document classification, financial extraction, and explainable risk review."
)

# Upload Panel (rendered before heavy analysis so UI chrome paints immediately)
with st.container(border=True):
    st.subheader("Document upload", anchor=False)
    uploaded_file = st.file_uploader(
        "Upload a single financial or business document",
        type=list(ALLOWED_EXTENSIONS),
        help=(
            f"Accepted formats: {', '.join(ext.upper() for ext in ALLOWED_EXTENSIONS)}. "
            f"Max size: {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB; PDF max {MAX_PDF_PAGES} pages."
        ),
        key="document_uploader",
    )
    st.caption(
        f"Supported formats: PDF (up to {MAX_PDF_PAGES} pages), PNG, JPG, JPEG — up to 10 MB."
    )

# Process new upload once per distinct file selection (prevents re-analysis on button reruns)
if uploaded_file is not None:
    upload_token = (
        getattr(uploaded_file, "file_id", None)
        or f"{uploaded_file.name}:{uploaded_file.size}"
    )
    if upload_token != st.session_state["last_upload_token"]:
        st.session_state["last_upload_token"] = upload_token
        _run_document_analysis(uploaded_file.getvalue(), uploaded_file.name)
else:
    if st.session_state["last_upload_token"] is not None:
        st.session_state["active_error"] = None
    st.session_state["last_upload_token"] = None

# Display validation / pipeline errors cleanly
active_error = st.session_state.get("active_error")
active_doc_id = st.session_state.get("active_document_id")
active_doc: dict[str, Any] | None = None
if active_doc_id and db_error_message is None:
    try:
        active_doc = get_document(active_doc_id)
    except Exception:
        db_error_message = "Unable to load the active document record from SQLite."

if db_error_message is not None:
    st.error(
        db_error_message,
        title="Database error",
        icon=":material/error:",
    )
elif active_error is not None:
    st.error(
        f"{active_error['message']} (HTTP {active_error['http_status']})",
        title=f"Validation error: {active_error['code']}",
        icon=":material/error:",
    )
elif active_doc is None:
    st.info(
        "Upload a PDF, PNG, JPG, or JPEG document above to run live classification, "
        "financial entity extraction, and ML anomaly detection.",
        title="Ready to analyze",
        icon=":material/upload_file:",
    )
else:
    doc_id = active_doc["document_id"]
    classification = active_doc["classification"]
    fields = active_doc["extracted_fields"]
    risk = active_doc["risk"]
    current_review_status = active_doc["review_status"]
    elapsed_sec = st.session_state.get("last_elapsed_seconds")

    # Two-Column Inspection View
    left_col, right_col = st.columns([1.0, 1.25], gap="medium")

    with left_col:
        with st.container(border=True):
            st.subheader("Document preview", anchor=False)
            timing_note = f" | Processed in {elapsed_sec:.2f}s" if elapsed_sec is not None else ""
            st.caption(
                f"File: {active_doc['filename']} | Type: {active_doc['file_type'].upper()} | "
                f"Pages: {active_doc['page_count']} | "
                f"Source: {active_doc['extraction_source']}{timing_note}"
            )

            previews: list[bytes] = st.session_state.get("active_previews") or []
            if previews:
                total_pages = len(previews)
                for idx, page_png in enumerate(previews, start=1):
                    caption = f"Page {idx} of {total_pages}" if total_pages > 1 else None
                    st.image(
                        page_png,
                        caption=caption,
                        width="stretch",
                        alt=(
                            f"Rendered preview for page {idx} of {total_pages} "
                            f"in {active_doc['filename']}"
                        ),
                    )
            else:
                st.info(
                    "Preview image is available during the active upload session; "
                    "extracted text is preserved below.",
                    icon=":material/visibility:",
                )

            st.markdown("**Extracted text preview**")
            st.code(active_doc["raw_text"] or "No text available.", language="text")

    with right_col:
        # Classification & Confidence
        with st.container(border=True):
            st.subheader("Document classification", anchor=False)
            c1, c2 = st.columns(2)
            c1.metric(
                "Predicted class",
                classification["predicted_class"],
                border=True,
                height="stretch",
            )
            c2.metric(
                "Model confidence",
                f"{classification['confidence'] * 100:.1f}%",
                border=True,
                height="stretch",
            )
            if classification["low_confidence"]:
                st.warning(
                    "Classifier confidence is below 60%. Please verify document type manually.",
                    title="Low confidence prediction",
                    icon=":material/warning:",
                )

        # Extracted Financial Entities
        with st.container(border=True):
            st.subheader("Extracted financial fields", anchor=False)
            currency = fields.get("currency") or "INR"
            _render_extracted_fields_table(
                fields,
                alt_text="Extracted financial entities for the active document",
            )

        # Risk Score, Explanation Flags & Review Actions
        with st.container(border=True):
            st.subheader("Risk & anomaly assessment", anchor=False)
            r1, r2 = st.columns(2)
            risk_level = risk["level"]
            risk_score = int(risk["score"])

            r1.metric(
                "Risk score",
                f"{risk_score} / 100",
                border=True,
                height="stretch",
            )
            r2.metric(
                "Risk band",
                risk_level,
                delta=f"Review: {current_review_status}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.progress(
                min(max(risk_score, 0), 100) / 100.0,
                text=f"Risk severity meter: {risk_score}/100 ({risk_level})",
            )

            _render_risk_flags(risk.get("flags", []))

            vendor_hist = risk.get("vendor_history")
            if vendor_hist is not None:
                past_count = vendor_hist.get("past_count", 0)
                st.caption(
                    f"Vendor baseline — Past transactions: {past_count} | "
                    f"Avg: {_format_currency(vendor_hist.get('avg_amount'), currency)} | "
                    f"Max: {_format_currency(vendor_hist.get('max_amount'), currency)}"
                )
            else:
                st.caption("Vendor baseline — Not applicable for this document.")

            st.divider()
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button(
                    "Approve document",
                    type="primary",
                    icon=":material/check_circle:",
                    key=f"approve_{doc_id}",
                ):
                    _handle_review_action(doc_id, "Approved")
                    st.rerun()

                if st.button(
                    "Flag for audit",
                    type="secondary",
                    icon=":material/flag:",
                    key=f"flag_{doc_id}",
                ):
                    _handle_review_action(doc_id, "Flagged")
                    st.rerun()

                st.caption(f"Current audit status: {current_review_status}")

    _render_vendor_history_context(active_doc)

# Persistent SQLite Review Queue Table (F8: filters + detail drawer)
with st.container(border=True):
    st.subheader("Processed documents review queue", anchor=False)
    filter_col_risk, filter_col_status = st.columns(2, vertical_alignment="bottom")
    with filter_col_risk:
        risk_selection = st.segmented_control(
            "Filter by risk level",
            ["All", *RISK_LEVELS],
            default="All",
            key="queue_filter_risk",
        )
    with filter_col_status:
        status_selection = st.segmented_control(
            "Filter by review status",
            ["All", *REVIEW_STATUSES],
            default="All",
            key="queue_filter_status",
        )

    selected_risk = risk_selection if risk_selection in RISK_LEVELS else None
    selected_status = status_selection if status_selection in REVIEW_STATUSES else None

    queue_rows: list[dict[str, Any]] = []
    queue_error: str | None = None
    try:
        queue_rows = list_documents(
            risk_level=selected_risk,
            review_status=selected_status,
            limit=50,
        )
    except Exception:
        queue_error = "Unable to read the review queue from SQLite."

    if queue_error is not None:
        st.error(queue_error, title="Database error", icon=":material/error:")
    elif not queue_rows:
        if selected_risk is not None or selected_status is not None:
            st.info(
                "No processed documents match the selected risk level and review status filters.",
                title="No matching records",
                icon=":material/filter_alt_off:",
            )
        else:
            st.info(
                "No documents have been processed yet. Upload a document or load a quick-demo "
                "sample above to populate the queue.",
                title="Empty review queue",
                icon=":material/inbox:",
            )
    else:
        st.caption(
            f"Showing {len(queue_rows)} processed document(s). "
            "Click Inspect on any row to open its audit drawer."
        )
        queue_df = pd.DataFrame(queue_rows)
        queue_df["inspect_action"] = ":material/visibility: Inspect"
        queue_doc_ids = [str(r["document_id"]) for r in queue_rows]
        st.dataframe(
            queue_df,
            key="review_queue_table",
            hide_index=True,
            width="stretch",
            alt="Review queue of processed documents persisted in SQLite",
            column_config={
                "document_id": None,
                "filename": st.column_config.TextColumn("Filename"),
                "predicted_class": st.column_config.TextColumn("Class"),
                "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                "extracted_vendor_name": st.column_config.TextColumn("Vendor"),
                "extracted_doc_number": st.column_config.TextColumn("Document ID"),
                "extracted_total_amount": st.column_config.NumberColumn(
                    "Total Amount", format="%.2f"
                ),
                "risk_score": st.column_config.ProgressColumn(
                    "Risk Score", min_value=0, max_value=100
                ),
                "risk_level": st.column_config.TextColumn("Risk Level"),
                "review_status": st.column_config.TextColumn("Review Status"),
                "created_at": st.column_config.TextColumn("Processed At"),
                "inspect_action": st.column_config.ButtonColumn(
                    "Details",
                    type="tertiary",
                    on_click=_on_queue_inspect_click,
                    args=(queue_doc_ids,),
                    key="queue_inspect_click",
                ),
            },
        )

        drawer_doc_id = st.session_state.get("drawer_document_id")
        if drawer_doc_id:
            st.session_state["drawer_document_id"] = None
            _show_document_drawer(drawer_doc_id)
