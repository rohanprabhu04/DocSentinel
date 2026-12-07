"""DocSentinel Phase 1 Streamlit Presentation Layer.

Connects the interactive review dashboard to `src/pipeline.py`, `src/database.py`,
and `src/ingestion.render_preview_pages()`. Contains no OCR logic, ML inference,
regex parsing, or raw SQL queries.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
    DocSentinelError,
)
from src.database import (
    ensure_database_ready,
    get_document,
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


def _format_currency(amount: float | None, currency: str) -> str:
    if amount is None:
        return "Not Detected"
    return f"{currency} {amount:,.2f}"


def _handle_review_action(doc_id: str, new_status: str) -> None:
    """Persist an Approve or Flag audit decision in SQLite."""
    try:
        update_review_status(doc_id, new_status)
        st.session_state["active_error"] = None
    except DocSentinelError as exc:
        st.session_state["active_error"] = exc.to_dict()["error"]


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
    st.subheader("Review workflow", anchor=False)
    st.caption(
        "1. Upload one PDF (up to 5 pages) or image (PNG/JPG/JPEG, max 10 MB).\n"
        "2. Inspect predicted class, extracted fields, and risk explanation flags.\n"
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
        file_bytes = uploaded_file.getvalue()
        with st.spinner(
            "Running OCR/text extraction, ML classification, and risk scoring..."
        ):
            t0 = time.perf_counter()
            result = analyze_document(file_bytes, uploaded_file.name)
            elapsed = time.perf_counter() - t0

        st.session_state["last_elapsed_seconds"] = elapsed
        if result["status"] == "success":
            st.session_state["active_document_id"] = result["data"]["document_id"]
            st.session_state["active_error"] = None
            try:
                st.session_state["active_previews"] = render_preview_pages(
                    file_bytes, uploaded_file.name
                )
            except DocSentinelError:
                st.session_state["active_previews"] = []
        else:
            st.session_state["active_error"] = result["error"]
            st.session_state["active_document_id"] = None
            st.session_state["active_previews"] = []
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
            st.table(
                {
                    "Vendor / merchant": fields.get("vendor_name") or "Not Detected",
                    "Document / invoice ID": fields.get("document_number") or "Not Detected",
                    "Document date": fields.get("date") or "Not Detected",
                    "Total amount": _format_currency(fields.get("total_amount"), currency),
                    "Tax amount": _format_currency(fields.get("tax_amount"), currency),
                    "Currency": currency,
                },
                border="horizontal",
                width="stretch",
                alt="Extracted financial entities for the active document",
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

            flags = risk.get("flags", [])
            if not flags:
                st.success(
                    "No duplicate records or statistical amount anomalies detected.",
                    title="Low risk verification",
                    icon=":material/check_circle:",
                )
            else:
                for flag in flags:
                    sev = flag["severity"]
                    if sev == "High":
                        st.error(
                            flag["message"],
                            title=flag["flag_code"],
                            icon=":material/gpp_bad:",
                        )
                    elif sev == "Medium":
                        st.warning(
                            flag["message"],
                            title=flag["flag_code"],
                            icon=":material/warning:",
                        )
                    else:
                        st.info(
                            flag["message"],
                            title=flag["flag_code"],
                            icon=":material/info:",
                        )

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

# Persistent SQLite Review Queue Table
with st.container(border=True):
    st.subheader("Processed documents review queue", anchor=False)
    queue_rows: list[dict[str, Any]] = []
    queue_error: str | None = None
    try:
        queue_rows = list_documents(limit=50)
    except Exception:
        queue_error = "Unable to read the review queue from SQLite."

    if queue_error is not None:
        st.error(queue_error, title="Database error", icon=":material/error:")
    elif not queue_rows:
        st.info(
            "No documents have been processed yet. Upload a document above to populate the queue.",
            title="Empty review queue",
            icon=":material/inbox:",
        )
    else:
        queue_df = pd.DataFrame(queue_rows)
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
            },
        )
