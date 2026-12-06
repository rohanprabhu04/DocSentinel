"""DocSentinel Phase 1 Streamlit Presentation Layer (Milestone 1 Mock Skeleton).

Pure UI layer wired to src/mock_data.py for parallel Milestone 1 prototyping.
Contains no OCR logic, ML inference, regex parsing, or raw SQL queries.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd
import streamlit as st

from src.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES, MAX_PDF_PAGES
from src.mock_data import (
    get_mock_analyze_result,
    get_mock_documents_list,
    get_mock_error,
    get_mock_health_check,
    get_mock_vendor_history,
)

SCENARIO_OPTIONS: dict[str, str] = {
    "Outlier invoice": "outlier_invoice",
    "Normal invoice": "normal_invoice",
    "Duplicate invoice": "duplicate_invoice",
    "Simulate error": "error",
}

ERROR_CODES: list[str] = [
    "INVALID_FILE_TYPE",
    "FILE_TOO_LARGE",
    "PAGE_LIMIT_EXCEEDED",
    "UNREADABLE_DOCUMENT",
]


def _init_session_state() -> None:
    """Initialize per-session mock state once."""
    if "mock_queue" not in st.session_state:
        st.session_state["mock_queue"] = get_mock_documents_list()["data"]["documents"]
    if "mock_reviews" not in st.session_state:
        st.session_state["mock_reviews"] = {}


def _format_currency(amount: float | None, currency: str) -> str:
    if amount is None:
        return "Not Detected"
    return f"{currency} {amount:,.2f}"


def _update_mock_review(doc_data: dict[str, Any], new_status: str) -> None:
    """Record a simulated Approve/Flag click in session state for Milestone 1."""
    doc_id = doc_data["document_id"]
    st.session_state["mock_reviews"][doc_id] = new_status

    queue: list[dict[str, Any]] = deepcopy(st.session_state["mock_queue"])
    matched = False
    for row in queue:
        if row["document_id"] == doc_id:
            row["review_status"] = new_status
            matched = True
            break

    if not matched:
        fields = doc_data["extracted_fields"]
        queue.insert(
            0,
            {
                "document_id": doc_id,
                "filename": doc_data["filename"],
                "predicted_class": doc_data["classification"]["predicted_class"],
                "confidence": doc_data["classification"]["confidence"],
                "extracted_vendor_name": fields.get("vendor_name"),
                "extracted_doc_number": fields.get("document_number"),
                "extracted_total_amount": fields.get("total_amount"),
                "risk_score": doc_data["risk"]["score"],
                "risk_level": doc_data["risk"]["level"],
                "review_status": new_status,
                "created_at": doc_data["created_at"],
            },
        )
    st.session_state["mock_queue"] = queue


st.set_page_config(
    page_title="DocSentinel — Document intelligence & risk review",
    page_icon=":material/verified_user:",
    layout="wide",
)

_init_session_state()
health = get_mock_health_check()["data"]

# Sidebar: Demo mode selector + system readiness summary
with st.sidebar:
    st.header("Workspace controls", anchor=False)
    st.caption("Milestone 1 UI skeleton backed by mock API payloads.")

    selected_label = st.segmented_control(
        "Demo payload scenario",
        options=list(SCENARIO_OPTIONS.keys()),
        default="Outlier invoice",
        key="demo_scenario_label",
    )
    if selected_label is None:
        selected_label = "Outlier invoice"

    selected_error_code = "INVALID_FILE_TYPE"
    if SCENARIO_OPTIONS[selected_label] == "error":
        selected_error_code = st.selectbox(
            "Simulated error code",
            options=ERROR_CODES,
            key="simulated_error_code",
        )

    st.divider()
    st.subheader("System readiness (mock)", anchor=False)
    st.table(
        {
            ":material/database: SQLite database": "Ready" if health["database_ready"] else "Offline",
            ":material/category: 4-class classifier": "Loaded" if health["classifier_loaded"] else "Missing",
            ":material/analytics: Isolation Forest": "Loaded" if health["anomaly_model_loaded"] else "Missing",
            ":material/document_scanner: OCR engine": "Ready" if health["ocr_ready"] else "Offline",
            ":material/store: Seeded vendors": str(health["seeded_vendors_count"]),
        },
        border="horizontal",
        width="stretch",
        alt="Mock system readiness status summary",
    )

# Main Header
st.title("DocSentinel", anchor=False)
st.caption(
    "Automated enterprise document classification, financial extraction, and explainable risk review."
)

# Upload Panel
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

# Handle simulated error or zero-byte upload
if SCENARIO_OPTIONS[selected_label] == "error":
    err_payload = get_mock_error(selected_error_code)["error"]
    st.error(
        f"{err_payload['message']} (HTTP {err_payload['http_status']})",
        title=f"Validation error: {err_payload['code']}",
        icon=":material/error:",
    )
elif uploaded_file is not None and uploaded_file.size == 0:
    err_payload = get_mock_error("FILE_TOO_LARGE")["error"]
    st.error(
        "Uploaded file is 0 bytes. Please select a non-empty PDF or image.",
        title=f"Validation error: {err_payload['code']}",
        icon=":material/error:",
    )
else:
    scenario_key = SCENARIO_OPTIONS[selected_label]
    analysis = deepcopy(get_mock_analyze_result(scenario_key)["data"])
    doc_id = analysis["document_id"]
    current_review_status = st.session_state["mock_reviews"].get(
        doc_id, analysis["review_status"]
    )
    classification = analysis["classification"]
    fields = analysis["extracted_fields"]
    risk = analysis["risk"]

    # Two-Column Inspection View
    left_col, right_col = st.columns([1.0, 1.25], gap="medium")

    with left_col:
        with st.container(border=True):
            st.subheader("Document preview", anchor=False)
            display_filename = uploaded_file.name if uploaded_file is not None else analysis["filename"]
            st.caption(
                f"File: {display_filename} | Type: {analysis['file_type'].upper()} | "
                f"Pages: {analysis['page_count']} | Source: {analysis['extraction_source']}"
            )

            if uploaded_file is not None:
                ext = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else ""
                if ext in {"png", "jpg", "jpeg"}:
                    st.image(
                        uploaded_file.getvalue(),
                        width="stretch",
                        alt=f"Uploaded document image preview for {uploaded_file.name}",
                    )
                else:
                    st.info(
                        "PDF page rendering connects to the live PyMuPDF pipeline in Milestone 5. "
                        "Showing mock extracted text below.",
                        title="Milestone 1 mock preview",
                        icon=":material/picture_as_pdf:",
                    )
            else:
                st.info(
                    "Showing mock preview payload. Upload an image or choose another scenario in the sidebar.",
                    icon=":material/visibility:",
                )

            st.markdown("**Extracted text preview**")
            st.code(analysis["raw_text"], language="text")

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
                        st.error(flag["message"], title=flag["flag_code"], icon=":material/gpp_bad:")
                    elif sev == "Medium":
                        st.warning(flag["message"], title=flag["flag_code"], icon=":material/warning:")
                    else:
                        st.info(flag["message"], title=flag["flag_code"], icon=":material/info:")

            vendor_hist = risk.get("vendor_history") or get_mock_vendor_history()["data"]["summary"]
            past_count = vendor_hist.get("past_count", vendor_hist.get("transaction_count", 0))
            st.caption(
                f"Vendor baseline — Past transactions: {past_count} | "
                f"Avg: {_format_currency(vendor_hist.get('avg_amount'), currency)} | "
                f"Max: {_format_currency(vendor_hist.get('max_amount'), currency)}"
            )

            st.divider()
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button(
                    "Approve document",
                    type="primary",
                    icon=":material/check_circle:",
                    key=f"approve_{doc_id}",
                ):
                    _update_mock_review(analysis, "Approved")
                    st.rerun()

                if st.button(
                    "Flag for audit",
                    type="secondary",
                    icon=":material/flag:",
                    key=f"flag_{doc_id}",
                ):
                    _update_mock_review(analysis, "Flagged")
                    st.rerun()

                st.caption(f"Current audit status: {current_review_status}")

# Review Queue Table
with st.container(border=True):
    st.subheader("Processed documents review queue", anchor=False)
    queue_df = pd.DataFrame(st.session_state["mock_queue"])
    st.dataframe(
        queue_df,
        hide_index=True,
        width="stretch",
        alt="Review queue of processed documents with classification, amount, risk score, and review status",
        column_config={
            "document_id": None,
            "filename": st.column_config.TextColumn("Filename"),
            "predicted_class": st.column_config.TextColumn("Class"),
            "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            "extracted_vendor_name": st.column_config.TextColumn("Vendor"),
            "extracted_doc_number": st.column_config.TextColumn("Document ID"),
            "extracted_total_amount": st.column_config.NumberColumn("Total Amount", format="%.2f"),
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100),
            "risk_level": st.column_config.TextColumn("Risk Level"),
            "review_status": st.column_config.TextColumn("Review Status"),
            "created_at": st.column_config.TextColumn("Processed At"),
        },
    )
