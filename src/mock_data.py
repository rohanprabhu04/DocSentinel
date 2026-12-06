"""Mock API fixtures matching docs/API.md for parallel UI prototyping."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.config import build_error_response, build_success_response

MOCK_ANALYZE_RESPONSES: dict[str, dict[str, Any]] = {
    "normal_invoice": {
        "document_id": "2f1e8b40-1c4b-4b88-9d21-1010aa220001",
        "filename": "apex_invoice_1041.pdf",
        "file_type": "pdf",
        "page_count": 1,
        "extraction_source": "digital_pdf",
        "raw_text": (
            "INVOICE #INV-2026-1041\n"
            "Vendor: Apex Supplies Pvt Ltd\n"
            "Date: 2026-11-20\n"
            "Subtotal: INR 10,000.00\n"
            "Tax (18% GST): INR 1,800.00\n"
            "Total: INR 11,800.00"
        ),
        "classification": {
            "predicted_class": "Invoice",
            "confidence": 0.96,
            "low_confidence": False,
        },
        "extracted_fields": {
            "vendor_id": 3,
            "vendor_name": "Apex Supplies Pvt Ltd",
            "document_number": "INV-2026-1041",
            "date": "2026-11-20",
            "total_amount": 11800.0,
            "tax_amount": 1800.0,
            "currency": "INR",
        },
        "risk": {
            "score": 14,
            "level": "Low",
            "flags": [],
            "vendor_history": {
                "past_count": 12,
                "avg_amount": 11800.0,
                "max_amount": 15200.0,
            },
        },
        "review_status": "Pending",
        "created_at": "2026-12-06T16:20:00Z",
    },
    "outlier_invoice": {
        "document_id": "8c9f4c2e-3b1d-4d6f-9a21-6e2d18c4a101",
        "filename": "apex_invoice_1042.pdf",
        "file_type": "pdf",
        "page_count": 1,
        "extraction_source": "digital_pdf",
        "raw_text": (
            "INVOICE #INV-2026-1042\n"
            "Vendor: Apex Supplies Pvt Ltd\n"
            "Date: 2026-11-28\n"
            "Total: INR 48,500.00"
        ),
        "classification": {
            "predicted_class": "Invoice",
            "confidence": 0.94,
            "low_confidence": False,
        },
        "extracted_fields": {
            "vendor_id": 3,
            "vendor_name": "Apex Supplies Pvt Ltd",
            "document_number": "INV-2026-1042",
            "date": "2026-11-28",
            "total_amount": 48500.0,
            "tax_amount": 7398.31,
            "currency": "INR",
        },
        "risk": {
            "score": 82,
            "level": "High",
            "flags": [
                {
                    "flag_code": "AMOUNT_OUTLIER_IF",
                    "severity": "High",
                    "message": (
                        "Amount (48,500.00) is 4.1x above vendor historical average "
                        "(11,800.00) and flagged by Isolation Forest."
                    ),
                }
            ],
            "vendor_history": {
                "past_count": 12,
                "avg_amount": 11800.0,
                "max_amount": 15200.0,
            },
        },
        "review_status": "Pending",
        "created_at": "2026-12-06T16:30:10Z",
    },
    "duplicate_invoice": {
        "document_id": "5b7d2a19-8a3f-4e11-b811-9001cc330002",
        "filename": "apex_invoice_1042_reupload.png",
        "file_type": "png",
        "page_count": 1,
        "extraction_source": "ocr",
        "raw_text": (
            "INVOICE #INV-2026-1042\n"
            "Vendor: Apex Supplies Pvt Ltd\n"
            "Date: 2026-11-28\n"
            "Total: INR 48,500.00"
        ),
        "classification": {
            "predicted_class": "Invoice",
            "confidence": 0.91,
            "low_confidence": False,
        },
        "extracted_fields": {
            "vendor_id": 3,
            "vendor_name": "Apex Supplies Pvt Ltd",
            "document_number": "INV-2026-1042",
            "date": "2026-11-28",
            "total_amount": 48500.0,
            "tax_amount": 7398.31,
            "currency": "INR",
        },
        "risk": {
            "score": 95,
            "level": "High",
            "flags": [
                {
                    "flag_code": "DUPLICATE_DOC_ID",
                    "severity": "High",
                    "message": (
                        "Document number INV-2026-1042 already exists in history for "
                        "Apex Supplies Pvt Ltd."
                    ),
                },
                {
                    "flag_code": "AMOUNT_OUTLIER_IF",
                    "severity": "High",
                    "message": (
                        "Amount (48,500.00) exceeds vendor historical baseline "
                        "(avg 11,800.00)."
                    ),
                },
            ],
            "vendor_history": {
                "past_count": 12,
                "avg_amount": 11800.0,
                "max_amount": 15200.0,
            },
        },
        "review_status": "Pending",
        "created_at": "2026-12-06T16:32:45Z",
    },
}

MOCK_DOCUMENTS_QUEUE: list[dict[str, Any]] = [
    {
        "document_id": "8c9f4c2e-3b1d-4d6f-9a21-6e2d18c4a101",
        "filename": "apex_invoice_1042.pdf",
        "predicted_class": "Invoice",
        "confidence": 0.94,
        "extracted_vendor_name": "Apex Supplies Pvt Ltd",
        "extracted_doc_number": "INV-2026-1042",
        "extracted_total_amount": 48500.0,
        "risk_score": 82,
        "risk_level": "High",
        "review_status": "Pending",
        "created_at": "2026-12-06T16:30:10Z",
    },
    {
        "document_id": "19e7a04b-9e0a-4a55-b189-1219ab43c900",
        "filename": "metro_receipt_209.png",
        "predicted_class": "Receipt",
        "confidence": 0.89,
        "extracted_vendor_name": "Metro Office Mart",
        "extracted_doc_number": "RCP-209",
        "extracted_total_amount": 1450.0,
        "risk_score": 12,
        "risk_level": "Low",
        "review_status": "Approved",
        "created_at": "2026-12-06T16:22:04Z",
    },
]

MOCK_VENDOR_HISTORY: dict[str, Any] = {
    "vendor_id": 3,
    "vendor_name": "Apex Supplies Pvt Ltd",
    "summary": {
        "transaction_count": 12,
        "avg_amount": 11800.0,
        "min_amount": 8400.0,
        "max_amount": 15200.0,
    },
    "recent_transactions": [
        {
            "id": 24,
            "doc_number": "INV-2026-0988",
            "doc_type": "Invoice",
            "transaction_date": "2026-10-19",
            "total_amount": 12450.0,
            "is_seeded": True,
        },
        {
            "id": 23,
            "doc_number": "INV-2026-0940",
            "doc_type": "Invoice",
            "transaction_date": "2026-09-25",
            "total_amount": 10900.0,
            "is_seeded": True,
        },
    ],
}


def get_mock_analyze_result(scenario: str = "outlier_invoice") -> dict[str, Any]:
    """Return a mock analyze_document response envelope for UI testing."""
    payload = MOCK_ANALYZE_RESPONSES.get(scenario, MOCK_ANALYZE_RESPONSES["outlier_invoice"])
    return build_success_response(deepcopy(payload))


def get_mock_documents_list() -> dict[str, Any]:
    """Return a mock list_documents response envelope."""
    return build_success_response(
        {"count": len(MOCK_DOCUMENTS_QUEUE), "documents": deepcopy(MOCK_DOCUMENTS_QUEUE)}
    )


def get_mock_vendor_history() -> dict[str, Any]:
    """Return a mock get_vendor_history response envelope."""
    return build_success_response(deepcopy(MOCK_VENDOR_HISTORY))


def get_mock_health_check() -> dict[str, Any]:
    """Return a mock health_check response envelope."""
    return build_success_response(
        {
            "database_ready": True,
            "classifier_loaded": True,
            "anomaly_model_loaded": True,
            "ocr_ready": True,
            "seeded_vendors_count": 8,
        }
    )


def get_mock_error(code: str = "INVALID_FILE_TYPE") -> dict[str, Any]:
    """Return a mock error response envelope for testing UI error banners."""
    messages = {
        "INVALID_FILE_TYPE": "Unsupported file type '.txt'. Please upload a PDF, PNG, JPG, or JPEG file.",
        "FILE_TOO_LARGE": "File exceeds the 10 MB size limit.",
        "PAGE_LIMIT_EXCEEDED": "PDF exceeds the maximum limit of 5 pages.",
        "UNREADABLE_DOCUMENT": "Could not extract readable text from the document.",
    }
    return build_error_response(code, messages.get(code, "Unexpected validation error."))
