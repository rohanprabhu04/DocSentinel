"""Centralized configuration constants and shared utilities for DocSentinel."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Project Paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLES_DIR: Path = DATA_DIR / "samples"
DB_PATH: Path = DATA_DIR / "docsentinel.db"

SEEDED_HISTORY_CSV: Path = PROCESSED_DATA_DIR / "seeded_vendor_history.csv"
DOCUMENTS_DATASET_CSV: Path = PROCESSED_DATA_DIR / "documents_dataset.csv"

MODELS_DIR: Path = BASE_DIR / "models"
CLASSIFIER_MODEL_PATH: Path = MODELS_DIR / "doc_classifier.joblib"
ANOMALY_MODEL_PATH: Path = MODELS_DIR / "anomaly_model.joblib"

# Upload & Ingestion Constraints
ALLOWED_EXTENSIONS: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg")
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES: int = 5
MIN_OCR_TEXT_CHARS: int = 20

# Query Pagination Limits
DEFAULT_LIST_LIMIT: int = 50
MAX_LIST_LIMIT: int = 200

# Built-in Demo Sample Catalog (F10)
DEMO_SAMPLES: tuple[dict[str, str], ...] = (
    {
        "filename": "sample_01_normal_invoice.pdf",
        "label": "Normal invoice (PDF)",
        "description": "Apex Supplies INV-2026-1041 (INR 11,800) within historical baseline — Low risk.",
        "icon": ":material/description:",
    },
    {
        "filename": "sample_02_duplicate_invoice.png",
        "label": "Duplicate invoice (PNG)",
        "description": "Scanned image matching seeded Apex Supplies INV-2026-0988 — High risk duplicate.",
        "icon": ":material/content_copy:",
    },
    {
        "filename": "sample_03_outlier_invoice.pdf",
        "label": "Outlier invoice (PDF)",
        "description": "Apex Supplies INV-2026-1042 (INR 48,500, ~4.1x avg) — High risk IF outlier.",
        "icon": ":material/trending_up:",
    },
    {
        "filename": "sample_04_receipt.png",
        "label": "Payment receipt (PNG)",
        "description": "Scanned receipt from Metro Office Mart (INR 1,450) — OCR + Receipt class.",
        "icon": ":material/receipt_long:",
    },
    {
        "filename": "sample_05_contract.pdf",
        "label": "Legal contract (PDF)",
        "description": "2-page vendor service agreement — non-financial Contract classification.",
        "icon": ":material/gavel:",
    },
    {
        "filename": "sample_06_bank_statement.pdf",
        "label": "Bank statement (PDF)",
        "description": "Monthly corporate account ledger — Bank Statement classification.",
        "icon": ":material/account_balance:",
    },
)

# Canonical Labels & Thresholds (Exact casing required per docs/ARCHITECTURE.md)
DOCUMENT_CLASSES: tuple[str, ...] = (
    "Invoice",
    "Receipt",
    "Contract",
    "Bank Statement",
)
FINANCIAL_DOC_CLASSES: tuple[str, ...] = ("Invoice", "Receipt")
UNCERTAIN_CLASS: str = "Uncertain"
LOW_CONFIDENCE_THRESHOLD: float = 0.60

RISK_LEVELS: tuple[str, ...] = ("Low", "Medium", "High")
RISK_MEDIUM_THRESHOLD: int = 35
RISK_HIGH_THRESHOLD: int = 70

REVIEW_STATUSES: tuple[str, ...] = ("Pending", "Approved", "Flagged")
ALLOWED_REVIEW_UPDATES: tuple[str, ...] = ("Approved", "Flagged")

EXTRACTION_SOURCES: tuple[str, ...] = ("digital_pdf", "ocr", "hybrid")
DEFAULT_CURRENCY: str = "INR"

# Canonical API Error Codes -> HTTP Status Codes (per docs/API.md)
ERROR_HTTP_STATUS: dict[str, int] = {
    "INVALID_FILE_TYPE": 400,
    "FILE_TOO_LARGE": 400,
    "PAGE_LIMIT_EXCEEDED": 400,
    "INVALID_REVIEW_STATUS": 400,
    "NOT_FOUND": 404,
    "UNREADABLE_DOCUMENT": 422,
    "MODEL_NOT_READY": 500,
    "INTERNAL_ERROR": 500,
}


class DocSentinelError(Exception):
    """Structured domain exception mapped to API error contracts."""

    def __init__(self, code: str, message: str, http_status: int | None = None) -> None:
        self.code = code
        self.message = message
        self.http_status = http_status or ERROR_HTTP_STATUS.get(code, 500)
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        """Return a standardized error response dictionary."""
        return build_error_response(self.code, self.message, self.http_status)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with trailing 'Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_vendor_name(name: str) -> str:
    """Normalize a vendor name for consistent matching across formatting variants."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def sanitize_filename(filename: str) -> str:
    """Strip directory paths and unsafe characters from an uploaded filename."""
    base_name = Path(filename).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base_name).strip("._")
    return sanitized or "uploaded_document"


def score_to_risk_level(score: int) -> str:
    """Map a 0-100 numeric risk score to a canonical risk level."""
    if score >= RISK_HIGH_THRESHOLD:
        return "High"
    if score >= RISK_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def build_success_response(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap payload data in the standard API success envelope."""
    return {"status": "success", "data": data}


def build_error_response(
    code: str, message: str, http_status: int | None = None
) -> dict[str, Any]:
    """Create a standard API error envelope matching docs/API.md."""
    resolved_status = http_status or ERROR_HTTP_STATUS.get(code, 500)
    return {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
            "http_status": resolved_status,
        },
    }
