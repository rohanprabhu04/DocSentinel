"""End-to-end document analysis service orchestrator for DocSentinel (Phase 1)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.classifier import classify_document, is_classifier_ready
from src.config import (
    ANOMALY_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    DB_PATH,
    SEEDED_HISTORY_CSV,
    DocSentinelError,
    build_error_response,
    build_success_response,
)
from src.database import (
    check_duplicates,
    ensure_database_ready,
    find_vendor_by_name,
    get_seeded_vendor_count,
    get_vendor_baseline_stats,
    save_document_result,
)
from src.extractor import extract_entities
from src.ingestion import validate_and_ingest
from src.ocr_engine import extract_document_text, is_ocr_ready
from src.risk_engine import assess_risk, is_anomaly_model_ready

logger = logging.getLogger(__name__)


def analyze_document(
    file_bytes: bytes,
    filename: str,
    *,
    db_path: Path = DB_PATH,
    classifier_model_path: Path = CLASSIFIER_MODEL_PATH,
    anomaly_model_path: Path = ANOMALY_MODEL_PATH,
) -> dict[str, Any]:
    """Run the full ingestion, OCR, classification, extraction, risk, and DB flow.

    Returns a standardized API envelope matching `docs/API.md`:
    `{"status": "success", "data": {...}}` or `{"status": "error", "error": {...}}`.
    """
    try:
        ingested = validate_and_ingest(file_bytes, filename)
        text_result = extract_document_text(ingested)
        normalized_text = text_result["normalized_text"]

        ensure_database_ready(db_path=db_path, csv_path=SEEDED_HISTORY_CSV)

        clf = classify_document(normalized_text, model_path=classifier_model_path)
        predicted_class = clf["predicted_class"]
        confidence = float(clf["confidence"])
        low_confidence = bool(clf["low_confidence"])

        fields = extract_entities(normalized_text, predicted_class)
        vendor_name = fields.get("vendor_name")
        existing_vendor = (
            find_vendor_by_name(vendor_name, db_path=db_path) if vendor_name else None
        )
        vendor_id = existing_vendor["id"] if existing_vendor is not None else None
        fields["vendor_id"] = vendor_id

        dup_check = check_duplicates(
            file_hash=ingested["file_hash"],
            vendor_id=vendor_id,
            doc_number=fields.get("document_number"),
            total_amount=fields.get("total_amount"),
            transaction_date=fields.get("date"),
            db_path=db_path,
        )
        vendor_stats = (
            get_vendor_baseline_stats(vendor_id, db_path=db_path)
            if vendor_id is not None
            else None
        )

        risk_result = assess_risk(
            predicted_class=predicted_class,
            classification_confidence=confidence,
            low_confidence=low_confidence,
            extracted_fields=fields,
            duplicate_check=dup_check,
            vendor_stats=vendor_stats,
            anomaly_model_path=anomaly_model_path,
        )

        saved = save_document_result(
            filename=ingested["filename"],
            file_hash=ingested["file_hash"],
            file_type=ingested["file_type"],
            file_size_bytes=ingested["file_size_bytes"],
            page_count=ingested["page_count"],
            extraction_source=text_result["extraction_source"],
            raw_text=normalized_text,
            predicted_class=predicted_class,
            classification_confidence=confidence,
            extracted_fields=fields,
            risk_score=risk_result["score"],
            risk_level=risk_result["level"],
            flags=risk_result["flags"],
            vendor_history_summary=risk_result["vendor_history"],
            db_path=db_path,
        )
        return build_success_response(saved)

    except DocSentinelError as exc:
        return exc.to_dict()
    except Exception:
        logger.exception("Unexpected pipeline failure while analyzing '%s'", filename)
        return build_error_response(
            "INTERNAL_ERROR",
            "An unexpected internal error occurred while analyzing the document.",
        )


def health_check(
    *,
    db_path: Path = DB_PATH,
    classifier_model_path: Path = CLASSIFIER_MODEL_PATH,
    anomaly_model_path: Path = ANOMALY_MODEL_PATH,
) -> dict[str, Any]:
    """Verify SQLite database, ML models, and RapidOCR readiness."""
    database_ready = False
    seeded_vendors_count = 0
    try:
        ensure_database_ready(db_path=db_path, csv_path=SEEDED_HISTORY_CSV)
        seeded_vendors_count = get_seeded_vendor_count(db_path=db_path)
        database_ready = True
    except Exception as exc:
        logger.warning("Health check database probe failed: %s", exc)

    return build_success_response(
        {
            "database_ready": database_ready,
            "classifier_loaded": is_classifier_ready(model_path=classifier_model_path),
            "anomaly_model_loaded": is_anomaly_model_ready(model_path=anomaly_model_path),
            "ocr_ready": is_ocr_ready(),
            "seeded_vendors_count": seeded_vendors_count,
        }
    )
