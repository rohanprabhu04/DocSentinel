"""Hybrid ML anomaly detection and deterministic duplicate risk engine."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    ANOMALY_MODEL_PATH,
    DEFAULT_CURRENCY,
    FINANCIAL_DOC_CLASSES,
    UNCERTAIN_CLASS,
    DocSentinelError,
    score_to_risk_level,
)

_ANOMALY_LOCK = threading.Lock()
_ANOMALY_CACHE: dict[Path, dict[str, Any]] = {}


def build_vendor_anomaly_features(
    amount: float,
    vendor_mean: float,
    vendor_std: float,
    vendor_max: float,
) -> list[float]:
    """Build the 4 numeric features shared by Isolation Forest training and inference."""
    amt = max(float(amount), 0.0)
    safe_mean = max(float(vendor_mean), 1.0)
    safe_std = max(float(vendor_std), safe_mean * 0.05, 1.0)
    safe_max = max(float(vendor_max), safe_mean, 1.0)
    return [
        math.log1p(amt),
        amt / safe_mean,
        abs(amt - safe_mean) / safe_std,
        amt / safe_max,
    ]


def build_global_anomaly_features(amount: float, global_median: float) -> list[float]:
    """Build the 2 cold-start global features used when a vendor has no prior history."""
    amt = max(float(amount), 0.0)
    safe_median = max(float(global_median), 1.0)
    return [
        math.log1p(amt),
        amt / safe_median,
    ]


def load_anomaly_model(model_path: Path = ANOMALY_MODEL_PATH) -> dict[str, Any]:
    """Load and cache the trained Isolation Forest anomaly model bundle."""
    resolved = Path(model_path).resolve()
    if resolved in _ANOMALY_CACHE:
        return _ANOMALY_CACHE[resolved]

    with _ANOMALY_LOCK:
        if resolved in _ANOMALY_CACHE:
            return _ANOMALY_CACHE[resolved]

        if not resolved.exists():
            raise DocSentinelError(
                "MODEL_NOT_READY",
                (
                    f"Anomaly model artifact not found at '{resolved}'. "
                    "Run `python scripts/train_models.py` to generate it."
                ),
            )

        try:
            loaded = joblib.load(resolved)
        except Exception as exc:
            raise DocSentinelError(
                "MODEL_NOT_READY",
                f"Failed to load anomaly model from '{resolved}': {exc}",
            ) from exc

        required_keys = {
            "vendor_scaler",
            "vendor_model",
            "global_scaler",
            "global_model",
            "global_median",
        }
        if not isinstance(loaded, dict) or not required_keys.issubset(loaded.keys()):
            raise DocSentinelError(
                "MODEL_NOT_READY",
                f"Loaded anomaly artifact at '{resolved}' is invalid or missing components.",
            )

        _ANOMALY_CACHE[resolved] = loaded
        return loaded


def clear_anomaly_model_cache() -> None:
    """Clear the cached Isolation Forest artifact (useful in tests after retraining)."""
    with _ANOMALY_LOCK:
        _ANOMALY_CACHE.clear()


def is_anomaly_model_ready(model_path: Path = ANOMALY_MODEL_PATH) -> bool:
    """Return True when the Isolation Forest anomaly bundle loads cleanly."""
    try:
        load_anomaly_model(model_path=model_path)
        return True
    except Exception:
        return False


def _score_vendor_anomaly(
    amount: float,
    currency: str,
    vendor_stats: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[int, dict[str, str] | None]:
    """Evaluate a financial amount against known vendor history using Isolation Forest."""
    avg_amount = float(vendor_stats["avg_amount"])
    std_amount = float(vendor_stats["std_amount"])
    max_amount = float(vendor_stats["max_amount"])

    features = np.asarray(
        [build_vendor_anomaly_features(amount, avg_amount, std_amount, max_amount)],
        dtype=float,
    )
    scaled = bundle["vendor_scaler"].transform(features)
    pred = int(bundle["vendor_model"].predict(scaled)[0])
    decision_score = float(bundle["vendor_model"].decision_function(scaled)[0])

    safe_avg = max(avg_amount, 1.0)
    ratio = float(amount) / safe_avg

    if pred == -1 or decision_score < 0.0:
        intensity = min(1.0, max(0.0, (-decision_score) / 0.18))
        is_extreme = ratio >= 2.5 or ratio <= 0.25 or decision_score <= -0.16
        severity = "High" if is_extreme else "Medium"
        points = int(round((70 + 20 * intensity) if is_extreme else (40 + 25 * intensity)))
        direction = "above" if amount >= avg_amount else "below"
        flag = {
            "flag_code": "AMOUNT_OUTLIER_IF",
            "severity": severity,
            "message": (
                f"Amount ({currency} {amount:,.2f}) is {ratio:.1f}x {direction} vendor historical "
                f"average ({currency} {avg_amount:,.2f}) and flagged by Isolation Forest."
            ),
        }
        return points, flag

    # Normal inlier transaction within vendor baseline -> mild Low-band score.
    baseline_points = max(5, min(20, int(round(5 + abs(ratio - 1.0) * 25))))
    return baseline_points, None


def _score_global_cold_start(
    amount: float,
    currency: str,
    bundle: dict[str, Any],
) -> tuple[int, dict[str, str] | None]:
    """Evaluate an unseen vendor's amount using the global Isolation Forest fallback."""
    global_median = float(bundle["global_median"])
    features = np.asarray(
        [build_global_anomaly_features(amount, global_median)],
        dtype=float,
    )
    scaled = bundle["global_scaler"].transform(features)
    pred = int(bundle["global_model"].predict(scaled)[0])
    decision_score = float(bundle["global_model"].decision_function(scaled)[0])

    if pred == -1 and decision_score < -0.05:
        intensity = min(1.0, max(0.0, (-decision_score) / 0.20))
        is_extreme = decision_score <= -0.12
        severity = "High" if is_extreme else "Medium"
        points = int(round((55 + 20 * intensity) if is_extreme else (30 + 20 * intensity)))
        flag = {
            "flag_code": "AMOUNT_OUTLIER_IF",
            "severity": severity,
            "message": (
                f"Amount ({currency} {amount:,.2f}) is anomalous against the global transaction "
                "distribution (flagged by Isolation Forest)."
            ),
        }
        return points, flag
    return 10, None


def assess_risk(
    *,
    predicted_class: str,
    classification_confidence: float,
    low_confidence: bool,
    extracted_fields: dict[str, Any],
    duplicate_check: dict[str, Any],
    vendor_stats: dict[str, Any] | None,
    anomaly_model_path: Path = ANOMALY_MODEL_PATH,
) -> dict[str, Any]:
    """Compute explainable 0-100 risk score, band, flags, and vendor baseline summary."""
    flags: list[dict[str, str]] = []
    score = 0

    vendor_name = extracted_fields.get("vendor_name")
    doc_number = extracted_fields.get("document_number")
    doc_date = extracted_fields.get("date")
    total_amount = extracted_fields.get("total_amount")
    currency = extracted_fields.get("currency") or DEFAULT_CURRENCY

    # 1. Deterministic duplicate checks
    if duplicate_check.get("has_exact_file_duplicate"):
        matches = duplicate_check.get("exact_file_matches") or []
        prev_name = (
            matches[0].get("filename", "previous upload") if matches else "previous upload"
        )
        score += 75
        flags.append(
            {
                "flag_code": "EXACT_FILE_DUPLICATE",
                "severity": "High",
                "message": (
                    f"Exact file bytes (SHA-256) already processed under '{prev_name}'."
                ),
            }
        )

    if duplicate_check.get("has_doc_number_duplicate"):
        score += 70
        flags.append(
            {
                "flag_code": "DUPLICATE_DOC_ID",
                "severity": "High",
                "message": (
                    f"Document number '{doc_number}' already exists in history for "
                    f"'{vendor_name or 'this vendor'}'."
                ),
            }
        )

    if duplicate_check.get("has_vendor_amount_date_duplicate"):
        score += 70
        flags.append(
            {
                "flag_code": "DUPLICATE_VENDOR_AMOUNT_DATE",
                "severity": "High",
                "message": (
                    f"Matching Vendor ({vendor_name}), Amount "
                    f"({currency} {float(total_amount):,.2f}), "
                    f"and Date ({doc_date}) already exist in historical transactions."
                ),
            }
        )

    # 2. Low classifier confidence warning
    if low_confidence or predicted_class == UNCERTAIN_CLASS:
        score += 35
        flags.append(
            {
                "flag_code": "LOW_CLASSIFICATION_CONFIDENCE",
                "severity": "Medium",
                "message": (
                    f"Document classification confidence ({classification_confidence * 100:.1f}%) "
                    "is below the 60% threshold; manual verification advised."
                ),
            }
        )

    # 3. Financial document checks (Invoices & Receipts)
    vendor_history_summary: dict[str, Any] | None = None
    if predicted_class in FINANCIAL_DOC_CLASSES:
        bundle = load_anomaly_model(model_path=anomaly_model_path)

        missing_fields: list[str] = []
        if not vendor_name:
            missing_fields.append("Vendor Name")
            score += 20
        if total_amount is None:
            missing_fields.append("Total Amount")
            score += 20
        if not doc_number:
            missing_fields.append("Document ID")
            score += 8
        if not doc_date:
            missing_fields.append("Date")
            score += 8

        if missing_fields:
            critical_missing = not vendor_name or total_amount is None
            flags.append(
                {
                    "flag_code": "MISSING_KEY_FIELDS",
                    "severity": "Medium" if critical_missing else "Low",
                    "message": (
                        "Could not extract required financial fields: "
                        f"{', '.join(missing_fields)}."
                    ),
                }
            )

        if vendor_stats is not None and int(vendor_stats.get("past_count", 0)) > 0:
            vendor_history_summary = {
                "past_count": int(vendor_stats["past_count"]),
                "avg_amount": float(vendor_stats["avg_amount"]),
                "max_amount": float(vendor_stats["max_amount"]),
            }
            if total_amount is not None:
                if_points, if_flag = _score_vendor_anomaly(
                    float(total_amount), currency, vendor_stats, bundle
                )
                score += if_points
                if if_flag is not None:
                    flags.append(if_flag)
        else:
            if vendor_name:
                vendor_history_summary = {
                    "past_count": 0,
                    "avg_amount": 0.0,
                    "max_amount": 0.0,
                }
                score += 12
                flags.append(
                    {
                        "flag_code": "NEW_VENDOR_NO_HISTORY",
                        "severity": "Low",
                        "message": (
                            f"No prior historical baseline found for vendor '{vendor_name}'; "
                            "vendor-specific ratio comparison skipped."
                        ),
                    }
                )
            if total_amount is not None:
                global_points, global_flag = _score_global_cold_start(
                    float(total_amount), currency, bundle
                )
                score += global_points
                if global_flag is not None:
                    flags.append(global_flag)
    else:
        # Non-financial document (Contract, Bank Statement, Uncertain)
        if score == 0:
            score = 8

    bounded_score = max(0, min(100, int(score)))
    risk_level = score_to_risk_level(bounded_score)

    # Guarantee NFR-5 explainability: every Medium/High score has at least one flag.
    if risk_level in {"Medium", "High"} and not flags:
        flags.append(
            {
                "flag_code": "ELEVATED_RISK_SCORE",
                "severity": risk_level,
                "message": "Document accumulated an elevated composite risk score.",
            }
        )

    return {
        "score": bounded_score,
        "level": risk_level,
        "flags": flags,
        "vendor_history": vendor_history_summary,
    }
