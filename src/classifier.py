"""ML 4-class document classification inference module for DocSentinel."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import (
    CLASSIFIER_MODEL_PATH,
    LOW_CONFIDENCE_THRESHOLD,
    UNCERTAIN_CLASS,
    DocSentinelError,
)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[Path, Any] = {}


def load_classifier(model_path: Path = CLASSIFIER_MODEL_PATH) -> Any:
    """Load and cache the trained TF-IDF document classifier pipeline."""
    resolved = Path(model_path).resolve()
    if resolved in _MODEL_CACHE:
        return _MODEL_CACHE[resolved]

    with _MODEL_LOCK:
        if resolved in _MODEL_CACHE:
            return _MODEL_CACHE[resolved]

        if not resolved.exists():
            raise DocSentinelError(
                "MODEL_NOT_READY",
                (
                    f"Document classifier artifact not found at '{resolved}'. "
                    "Run `python scripts/train_models.py` to generate it."
                ),
            )

        try:
            loaded = joblib.load(resolved)
        except Exception as exc:
            raise DocSentinelError(
                "MODEL_NOT_READY",
                f"Failed to load document classifier from '{resolved}': {exc}",
            ) from exc

        pipeline = (
            loaded["pipeline"]
            if isinstance(loaded, dict) and "pipeline" in loaded
            else loaded
        )
        if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "classes_"):
            raise DocSentinelError(
                "MODEL_NOT_READY",
                f"Loaded classifier artifact at '{resolved}' is invalid or missing predict_proba.",
            )

        _MODEL_CACHE[resolved] = pipeline
        return pipeline


def clear_classifier_cache() -> None:
    """Clear the in-memory classifier cache (useful in tests after retraining)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def is_classifier_ready(model_path: Path = CLASSIFIER_MODEL_PATH) -> bool:
    """Return True when the trained 4-class classifier loads without error."""
    try:
        load_classifier(model_path=model_path)
        return True
    except Exception:
        return False


def classify_document(
    text: str,
    model_path: Path = CLASSIFIER_MODEL_PATH,
) -> dict[str, Any]:
    """Predict document class, calibrated confidence, and low-confidence flag.

    When max class probability falls below `LOW_CONFIDENCE_THRESHOLD` (0.60),
    `predicted_class` is set to `"Uncertain"` while preserving `top_class` for
    reviewer context.
    """
    pipeline = load_classifier(model_path=model_path)
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "predicted_class": UNCERTAIN_CLASS,
            "top_class": None,
            "confidence": 0.0,
            "low_confidence": True,
            "probabilities": {},
        }

    probs = pipeline.predict_proba([cleaned])[0]
    classes = [str(cls) for cls in pipeline.classes_]
    best_idx = int(np.argmax(probs))
    top_class = classes[best_idx]
    confidence = round(float(probs[best_idx]), 4)
    low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD
    predicted_class = UNCERTAIN_CLASS if low_confidence else top_class

    return {
        "predicted_class": predicted_class,
        "top_class": top_class,
        "confidence": confidence,
        "low_confidence": low_confidence,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
    }
