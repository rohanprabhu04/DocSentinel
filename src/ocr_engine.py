"""Pure-Python OCR and text normalization engine powered by RapidOCR."""

from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np
from rapidocr import RapidOCR

from src.config import MIN_OCR_TEXT_CHARS, DocSentinelError

_OCR_LOCK = threading.Lock()
_OCR_INSTANCE: RapidOCR | None = None


def get_ocr_engine() -> RapidOCR:
    """Return a cached RapidOCR engine instance initialized for CPU inference."""
    global _OCR_INSTANCE
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE

    with _OCR_LOCK:
        if _OCR_INSTANCE is None:
            try:
                _OCR_INSTANCE = RapidOCR()
            except Exception as exc:
                raise DocSentinelError(
                    "INTERNAL_ERROR",
                    f"Failed to initialize RapidOCR engine: {exc}",
                ) from exc
    return _OCR_INSTANCE


def is_ocr_ready() -> bool:
    """Return True when RapidOCR can be initialized cleanly."""
    try:
        return get_ocr_engine() is not None
    except Exception:
        return False


def normalize_text(raw_text: str) -> str:
    """Normalize whitespace and blank lines while preserving line structure."""
    if not raw_text:
        return ""
    unified = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in unified.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines))
    return collapsed.strip()


def run_ocr_on_image(
    image: np.ndarray,
    ocr_engine: RapidOCR | None = None,
) -> str:
    """Run RapidOCR on a single preprocessed image array and return joined text lines."""
    engine = ocr_engine or get_ocr_engine()
    try:
        result = engine(image)
    except Exception as exc:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            f"OCR inference failed on document image: {exc}",
        ) from exc

    if result is None:
        return ""

    txts = getattr(result, "txts", None)
    if txts:
        return "\n".join(str(line).strip() for line in txts if str(line).strip())

    # Fallback if an older/custom RapidOCR result returns list of tuples.
    if isinstance(result, (list, tuple)) and result:
        first = result[0]
        if isinstance(first, (list, tuple)):
            lines = [str(item[1]).strip() for item in first if len(item) >= 2 and str(item[1]).strip()]
            return "\n".join(lines)
    return ""


def _validate_readable_text(text: str) -> None:
    """Enforce minimum readable character threshold to reject blank/noisy scans."""
    non_ws = re.sub(r"\s+", "", text)
    alnum = re.sub(r"[^A-Za-z0-9]", "", text)
    if len(non_ws) < MIN_OCR_TEXT_CHARS or len(alnum) < 5:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            (
                f"Document text could not be read reliably "
                f"(extracted {len(non_ws)} characters; minimum required is {MIN_OCR_TEXT_CHARS})."
            ),
        )


def extract_document_text(
    ingested: dict[str, Any],
    ocr_engine: RapidOCR | None = None,
) -> dict[str, Any]:
    """Extract and normalize text from an ingested PDF or image payload."""
    pages = ingested.get("pages") or []
    if not pages:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            "No processable pages were found in the uploaded document.",
        )

    engine = ocr_engine
    page_texts: list[str] = []
    for page in pages:
        if page.get("needs_ocr"):
            if engine is None:
                engine = get_ocr_engine()
            ocr_img = page.get("ocr_image")
            if ocr_img is None:
                page_texts.append("")
            else:
                page_texts.append(run_ocr_on_image(ocr_img, ocr_engine=engine))
        else:
            page_texts.append((page.get("digital_text") or "").strip())

    combined_raw = "\n\n".join(p for p in page_texts if p.strip())
    normalized = normalize_text(combined_raw)
    _validate_readable_text(normalized)

    return {
        "raw_text": combined_raw,
        "normalized_text": normalized,
        "extraction_source": ingested["extraction_source"],
        "page_texts": page_texts,
    }
