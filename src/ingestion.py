"""Document ingestion, validation, PDF rendering, and image preprocessing.

Supports PDF, PNG, JPG, and JPEG inputs up to 10 MB and 5 PDF pages. Extracts
embedded digital PDF text where available, renders page previews, and prepares
preprocessed OpenCV images for RapidOCR on scanned PDFs and image uploads.
"""

from __future__ import annotations

import hashlib
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from src.config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
    MIN_OCR_TEXT_CHARS,
    DocSentinelError,
    sanitize_filename,
)

PREVIEW_DPI = 144
OCR_RENDER_DPI = 200
MAX_PREVIEW_IMAGE_DIM = 1600
MAX_OCR_IMAGE_DIM = 2400
MAX_OCR_IMAGE_WIDTH = 1800
MIN_OCR_IMAGE_WIDTH = 900
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


def _validate_extension_and_size(file_bytes: bytes, filename: str) -> tuple[str, str]:
    """Validate uploaded extension and byte size limits."""
    safe_name = sanitize_filename(filename)
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(f".{e}" for e in ALLOWED_EXTENSIONS)
        raise DocSentinelError(
            "INVALID_FILE_TYPE",
            f"Unsupported file type '.{ext or 'unknown'}'. Please upload {allowed_str}.",
        )

    byte_len = len(file_bytes)
    if byte_len == 0:
        raise DocSentinelError(
            "FILE_TOO_LARGE",
            "Uploaded file is empty (0 bytes). Please upload a valid non-empty document.",
        )
    if byte_len > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise DocSentinelError(
            "FILE_TOO_LARGE",
            f"File size ({byte_len / (1024 * 1024):.2f} MB) exceeds the {max_mb} MB limit.",
        )
    return safe_name, ext


def _validate_magic_header(file_bytes: bytes, ext: str) -> None:
    """Verify binary file signature matches the declared extension."""
    if ext == "pdf":
        if not file_bytes[:1024].lstrip().startswith(b"%PDF-"):
            raise DocSentinelError(
                "INVALID_FILE_TYPE",
                "File extension is .pdf, but content does not have a valid PDF header.",
            )
    elif ext == "png":
        if not file_bytes.startswith(PNG_MAGIC):
            raise DocSentinelError(
                "INVALID_FILE_TYPE",
                "File extension is .png, but content does not have a valid PNG header.",
            )
    elif ext in {"jpg", "jpeg"}:
        if not file_bytes.startswith(JPEG_MAGIC):
            raise DocSentinelError(
                "INVALID_FILE_TYPE",
                f"File extension is .{ext}, but content does not have a valid JPEG header.",
            )


def _has_meaningful_digital_text(text: str) -> bool:
    """Return True if embedded PDF text contains enough non-whitespace characters."""
    compact = re.sub(r"\s+", "", text)
    return len(compact) >= MIN_OCR_TEXT_CHARS


def _deskew_gray_image(gray: np.ndarray) -> np.ndarray:
    """Correct small scan tilt angles (0.5 to 15 degrees) using foreground geometry."""
    # Invert via Otsu threshold so text strokes become white foreground pixels.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) < 100:
        return gray

    rect = cv2.minAreaRect(coords)
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    # Only deskew realistic small scan rotations; avoid rotating upright sparse pages.
    if abs(angle) < 0.5 or abs(angle) > 15.0:
        return gray

    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def preprocess_image_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    """Clean and normalize an image array for CPU-efficient RapidOCR inference."""
    if image_bgr.ndim == 2:
        gray = image_bgr
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    if w > MAX_OCR_IMAGE_WIDTH:
        scale = MAX_OCR_IMAGE_WIDTH / float(w)
        gray = cv2.resize(
            gray,
            (MAX_OCR_IMAGE_WIDTH, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    elif 0 < w < MIN_OCR_IMAGE_WIDTH:
        scale = MIN_OCR_IMAGE_WIDTH / float(w)
        gray = cv2.resize(
            gray,
            (MIN_OCR_IMAGE_WIDTH, max(1, int(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

    # Edge-preserving smoothing removes scan grain without breaking thin font strokes.
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)

    # Local contrast enhancement helps faded receipts and uneven scan lighting.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    deskewed = _deskew_gray_image(enhanced)

    # Return 3-channel BGR uint8 expected consistently by RapidOCR.
    return cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)


def _pixmap_to_bgr(pix: pymupdf.Pixmap) -> np.ndarray:
    """Convert a PyMuPDF Pixmap into a 3-channel BGR OpenCV array."""
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _render_bounded_pixmap(
    page: pymupdf.Page,
    target_dpi: int,
    max_dim_px: int,
) -> pymupdf.Pixmap:
    """Render a PDF page at target DPI while clamping huge media boxes to prevent RAM spikes."""
    scale = target_dpi / 72.0
    max_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
    if max_pt * scale > max_dim_px:
        scale = max_dim_px / max_pt
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)


def _ingest_pdf(file_bytes: bytes) -> dict[str, Any]:
    """Validate and extract digital text / rendered OCR pages from a PDF."""
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            "Unable to open PDF file. The file may be corrupted or truncated.",
        ) from exc

    with doc:
        if doc.needs_pass:
            raise DocSentinelError(
                "UNREADABLE_DOCUMENT",
                "PDF is password-protected or encrypted. Please upload an unlocked PDF.",
            )

        page_count = len(doc)
        if page_count == 0:
            raise DocSentinelError(
                "UNREADABLE_DOCUMENT",
                "PDF contains 0 pages and cannot be processed.",
            )
        if page_count > MAX_PDF_PAGES:
            raise DocSentinelError(
                "PAGE_LIMIT_EXCEEDED",
                f"PDF has {page_count} pages, exceeding the maximum limit of {MAX_PDF_PAGES} pages.",
            )

        preview_images: list[bytes] = []
        pages: list[dict[str, Any]] = []
        digital_pages_count = 0
        ocr_pages_count = 0

        for idx in range(page_count):
            page = doc.load_page(idx)
            page_text = page.get_text("text") or ""

            # Render preview PNG bytes for UI display.
            preview_pix = _render_bounded_pixmap(page, PREVIEW_DPI, MAX_PREVIEW_IMAGE_DIM)
            preview_images.append(preview_pix.tobytes("png"))

            if _has_meaningful_digital_text(page_text):
                digital_pages_count += 1
                pages.append(
                    {
                        "page_number": idx + 1,
                        "digital_text": page_text,
                        "ocr_image": None,
                        "needs_ocr": False,
                    }
                )
            else:
                ocr_pages_count += 1
                ocr_pix = _render_bounded_pixmap(page, OCR_RENDER_DPI, MAX_OCR_IMAGE_DIM)
                bgr_img = _pixmap_to_bgr(ocr_pix)
                cleaned_img = preprocess_image_for_ocr(bgr_img)
                pages.append(
                    {
                        "page_number": idx + 1,
                        "digital_text": None,
                        "ocr_image": cleaned_img,
                        "needs_ocr": True,
                    }
                )

        if ocr_pages_count == 0:
            extraction_source = "digital_pdf"
        elif digital_pages_count == 0:
            extraction_source = "ocr"
        else:
            extraction_source = "hybrid"

    return {
        "page_count": page_count,
        "extraction_source": extraction_source,
        "preview_images": preview_images,
        "pages": pages,
    }


def _decode_image_to_rgb(file_bytes: bytes) -> Image.Image:
    """Decode and EXIF-orient a PNG/JPG/JPEG byte stream into an RGB Pillow image."""
    try:
        with Image.open(BytesIO(file_bytes)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            img.load()
            if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(background, rgba).convert("RGB")
            return img.convert("RGB")
    except Exception as exc:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            "Unable to decode image file. The file may be corrupted or truncated.",
        ) from exc


def _ingest_image(file_bytes: bytes) -> dict[str, Any]:
    """Decode, orient, preview, and preprocess an uploaded PNG/JPG/JPEG image."""
    rgb_img = _decode_image_to_rgb(file_bytes)

    preview_buf = BytesIO()
    rgb_img.save(preview_buf, format="PNG")
    preview_bytes = preview_buf.getvalue()

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    cleaned_img = preprocess_image_for_ocr(bgr_arr)

    return {
        "page_count": 1,
        "extraction_source": "ocr",
        "preview_images": [preview_bytes],
        "pages": [
            {
                "page_number": 1,
                "digital_text": None,
                "ocr_image": cleaned_img,
                "needs_ocr": True,
            }
        ],
    }


def render_preview_pages(file_bytes: bytes, filename: str) -> list[bytes]:
    """Render lightweight PNG page previews for UI display without running OCR."""
    _, ext = _validate_extension_and_size(file_bytes, filename)
    _validate_magic_header(file_bytes, ext)

    if ext != "pdf":
        rgb_img = _decode_image_to_rgb(file_bytes)
        buf = BytesIO()
        rgb_img.save(buf, format="PNG")
        return [buf.getvalue()]

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocSentinelError(
            "UNREADABLE_DOCUMENT",
            "Unable to open PDF file. The file may be corrupted or truncated.",
        ) from exc

    with doc:
        if doc.needs_pass or len(doc) == 0:
            return []
        previews: list[bytes] = []
        for idx in range(min(len(doc), MAX_PDF_PAGES)):
            pix = _render_bounded_pixmap(doc.load_page(idx), PREVIEW_DPI, MAX_PREVIEW_IMAGE_DIM)
            previews.append(pix.tobytes("png"))
        return previews


def validate_and_ingest(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Validate uploaded document bytes and prepare text/image pages for extraction."""
    safe_name, ext = _validate_extension_and_size(file_bytes, filename)
    _validate_magic_header(file_bytes, ext)
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    parsed = _ingest_pdf(file_bytes) if ext == "pdf" else _ingest_image(file_bytes)

    return {
        "filename": safe_name,
        "file_hash": file_hash,
        "file_type": ext,
        "file_size_bytes": len(file_bytes),
        **parsed,
    }
