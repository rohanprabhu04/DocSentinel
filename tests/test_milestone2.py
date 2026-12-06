"""Milestone 2 verification tests for ingestion, preprocessing, and RapidOCR."""

from __future__ import annotations

import time
import unittest
from io import BytesIO

import cv2
import numpy as np
import pymupdf
from PIL import Image

from src.config import MAX_FILE_SIZE_BYTES, SAMPLES_DIR, DocSentinelError
from src.ingestion import MAX_OCR_IMAGE_DIM, _deskew_gray_image, validate_and_ingest
from src.ocr_engine import extract_document_text, get_ocr_engine, is_ocr_ready


class TestDigitalPdfIngestion(unittest.TestCase):
    """Verify fast digital PDF extraction across sample PDFs."""

    def test_digital_pdf_samples(self) -> None:
        cases = [
            ("sample_01_normal_invoice.pdf", 1, ["Apex Supplies Pvt Ltd", "INV-2026-1041", "11,800.00"]),
            ("sample_03_outlier_invoice.pdf", 1, ["Apex Supplies Pvt Ltd", "INV-2026-1042", "48,500.00"]),
            ("sample_05_contract.pdf", 2, ["MASTER SERVICES AGREEMENT", "Nova Cloud Services"]),
            ("sample_06_bank_statement.pdf", 1, ["HDFC COMMERCIAL BANK", "460,950.00"]),
        ]
        for fname, expected_pages, expected_tokens in cases:
            file_bytes = (SAMPLES_DIR / fname).read_bytes()
            t0 = time.perf_counter()
            ingested = validate_and_ingest(file_bytes, fname)
            result = extract_document_text(ingested)
            elapsed = time.perf_counter() - t0

            self.assertEqual(ingested["file_type"], "pdf")
            self.assertEqual(ingested["page_count"], expected_pages)
            self.assertEqual(len(ingested["preview_images"]), expected_pages)
            self.assertEqual(result["extraction_source"], "digital_pdf")
            self.assertLess(elapsed, 1.0, f"{fname} took {elapsed:.2f}s")
            for token in expected_tokens:
                self.assertIn(token, result["normalized_text"])


class TestOcrAndHybridIngestion(unittest.TestCase):
    """Verify RapidOCR extraction on PNGs, rotated/noisy JPEGs, and scanned/hybrid PDFs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ocr_engine = get_ocr_engine()

    def test_ocr_ready(self) -> None:
        self.assertTrue(is_ocr_ready())

    def test_png_samples_ocr(self) -> None:
        cases = [
            ("sample_02_duplicate_invoice.png", ["Apex Supplies", "INV-2026-0988", "12,450.00"]),
            ("sample_04_receipt.png", ["Metro Office Mart", "RCP-2026-209", "1,450.00"]),
        ]
        for fname, expected_tokens in cases:
            file_bytes = (SAMPLES_DIR / fname).read_bytes()
            t0 = time.perf_counter()
            ingested = validate_and_ingest(file_bytes, fname)
            result = extract_document_text(ingested, ocr_engine=self.ocr_engine)
            elapsed = time.perf_counter() - t0

            self.assertEqual(result["extraction_source"], "ocr")
            self.assertEqual(len(ingested["preview_images"]), 1)
            self.assertLessEqual(elapsed, 10.0, f"{fname} OCR took {elapsed:.2f}s")
            for token in expected_tokens:
                self.assertIn(token, result["normalized_text"])

    def test_rotated_noisy_jpeg_ocr(self) -> None:
        rng = np.random.default_rng(42)
        with Image.open(SAMPLES_DIR / "sample_02_duplicate_invoice.png") as base_img:
            rotated = base_img.convert("RGB").rotate(4.5, expand=True, fillcolor=(255, 255, 255))
            arr = np.asarray(rotated, dtype=np.int16)
            noise = rng.integers(-12, 13, size=arr.shape, dtype=np.int16)
            noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            noisy_img = Image.fromarray(noisy_arr)
            buf = BytesIO()
            noisy_img.save(buf, format="JPEG", quality=85)

        t0 = time.perf_counter()
        ingested = validate_and_ingest(buf.getvalue(), "rotated_scan.jpg")
        result = extract_document_text(ingested, ocr_engine=self.ocr_engine)
        elapsed = time.perf_counter() - t0

        self.assertEqual(ingested["file_type"], "jpg")
        self.assertEqual(result["extraction_source"], "ocr")
        self.assertLessEqual(elapsed, 10.0)
        self.assertIn("Apex Supplies", result["normalized_text"])
        self.assertIn("12,450", result["normalized_text"])

    def test_scanned_image_only_pdf_and_hybrid_pdf(self) -> None:
        img_bytes = (SAMPLES_DIR / "sample_04_receipt.png").read_bytes()

        # 1. Scanned-only PDF (1 page with embedded image, no text layer)
        scanned_doc = pymupdf.open()
        page = scanned_doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=img_bytes)
        scanned_bytes = scanned_doc.tobytes()
        scanned_doc.close()

        ingested_scanned = validate_and_ingest(scanned_bytes, "scanned_receipt.pdf")
        res_scanned = extract_document_text(ingested_scanned, ocr_engine=self.ocr_engine)
        self.assertEqual(res_scanned["extraction_source"], "ocr")
        self.assertIn("Metro Office Mart", res_scanned["normalized_text"])

        # 2. Hybrid PDF (page 1 digital text + page 2 scanned image)
        hybrid_doc = pymupdf.open()
        p1 = hybrid_doc.new_page(width=595, height=842)
        p1.insert_text((72, 72), "COVER MEMO\nVendor: Apex Supplies Pvt Ltd\nReference: HYB-2026-01")
        p2 = hybrid_doc.new_page(width=595, height=842)
        p2.insert_image(p2.rect, stream=img_bytes)
        hybrid_bytes = hybrid_doc.tobytes()
        hybrid_doc.close()

        ingested_hybrid = validate_and_ingest(hybrid_bytes, "hybrid_doc.pdf")
        self.assertEqual(ingested_hybrid["extraction_source"], "hybrid")
        res_hybrid = extract_document_text(ingested_hybrid, ocr_engine=self.ocr_engine)
        self.assertEqual(res_hybrid["extraction_source"], "hybrid")
        self.assertIn("HYB-2026-01", res_hybrid["normalized_text"])
        self.assertIn("Metro Office Mart", res_hybrid["normalized_text"])

    def test_deskew_corrects_positive_and_negative_tilt(self) -> None:
        with Image.open(SAMPLES_DIR / "sample_02_duplicate_invoice.png") as base_img:
            gray_base = base_img.convert("L")
            for tilt in (5.0, -5.0):
                tilted = np.asarray(gray_base.rotate(tilt, expand=False, fillcolor=255))
                deskewed = _deskew_gray_image(tilted)
                _, th = cv2.threshold(deskewed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                rect_angle = float(cv2.minAreaRect(cv2.findNonZero(th))[-1])
                residual = min(abs(rect_angle), abs(90.0 + rect_angle), abs(90.0 - rect_angle))
                self.assertLess(residual, 1.5, f"Tilt {tilt} left residual {residual:.2f} deg")

    def test_jpeg_exif_orientation_and_transparent_rgba_png(self) -> None:
        # 1. EXIF-rotated JPEG (.jpeg extension)
        with Image.open(SAMPLES_DIR / "sample_04_receipt.png") as base_img:
            # Rotate 90 deg CCW so Orientation=6 (90 deg CW) brings it upright.
            sideways = base_img.convert("RGB").rotate(90, expand=True)
            exif = Image.Exif()
            exif[274] = 6  # Orientation: Rotate 90 CW
            jpeg_buf = BytesIO()
            sideways.save(jpeg_buf, format="JPEG", exif=exif.tobytes(), quality=90)

        ingested_jpeg = validate_and_ingest(jpeg_buf.getvalue(), "receipt_exif.jpeg")
        res_jpeg = extract_document_text(ingested_jpeg, ocr_engine=self.ocr_engine)
        self.assertEqual(ingested_jpeg["file_type"], "jpeg")
        self.assertIn("Metro Office Mart", res_jpeg["normalized_text"])

        # 2. Transparent RGBA PNG (black text on transparent background -> composited on white)
        with Image.open(SAMPLES_DIR / "sample_04_receipt.png") as base_img:
            gray = base_img.convert("L")
            alpha = gray.point(lambda p: 255 if p < 200 else 0)
            rgba = Image.new("RGBA", gray.size, (0, 0, 0, 0))
            rgba.putalpha(alpha)
            png_buf = BytesIO()
            rgba.save(png_buf, format="PNG")

        ingested_rgba = validate_and_ingest(png_buf.getvalue(), "transparent_receipt.png")
        res_rgba = extract_document_text(ingested_rgba, ocr_engine=self.ocr_engine)
        self.assertIn("Metro Office Mart", res_rgba["normalized_text"])

    def test_oversized_mediabox_pdf_is_clamped(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=15000, height=15000)
        img_bytes = (SAMPLES_DIR / "sample_04_receipt.png").read_bytes()
        page.insert_image(page.rect, stream=img_bytes)
        huge_pdf_bytes = doc.tobytes()
        doc.close()

        ingested = validate_and_ingest(huge_pdf_bytes, "huge_mediabox.pdf")
        with Image.open(BytesIO(ingested["preview_images"][0])) as prev_img:
            self.assertLessEqual(max(prev_img.size), 1600)
        ocr_img = ingested["pages"][0]["ocr_image"]
        self.assertIsNotNone(ocr_img)
        assert ocr_img is not None
        self.assertLessEqual(max(ocr_img.shape[:2]), MAX_OCR_IMAGE_DIM)


class TestValidationAndErrorHandling(unittest.TestCase):
    """Verify all invalid upload and unreadable document error codes."""

    def test_invalid_extensions_and_spoofed_headers(self) -> None:
        with self.assertRaises(DocSentinelError) as ctx_txt:
            validate_and_ingest(b"hello world text file", "notes.txt")
        self.assertEqual(ctx_txt.exception.code, "INVALID_FILE_TYPE")
        self.assertEqual(ctx_txt.exception.http_status, 400)

        with self.assertRaises(DocSentinelError) as ctx_spoof_pdf:
            validate_and_ingest(b"not really a pdf file", "fake.pdf")
        self.assertEqual(ctx_spoof_pdf.exception.code, "INVALID_FILE_TYPE")

        with self.assertRaises(DocSentinelError) as ctx_spoof_png:
            validate_and_ingest(b"not really a png image", "fake.png")
        self.assertEqual(ctx_spoof_png.exception.code, "INVALID_FILE_TYPE")

    def test_zero_byte_and_oversized_files(self) -> None:
        with self.assertRaises(DocSentinelError) as ctx_empty:
            validate_and_ingest(b"", "empty.pdf")
        self.assertEqual(ctx_empty.exception.code, "FILE_TOO_LARGE")
        self.assertEqual(ctx_empty.exception.http_status, 400)

        oversized = b"%PDF-1.4" + (b"0" * MAX_FILE_SIZE_BYTES)
        with self.assertRaises(DocSentinelError) as ctx_big:
            validate_and_ingest(oversized, "too_big.pdf")
        self.assertEqual(ctx_big.exception.code, "FILE_TOO_LARGE")

    def test_page_limit_exceeded(self) -> None:
        doc = pymupdf.open()
        for idx in range(6):
            p = doc.new_page()
            p.insert_text((72, 72), f"Page {idx + 1} content exceeding five pages limit.")
        six_page_bytes = doc.tobytes()
        doc.close()

        with self.assertRaises(DocSentinelError) as ctx:
            validate_and_ingest(six_page_bytes, "six_pages.pdf")
        self.assertEqual(ctx.exception.code, "PAGE_LIMIT_EXCEEDED")
        self.assertEqual(ctx.exception.http_status, 400)

    def test_corrupted_encrypted_and_blank_documents(self) -> None:
        with self.assertRaises(DocSentinelError) as ctx_bad_pdf:
            validate_and_ingest(b"%PDF-1.4\ncorrupted-stream-bytes", "broken.pdf")
        self.assertEqual(ctx_bad_pdf.exception.code, "UNREADABLE_DOCUMENT")
        self.assertEqual(ctx_bad_pdf.exception.http_status, 422)

        with self.assertRaises(DocSentinelError) as ctx_bad_png:
            validate_and_ingest(b"\x89PNG\r\n\x1a\ncorrupted-png-data", "broken.png")
        self.assertEqual(ctx_bad_png.exception.code, "UNREADABLE_DOCUMENT")

        # Encrypted PDF
        enc_doc = pymupdf.open()
        p = enc_doc.new_page()
        p.insert_text((72, 72), "Confidential invoice content inside encrypted PDF.")
        enc_bytes = enc_doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret123",
            owner_pw="owner123",
        )
        enc_doc.close()
        with self.assertRaises(DocSentinelError) as ctx_enc:
            validate_and_ingest(enc_bytes, "locked.pdf")
        self.assertEqual(ctx_enc.exception.code, "UNREADABLE_DOCUMENT")

        # Blank white PNG (< 20 characters)
        blank_img = Image.new("RGB", (800, 600), color=(255, 255, 255))
        buf = BytesIO()
        blank_img.save(buf, format="PNG")
        ingested_blank = validate_and_ingest(buf.getvalue(), "blank_scan.png")
        with self.assertRaises(DocSentinelError) as ctx_blank:
            extract_document_text(ingested_blank)
        self.assertEqual(ctx_blank.exception.code, "UNREADABLE_DOCUMENT")


if __name__ == "__main__":
    unittest.main()
