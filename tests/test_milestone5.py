"""Milestone 5 verification tests for live Streamlit UI and preview helper."""

from __future__ import annotations

from io import BytesIO
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import streamlit as st
from PIL import Image
import pymupdf
from streamlit.testing.v1 import AppTest

import src.database as db_mod
from src.config import DB_PATH, SAMPLES_DIR, DocSentinelError
from src.ingestion import render_preview_pages

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
_ORIG_GET_CONNECTION = db_mod.get_connection


class TestPreviewRenderingHelper(unittest.TestCase):
    """Verify lightweight preview PNG generation for PDFs and images."""

    def test_render_preview_pages_pdf_image_and_invalid(self) -> None:
        contract_bytes = (SAMPLES_DIR / "sample_05_contract.pdf").read_bytes()
        pdf_previews = render_preview_pages(contract_bytes, "sample_05_contract.pdf")
        self.assertEqual(len(pdf_previews), 2)
        self.assertTrue(all(img.startswith(b"\x89PNG") for img in pdf_previews))

        png_bytes = (SAMPLES_DIR / "sample_04_receipt.png").read_bytes()
        img_previews = render_preview_pages(png_bytes, "sample_04_receipt.png")
        self.assertEqual(len(img_previews), 1)
        self.assertTrue(img_previews[0].startswith(b"\x89PNG"))

        with self.assertRaises(DocSentinelError) as ctx:
            render_preview_pages(b"plain text", "bad.txt")
        self.assertEqual(ctx.exception.code, "INVALID_FILE_TYPE")


class TestLiveStreamlitApp(unittest.TestCase):
    """Verify end-to-end live Streamlit workflows (AC-1 through AC-6)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "ui_test.db"

        @contextmanager
        def _isolated_connection(db_path: Path = DB_PATH) -> Iterator[object]:
            target = self.db_path if Path(db_path) == DB_PATH else db_path
            with _ORIG_GET_CONNECTION(target) as conn:
                yield conn

        self._conn_patcher = patch(
            "src.database.get_connection", side_effect=_isolated_connection
        )
        self._conn_patcher.start()
        st.cache_resource.clear()

    def tearDown(self) -> None:
        self._conn_patcher.stop()
        st.cache_resource.clear()
        self.temp_dir.cleanup()

    def test_end_to_end_live_upload_review_persistence_and_errors(self) -> None:
        # 1. Cold startup & readiness check
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "DocSentinel")
        self.assertGreaterEqual(len(at.sidebar.table), 1)
        self.assertTrue(any("Upload a PDF" in info.value for info in at.info))

        # 2. Upload normal invoice -> Invoice, Low risk, <= 15s
        p1 = (SAMPLES_DIR / "sample_01_normal_invoice.pdf").read_bytes()
        t0 = time.perf_counter()
        at.file_uploader(key="document_uploader").upload(
            "sample_01_normal_invoice.pdf", p1, "application/pdf"
        ).run(timeout=30)
        self.assertLessEqual(time.perf_counter() - t0, 15.0)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Invoice")
        self.assertEqual(at.metric[3].value, "Low")
        self.assertEqual(len(at.dataframe[0].value), 1)

        # 3. Approve document -> persists without creating a duplicate row
        approve_btn = [b for b in at.button if "Approve document" in b.label][0]
        approve_btn.click().run(timeout=20)
        self.assertFalse(at.exception)
        queue_df = at.dataframe[0].value
        self.assertEqual(len(queue_df), 1)
        self.assertEqual(queue_df.iloc[0]["review_status"], "Approved")

        # Simulate browser refresh (new AppTest session) -> Approved persists in SQLite
        at_refresh = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        self.assertFalse(at_refresh.exception)
        self.assertEqual(at_refresh.dataframe[0].value.iloc[0]["review_status"], "Approved")

        # 4. Re-upload same normal invoice -> High risk duplicate flag
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "sample_01_copy.pdf", p1, "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[3].value, "High")
        self.assertGreaterEqual(len(at.error), 1)

        # 5. Upload outlier invoice -> High risk + AMOUNT_OUTLIER_IF, then Flag for audit
        p3 = (SAMPLES_DIR / "sample_03_outlier_invoice.pdf").read_bytes()
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "sample_03_outlier_invoice.pdf", p3, "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[3].value, "High")
        self.assertTrue(
            any("AMOUNT_OUTLIER_IF" in e.proto.title or "48,500" in e.value for e in at.error)
        )

        flag_btn = [b for b in at.button if "Flag for audit" in b.label][0]
        flag_btn.click().run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.dataframe[0].value.iloc[0]["review_status"], "Flagged")

        # Verify Flagged persists across a fresh AppTest session
        at_flagged_refresh = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        self.assertFalse(at_flagged_refresh.exception)
        self.assertEqual(at_flagged_refresh.dataframe[0].value.iloc[0]["review_status"], "Flagged")

        # 5b. Upload pre-seeded duplicate PNG (OCR) -> High risk duplicate
        p2 = (SAMPLES_DIR / "sample_02_duplicate_invoice.png").read_bytes()
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "sample_02_duplicate_invoice.png", p2, "image/png"
        ).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[3].value, "High")
        self.assertTrue(
            any("DUPLICATE_DOC_ID" in e.proto.title for e in at.error)
        )

        # 5c. Upload unrelated text PDF -> Low-confidence warning + Not Detected fields
        ambig_doc = pymupdf.open()
        ambig_page = ambig_doc.new_page()
        ambig_page.insert_text(
            (72, 72),
            "The quick brown fox jumps over the lazy dog in the sunny park on Tuesday.",
        )
        ambig_bytes = ambig_doc.tobytes()
        ambig_doc.close()
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "unrelated_memo.pdf", ambig_bytes, "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Uncertain")
        self.assertGreaterEqual(len(at.warning), 1)
        self.assertTrue(
            any("below 60%" in w.value for w in at.warning)
        )

        # 6. Upload Receipt (PNG OCR), Contract (2-page PDF), Bank Statement
        for fname, mime, expected_cls in (
            ("sample_04_receipt.png", "image/png", "Receipt"),
            ("sample_05_contract.pdf", "application/pdf", "Contract"),
            ("sample_06_bank_statement.pdf", "application/pdf", "Bank Statement"),
        ):
            t0 = time.perf_counter()
            at.file_uploader(key="document_uploader").clear().run(timeout=20)
            at.file_uploader(key="document_uploader").upload(
                fname, (SAMPLES_DIR / fname).read_bytes(), mime
            ).run(timeout=30)
            self.assertLessEqual(time.perf_counter() - t0, 15.0)
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, expected_cls)

        # 7. Upload spoofed PDF (400), empty PDF (400), and blank PNG (422) -> clean error banners
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "spoofed.pdf", b"not a valid pdf", "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)
        self.assertIn("INVALID_FILE_TYPE", at.error[0].proto.title)

        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "empty.pdf", b"", "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertIn("FILE_TOO_LARGE", at.error[0].proto.title)

        # Clearing an invalid upload dismisses the stale validation error banner
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        self.assertFalse(at.exception)
        self.assertFalse(at.error)

        blank_buf = BytesIO()
        Image.new("RGB", (600, 400), color=(255, 255, 255)).save(blank_buf, format="PNG")
        at.file_uploader(key="document_uploader").upload(
            "blank.png", blank_buf.getvalue(), "image/png"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertIn("UNREADABLE_DOCUMENT", at.error[0].proto.title)

        # App remains usable and queue retains all 8 processed documents
        self.assertGreaterEqual(len(at.dataframe[0].value), 8)


if __name__ == "__main__":
    unittest.main()
