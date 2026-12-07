"""Milestone 6 verification tests for F8 (queue filters/drawer), F9 (vendor history), F10 (samples)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import pymupdf
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.database as db_mod
from src.config import DB_PATH, DEMO_SAMPLES, SAMPLES_DIR
from src.database import (
    ensure_database_ready,
    find_vendor_by_name,
    get_document,
    get_vendor_history,
    save_document_result,
    update_review_status,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
_ORIG_GET_CONNECTION = db_mod.get_connection


class TestVendorHistoryExclusion(unittest.TestCase):
    """Verify get_vendor_history supports excluding the active document (F9)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "hist_test.db"
        ensure_database_ready(db_path=self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_exclude_document_id_preserves_prior_baseline(self) -> None:
        apex = find_vendor_by_name("Apex Supplies Pvt Ltd", db_path=self.db_path)
        self.assertIsNotNone(apex)
        assert apex is not None

        baseline = get_vendor_history(apex["id"], db_path=self.db_path)
        self.assertIsNotNone(baseline)
        assert baseline is not None
        prior_count = baseline["summary"]["transaction_count"]
        prior_max = baseline["summary"]["max_amount"]

        saved = save_document_result(
            filename="outlier.pdf",
            file_hash=hashlib.sha256(b"outlier-bytes").hexdigest(),
            file_type="pdf",
            file_size_bytes=1200,
            page_count=1,
            extraction_source="digital_pdf",
            raw_text="INVOICE INV-2026-9999 Apex Supplies Pvt Ltd Total INR 48,500.00",
            predicted_class="Invoice",
            classification_confidence=0.95,
            extracted_fields={
                "vendor_id": apex["id"],
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-9999",
                "date": "2026-12-01",
                "total_amount": 48500.0,
                "tax_amount": 7398.31,
                "currency": "INR",
            },
            risk_score=85,
            risk_level="High",
            flags=[
                {
                    "flag_code": "AMOUNT_OUTLIER_IF",
                    "severity": "High",
                    "message": "Extreme outlier.",
                }
            ],
            db_path=self.db_path,
        )

        # Default behavior includes newly saved transaction
        full_hist = get_vendor_history(apex["id"], db_path=self.db_path)
        assert full_hist is not None
        self.assertEqual(full_hist["summary"]["transaction_count"], prior_count + 1)
        self.assertEqual(full_hist["summary"]["max_amount"], 48500.0)

        # Excluding the active document restores prior baseline stats
        prior_hist = get_vendor_history(
            apex["id"],
            db_path=self.db_path,
            exclude_document_id=saved["document_id"],
        )
        assert prior_hist is not None
        self.assertEqual(prior_hist["summary"]["transaction_count"], prior_count)
        self.assertEqual(prior_hist["summary"]["max_amount"], prior_max)
        self.assertTrue(
            all(tx["doc_number"] != "INV-2026-9999" for tx in prior_hist["recent_transactions"])
        )

        # Flagging the outlier excludes it from exclude_flagged=True and get_document() baseline
        update_review_status(saved["document_id"], "Flagged", db_path=self.db_path)
        clean_hist = get_vendor_history(
            apex["id"],
            db_path=self.db_path,
            exclude_flagged=True,
        )
        assert clean_hist is not None
        self.assertEqual(clean_hist["summary"]["transaction_count"], prior_count)
        self.assertEqual(clean_hist["summary"]["max_amount"], prior_max)

        # Subsequent invoice fetch via get_document() also uses the clean non-flagged baseline
        normal_saved = save_document_result(
            filename="normal_after_flag.pdf",
            file_hash=hashlib.sha256(b"normal-bytes").hexdigest(),
            file_type="pdf",
            file_size_bytes=900,
            page_count=1,
            extraction_source="digital_pdf",
            raw_text="INVOICE INV-2026-10000 Apex Supplies Pvt Ltd Total INR 11,800.00",
            predicted_class="Invoice",
            classification_confidence=0.95,
            extracted_fields={
                "vendor_id": apex["id"],
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-10000",
                "date": "2026-12-02",
                "total_amount": 11800.0,
                "tax_amount": 1800.0,
                "currency": "INR",
            },
            risk_score=10,
            risk_level="Low",
            flags=[],
            db_path=self.db_path,
        )
        fetched_normal = get_document(normal_saved["document_id"], db_path=self.db_path)
        assert fetched_normal is not None
        self.assertEqual(fetched_normal["risk"]["vendor_history"]["past_count"], prior_count)
        self.assertLess(fetched_normal["risk"]["vendor_history"]["max_amount"], 48500.0)


class TestMilestone6StreamlitFeatures(unittest.TestCase):
    """Verify F8 (filters & drawer), F9 (vendor history card/chart), F10 (built-in samples)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "ui_m6_test.db"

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

    def test_samples_vendor_history_queue_filters_and_drawer(self) -> None:
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertFalse(at.exception)

        # F10: All 6 curated sample buttons appear in the sidebar
        sidebar_labels = [btn.label for btn in at.sidebar.button]
        for sample in DEMO_SAMPLES:
            self.assertIn(sample["label"], sidebar_labels)

        # 1. Click Normal invoice sample -> Invoice, Low risk, Approve it
        at.button(key="sample_btn_sample_01_normal_invoice.pdf").click().run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Invoice")
        self.assertEqual(at.metric[3].value, "Low")
        approve_btn = [b for b in at.button if b.label == "Approve document"][0]
        approve_btn.click().run(timeout=20)
        self.assertFalse(at.exception)

        # 2. Click Duplicate invoice sample (PNG OCR) -> High risk duplicate
        at.button(key="sample_btn_sample_02_duplicate_invoice.png").click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Invoice")
        self.assertEqual(at.metric[3].value, "High")

        # 3. Click Outlier invoice sample -> High risk + Vendor History Context (F9), Flag it
        at.button(key="sample_btn_sample_03_outlier_invoice.pdf").click().run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Invoice")
        self.assertEqual(at.metric[3].value, "High")
        self.assertTrue(
            any("Vendor history context" in sub.value for sub in at.subheader)
        )
        metric_labels = {m.label: m.value for m in at.metric}
        self.assertIn("Historical average", metric_labels)
        self.assertIn("Historical max", metric_labels)
        self.assertIn("Current document", metric_labels)
        self.assertIn("48,500.00", metric_labels["Current document"])
        # Outlier itself should be excluded from prior max/avg
        self.assertNotIn("48,500.00", metric_labels["Historical max"])

        # Verify ECharts comparison chart renders with current + historical rows
        self.assertEqual(len(at.echarts_chart), 1)
        chart = at.echarts_chart[0]
        source_name = chart.spec["dataset"]["source"]["name"]
        chart_df = chart.datasets[source_name]
        self.assertTrue(any("Current" in str(val) for val in chart_df["Transaction"]))

        outlier_doc_id = at.session_state["active_document_id"]
        flag_btn = [b for b in at.button if b.label == "Flag for audit"][0]
        flag_btn.click().run(timeout=20)
        self.assertFalse(at.exception)

        # 4. Click Receipt, Contract, Bank Statement samples -> match expected classes
        for fname, expected_cls in (
            ("sample_04_receipt.png", "Receipt"),
            ("sample_05_contract.pdf", "Contract"),
            ("sample_06_bank_statement.pdf", "Bank Statement"),
        ):
            at.button(key=f"sample_btn_{fname}").click().run(timeout=30)
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, expected_cls)

        # Non-financial Bank Statement should not render vendor history ECharts chart
        self.assertEqual(len(at.echarts_chart), 0)

        # All 6 samples should be in the unfiltered review queue
        self.assertEqual(len(at.dataframe[0].value), 6)

        # F8: Filter review queue by High risk and Flagged status
        at.segmented_control(key="queue_filter_risk").set_value("High").run(timeout=20)
        self.assertFalse(at.exception)
        high_df = at.dataframe[0].value
        self.assertGreaterEqual(len(high_df), 2)
        self.assertTrue((high_df["risk_level"] == "High").all())

        at.segmented_control(key="queue_filter_status").set_value("Flagged").run(timeout=20)
        self.assertFalse(at.exception)
        flagged_high_df = at.dataframe[0].value
        self.assertEqual(len(flagged_high_df), 1)
        self.assertEqual(flagged_high_df.iloc[0]["risk_level"], "High")
        self.assertEqual(flagged_high_df.iloc[0]["review_status"], "Flagged")
        self.assertEqual(flagged_high_df.iloc[0]["filename"], "sample_03_outlier_invoice.pdf")

        # Non-matching filter combination shows clean info alert without crashing
        at.segmented_control(key="queue_filter_risk").set_value("Medium").run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 0)
        self.assertTrue(any("match the selected" in info.value for info in at.info))

        # Reset filters back to All
        at.segmented_control(key="queue_filter_risk").set_value("All").run(timeout=20)
        at.segmented_control(key="queue_filter_status").set_value("All").run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 6)

        # F8: Open detail drawer for the outlier invoice and verify its contents
        at.session_state["drawer_document_id"] = outlier_doc_id
        at.run(timeout=20)
        self.assertFalse(at.exception)
        self.assertTrue(any(b.key == f"drawer_approve_{outlier_doc_id}" for b in at.button))
        self.assertTrue(any(b.key == f"drawer_flag_{outlier_doc_id}" for b in at.button))

        # Approve from inside the drawer -> updates status to Approved and closes drawer
        at.button(key=f"drawer_approve_{outlier_doc_id}").click().run(timeout=20)
        self.assertFalse(at.exception)
        updated_df = at.dataframe[0].value
        outlier_row = updated_df[updated_df["document_id"] == outlier_doc_id].iloc[0]
        self.assertEqual(outlier_row["review_status"], "Approved")

        # Flag from inside the drawer -> updates status back to Flagged
        at.session_state["drawer_document_id"] = outlier_doc_id
        at.run(timeout=20)
        at.button(key=f"drawer_flag_{outlier_doc_id}").click().run(timeout=20)
        self.assertFalse(at.exception)
        flagged_again_df = at.dataframe[0].value
        self.assertEqual(
            flagged_again_df[flagged_again_df["document_id"] == outlier_doc_id].iloc[0][
                "review_status"
            ],
            "Flagged",
        )

        # Verify flagged outlier does NOT pollute Vendor History Context for a subsequent upload
        manual_bytes = (SAMPLES_DIR / "sample_01_normal_invoice.pdf").read_bytes()
        at.file_uploader(key="document_uploader").upload(
            "manual_after_sample.pdf", manual_bytes, "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value, "Invoice")
        metric_labels_after = {m.label: m.value for m in at.metric}
        self.assertNotIn("48,500.00", metric_labels_after["Historical max"])
        self.assertEqual(len(at.dataframe[0].value), 7)

        # Load a document into main view from the detail drawer
        at.session_state["drawer_document_id"] = outlier_doc_id
        at.run(timeout=20)
        at.button(key=f"drawer_load_{outlier_doc_id}").click().run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_document_id"], outlier_doc_id)

        # Nonexistent document_id in drawer renders clean error without crashing
        at.session_state["drawer_document_id"] = "nonexistent-doc-id"
        at.run(timeout=20)
        self.assertFalse(at.exception)
        self.assertTrue(any("not found" in err.value.lower() for err in at.error))

        # Segmented control deselection (None) gracefully falls back to showing all rows
        at.segmented_control(key="queue_filter_risk").set_value(None).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 7)

        # Cold-start unseen vendor invoice displays cold-start info card cleanly
        cold_doc = pymupdf.open()
        cold_page = cold_doc.new_page()
        cold_page.insert_text(
            (72, 72),
            "TAX INVOICE\nVendor: Nova Horizon Logistics Pvt Ltd\n"
            "Invoice Number: INV-NH-2026-01\nInvoice Date: 2026-12-01\n"
            "Subtotal: INR 5,000.00\nGST (18%): INR 900.00\nTotal Amount: INR 5,900.00\n",
        )
        cold_bytes = cold_doc.tobytes()
        cold_doc.close()
        at.file_uploader(key="document_uploader").clear().run(timeout=20)
        at.file_uploader(key="document_uploader").upload(
            "cold_start_invoice.pdf", cold_bytes, "application/pdf"
        ).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertTrue(
            any("No prior historical transactions" in info.value for info in at.info)
        )

    def test_missing_sample_file_displays_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as empty_samples_dir:
            with patch("src.config.SAMPLES_DIR", Path(empty_samples_dir)):
                at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
                at.button(key="sample_btn_sample_01_normal_invoice.pdf").click().run(
                    timeout=20
                )
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("NOT_FOUND" in err.proto.title for err in at.error)
                )


if __name__ == "__main__":
    unittest.main()
