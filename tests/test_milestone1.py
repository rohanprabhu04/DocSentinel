"""Milestone 1 verification tests for database, dataset/samples, and mock UI."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pymupdf
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.config import (
    DOCUMENTS_DATASET_CSV,
    DOCUMENT_CLASSES,
    MAX_PDF_PAGES,
    SAMPLES_DIR,
    SEEDED_HISTORY_CSV,
    DocSentinelError,
)
from src.database import (
    check_duplicates,
    ensure_database_ready,
    get_connection,
    get_document,
    get_or_create_vendor,
    get_seeded_vendor_count,
    get_vendor_history,
    init_db,
    list_documents,
    save_document_result,
    seed_database,
    update_review_status,
)


class TestDatasetAndSamples(unittest.TestCase):
    """Verify generated CSV datasets and 6 demo sample files."""

    def test_seeded_history_csv(self) -> None:
        self.assertTrue(SEEDED_HISTORY_CSV.exists())
        df = pd.read_csv(SEEDED_HISTORY_CSV)
        self.assertEqual(
            list(df.columns),
            ["vendor_name", "doc_number", "doc_type", "transaction_date", "total_amount"],
        )
        self.assertGreaterEqual(df["vendor_name"].nunique(), 8)
        self.assertGreaterEqual(len(df), 80)
        self.assertTrue((df["total_amount"] > 0).all())
        self.assertTrue(df["doc_type"].isin(["Invoice", "Receipt"]).all())

    def test_documents_dataset_csv_balanced(self) -> None:
        self.assertTrue(DOCUMENTS_DATASET_CSV.exists())
        df = pd.read_csv(DOCUMENTS_DATASET_CSV)
        self.assertEqual(set(df["label"].unique()), set(DOCUMENT_CLASSES))
        counts = df["label"].value_counts().to_dict()
        self.assertEqual(len(set(counts.values())), 1)
        self.assertGreaterEqual(list(counts.values())[0], 200)
        self.assertFalse(df["text"].isna().any())

    def test_six_demo_samples_valid(self) -> None:
        expected = [
            "sample_01_normal_invoice.pdf",
            "sample_02_duplicate_invoice.png",
            "sample_03_outlier_invoice.pdf",
            "sample_04_receipt.png",
            "sample_05_contract.pdf",
            "sample_06_bank_statement.pdf",
        ]
        for fname in expected:
            path = SAMPLES_DIR / fname
            self.assertTrue(path.exists(), f"Missing sample: {fname}")
            self.assertGreater(path.stat().st_size, 0)
            if path.suffix == ".pdf":
                with pymupdf.open(path) as doc:
                    self.assertGreaterEqual(len(doc), 1)
                    self.assertLessEqual(len(doc), MAX_PDF_PAGES)
                    extracted = "\n".join(page.get_text() for page in doc)
                    self.assertGreater(len(extracted.strip()), 50)
            else:
                with Image.open(path) as img:
                    img.verify()


class TestDatabaseLayer(unittest.TestCase):
    """Verify SQLite schema, idempotent seeding, vendor normalization, duplicates, and CRUD."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_docsentinel.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_schema_tables_and_indexes_exist(self) -> None:
        with get_connection(self.db_path) as conn:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table';"
                ).fetchall()
            }
            indexes = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index';"
                ).fetchall()
            }
        self.assertTrue(
            {"vendors", "documents", "historical_transactions", "risk_flags"}.issubset(tables)
        )
        self.assertTrue(
            {
                "idx_documents_file_hash",
                "idx_hist_tx_vendor_doc_number",
                "idx_hist_tx_vendor_amount_date",
            }.issubset(indexes)
        )

    def test_idempotent_seeding(self) -> None:
        inserted_first = seed_database(csv_path=SEEDED_HISTORY_CSV, db_path=self.db_path)
        inserted_second = seed_database(csv_path=SEEDED_HISTORY_CSV, db_path=self.db_path)
        self.assertGreaterEqual(inserted_first, 80)
        self.assertEqual(inserted_second, 0)
        self.assertEqual(get_seeded_vendor_count(self.db_path), 8)

    def test_vendor_normalization_deduplication(self) -> None:
        v1 = get_or_create_vendor("Apex Supplies Pvt Ltd", db_path=self.db_path)
        v2 = get_or_create_vendor("  Apex Supplies Pvt. Ltd. ", db_path=self.db_path)
        self.assertEqual(v1["id"], v2["id"])
        self.assertEqual(v1["normalized_name"], "apex supplies pvt ltd")

    def test_duplicate_detection_and_document_crud(self) -> None:
        seed_database(csv_path=SEEDED_HISTORY_CSV, db_path=self.db_path)
        apex = get_or_create_vendor("Apex Supplies Pvt Ltd", db_path=self.db_path)

        # Duplicate check against pre-seeded INV-2026-0988 (2026-10-19, 12450.00)
        dup_seeded = check_duplicates(
            file_hash="abc123",
            vendor_id=apex["id"],
            doc_number="inv-2026-0988",
            total_amount=12450.0,
            transaction_date="2026-10-19",
            db_path=self.db_path,
        )
        self.assertFalse(dup_seeded["has_exact_file_duplicate"])
        self.assertTrue(dup_seeded["has_doc_number_duplicate"])
        self.assertTrue(dup_seeded["has_vendor_amount_date_duplicate"])

        # Save a new outlier invoice
        sample_hash = hashlib.sha256(b"dummy-invoice-bytes").hexdigest()
        saved = save_document_result(
            filename="../unsafe/apex_invoice_1042.pdf",
            file_hash=sample_hash,
            file_type="pdf",
            file_size_bytes=1807,
            page_count=1,
            extraction_source="digital_pdf",
            raw_text="INVOICE #INV-2026-1042 Total INR 48,500.00",
            predicted_class="Invoice",
            classification_confidence=0.94,
            extracted_fields={
                "vendor_id": apex["id"],
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-1042",
                "date": "2026-11-28",
                "total_amount": 48500.0,
                "tax_amount": 7398.31,
                "currency": "INR",
            },
            risk_score=82,
            risk_level="High",
            flags=[
                {
                    "flag_code": "AMOUNT_OUTLIER_IF",
                    "severity": "High",
                    "message": "Amount exceeds vendor historical baseline.",
                }
            ],
            db_path=self.db_path,
        )
        self.assertEqual(saved["filename"], "apex_invoice_1042.pdf")
        self.assertEqual(saved["review_status"], "Pending")
        self.assertEqual(saved["risk"]["score"], 82)
        self.assertEqual(len(saved["risk"]["flags"]), 1)

        # Exact file hash duplicate check after save
        dup_after = check_duplicates(file_hash=sample_hash, db_path=self.db_path)
        self.assertTrue(dup_after["has_exact_file_duplicate"])

        # Fetch single document and list documents
        fetched = get_document(saved["document_id"], db_path=self.db_path)
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched["extracted_fields"]["document_number"], "INV-2026-1042")
        # Baseline history attached to document should exclude the outlier document itself.
        self.assertEqual(saved["risk"]["vendor_history"]["past_count"], 12)
        self.assertEqual(fetched["risk"]["vendor_history"]["past_count"], 12)
        self.assertLess(fetched["risk"]["vendor_history"]["max_amount"], 48500.0)

        listed = list_documents(risk_level="High", review_status="Pending", db_path=self.db_path)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["document_id"], saved["document_id"])

        # Update review status & verify persistence
        updated = update_review_status(saved["document_id"], "Flagged", db_path=self.db_path)
        self.assertEqual(updated["review_status"], "Flagged")
        self.assertIsNotNone(updated["reviewed_at"])

        fetched_after = get_document(saved["document_id"], db_path=self.db_path)
        assert fetched_after is not None
        self.assertEqual(fetched_after["review_status"], "Flagged")

        # Vendor history check
        history = get_vendor_history(apex["id"], db_path=self.db_path)
        assert history is not None
        self.assertEqual(history["summary"]["transaction_count"], 13)

    def test_review_status_validation_errors(self) -> None:
        with self.assertRaises(DocSentinelError) as ctx_invalid:
            update_review_status("nonexistent", "Pending", db_path=self.db_path)
        self.assertEqual(ctx_invalid.exception.code, "INVALID_REVIEW_STATUS")

        with self.assertRaises(DocSentinelError) as ctx_missing:
            update_review_status("missing-id", "Approved", db_path=self.db_path)
        self.assertEqual(ctx_missing.exception.code, "NOT_FOUND")

    def test_contract_does_not_insert_financial_transaction(self) -> None:
        saved = save_document_result(
            filename="msa.pdf",
            file_hash=hashlib.sha256(b"contract").hexdigest(),
            file_type="pdf",
            file_size_bytes=2500,
            page_count=2,
            extraction_source="digital_pdf",
            raw_text="MASTER SERVICES AGREEMENT",
            predicted_class="Contract",
            classification_confidence=0.92,
            extracted_fields={
                "vendor_id": None,
                "vendor_name": None,
                "document_number": None,
                "date": None,
                "total_amount": None,
                "tax_amount": None,
                "currency": "INR",
            },
            risk_score=10,
            risk_level="Low",
            flags=[],
            db_path=self.db_path,
        )
        self.assertEqual(saved["classification"]["predicted_class"], "Contract")
        with get_connection(self.db_path) as conn:
            tx_count = conn.execute("SELECT COUNT(*) AS cnt FROM historical_transactions;").fetchone()["cnt"]
        self.assertEqual(tx_count, 0)


class TestStreamlitMockApp(unittest.TestCase):
    """Verify Milestone 1 Streamlit UI renders and handles mock interactions cleanly."""

    def test_app_renders_and_updates_mock_review(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=10).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "DocSentinel")
        self.assertGreaterEqual(len(at.dataframe), 1)

        # Click Approve button on default Outlier invoice scenario
        approve_btn = [b for b in at.button if "Approve document" in b.label][0]
        approve_btn.click().run()
        self.assertFalse(at.exception)

        # Switch to Simulate error scenario and verify error alert renders
        at.segmented_control(key="demo_scenario_label").set_value("Simulate error").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)


if __name__ == "__main__":
    ensure_database_ready()
    unittest.main()
