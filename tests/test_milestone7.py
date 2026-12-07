"""Milestone 7 Final QA tests: fresh-DB auto-seeding, timed demo rehearsal, and release artifacts."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from src.config import (
    ANOMALY_MODEL_PATH,
    BASE_DIR,
    CLASSIFIER_MODEL_PATH,
    DEMO_SAMPLES,
    DOCUMENTS_DATASET_CSV,
    SAMPLES_DIR,
    SEEDED_HISTORY_CSV,
)
from src.database import list_documents, update_review_status
from src.pipeline import analyze_document, health_check


class TestMilestone7ReleaseQA(unittest.TestCase):
    """Verify clean-environment startup, timed 6-sample demo rehearsal, and release artifacts."""

    def test_release_artifacts_and_docs_present(self) -> None:
        required_paths = [
            BASE_DIR / "README.md",
            BASE_DIR / "requirements.txt",
            BASE_DIR / "app.py",
            BASE_DIR / "notebooks" / "model_evaluation.ipynb",
            CLASSIFIER_MODEL_PATH,
            ANOMALY_MODEL_PATH,
            DOCUMENTS_DATASET_CSV,
            SEEDED_HISTORY_CSV,
        ]
        for path in required_paths:
            self.assertTrue(path.is_file(), f"Missing required release file: {path}")

        for sample in DEMO_SAMPLES:
            sample_path = SAMPLES_DIR / sample["filename"]
            self.assertTrue(sample_path.is_file(), f"Missing sample file: {sample_path}")

    def test_clean_db_startup_and_timed_demo_rehearsal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fresh_db = Path(tmpdir) / "fresh_docsentinel.db"
            self.assertFalse(fresh_db.exists())

            # 1. Clean-launch health_check auto-creates and seeds 8 vendors
            health = health_check(db_path=fresh_db)
            self.assertEqual(health["status"], "success")
            hdata = health["data"]
            self.assertTrue(hdata["database_ready"])
            self.assertTrue(hdata["classifier_loaded"])
            self.assertTrue(hdata["anomaly_model_loaded"])
            self.assertTrue(hdata["ocr_ready"])
            self.assertEqual(hdata["seeded_vendors_count"], 8)
            self.assertTrue(fresh_db.is_file())
            self.assertEqual(list_documents(db_path=fresh_db), [])

            # 2. Timed end-to-end demo rehearsal across all 6 curated samples
            expected = [
                ("sample_01_normal_invoice.pdf", "Invoice", "Low"),
                ("sample_02_duplicate_invoice.png", "Invoice", "High"),
                ("sample_03_outlier_invoice.pdf", "Invoice", "High"),
                ("sample_04_receipt.png", "Receipt", "Low"),
                ("sample_05_contract.pdf", "Contract", "Low"),
                ("sample_06_bank_statement.pdf", "Bank Statement", "Low"),
            ]
            doc_ids: dict[str, str] = {}
            demo_start = time.perf_counter()

            for fname, exp_class, exp_risk in expected:
                file_bytes = (SAMPLES_DIR / fname).read_bytes()
                t0 = time.perf_counter()
                res = analyze_document(file_bytes, fname, db_path=fresh_db)
                elapsed = time.perf_counter() - t0

                self.assertEqual(res["status"], "success", f"Sample failed: {fname} -> {res}")
                self.assertLessEqual(elapsed, 15.0, f"{fname} exceeded 15s CPU latency target")
                data = res["data"]
                self.assertEqual(data["classification"]["predicted_class"], exp_class)
                self.assertEqual(data["risk"]["level"], exp_risk)
                doc_ids[fname] = data["document_id"]

            total_demo_seconds = time.perf_counter() - demo_start
            self.assertLess(total_demo_seconds, 60.0)

            # 3. Review actions and filtered queue queries
            update_review_status(
                doc_ids["sample_01_normal_invoice.pdf"], "Approved", db_path=fresh_db
            )
            update_review_status(
                doc_ids["sample_03_outlier_invoice.pdf"], "Flagged", db_path=fresh_db
            )

            flagged_high = list_documents(
                risk_level="High", review_status="Flagged", db_path=fresh_db
            )
            self.assertEqual(len(flagged_high), 1)
            self.assertEqual(flagged_high[0]["filename"], "sample_03_outlier_invoice.pdf")
            self.assertEqual(len(list_documents(db_path=fresh_db)), 6)


if __name__ == "__main__":
    unittest.main()
