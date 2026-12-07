"""Milestone 4 verification tests for anomaly model, risk engine, and pipeline."""

from __future__ import annotations

from io import BytesIO
import json
import tempfile
import time
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from scripts.train_models import train_anomaly_model
from src.config import ANOMALY_MODEL_PATH, SAMPLES_DIR, DocSentinelError
from src.database import (
    find_vendor_by_name,
    get_document,
    get_vendor_baseline_stats,
    list_documents,
    update_review_status,
)
from src.pipeline import analyze_document, health_check
from src.risk_engine import (
    assess_risk,
    clear_anomaly_model_cache,
    is_anomaly_model_ready,
)


def _make_digital_invoice_pdf(
    vendor_name: str,
    doc_number: str,
    doc_date: str,
    total_amount: float,
    tax_amount: float = 0.0,
) -> bytes:
    """Create a minimal single-page digital PDF invoice for integration tests."""
    doc = pymupdf.open()
    page = doc.new_page()
    lines = [
        "TAX INVOICE",
        f"Vendor: {vendor_name}",
        f"Invoice Number: {doc_number}",
        f"Invoice Date: {doc_date}",
        f"Tax (18% GST): INR {tax_amount:,.2f}",
        f"Total Amount: INR {total_amount:,.2f}",
        "Payment Terms: Net 30 Days.",
    ]
    page.insert_text((72, 72), "\n".join(lines))
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestAnomalyTrainingAndRiskEngine(unittest.TestCase):
    """Verify Isolation Forest training, readiness checks, and risk engine rules."""

    def test_anomaly_model_ready_and_invalid_model_raises(self) -> None:
        self.assertTrue(ANOMALY_MODEL_PATH.exists())
        self.assertTrue(is_anomaly_model_ready())

        missing = Path(tempfile.gettempdir()) / "missing_anomaly_model_12345.joblib"
        self.assertFalse(is_anomaly_model_ready(model_path=missing))
        nodup = {
            "has_exact_file_duplicate": False,
            "has_doc_number_duplicate": False,
            "has_vendor_amount_date_duplicate": False,
        }
        with self.assertRaises(DocSentinelError) as ctx:
            assess_risk(
                predicted_class="Invoice",
                classification_confidence=0.95,
                low_confidence=False,
                extracted_fields={
                    "vendor_name": "Apex Supplies Pvt Ltd",
                    "document_number": "INV-1",
                    "date": "2026-11-20",
                    "total_amount": 11800.0,
                    "currency": "INR",
                },
                duplicate_check=nodup,
                vendor_stats=None,
                anomaly_model_path=missing,
            )
        self.assertEqual(ctx.exception.code, "MODEL_NOT_READY")
        self.assertEqual(ctx.exception.http_status, 500)

        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt = Path(tmpdir) / "corrupt_anomaly.joblib"
            corrupt.write_bytes(b"corrupted-bytes")
            clear_anomaly_model_cache()
            self.assertFalse(is_anomaly_model_ready(model_path=corrupt))

    def test_retrain_anomaly_model_baseline_inliers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "anomaly_model.joblib"
            metrics = train_anomaly_model(output_path=out_path)
            self.assertTrue(out_path.exists())
            self.assertGreaterEqual(metrics["training_rows"], 80)
            self.assertGreaterEqual(metrics["inlier_rate"], 0.90)

    def test_risk_bands_explainability_and_cold_start_rules(self) -> None:
        nodup = {
            "has_exact_file_duplicate": False,
            "has_doc_number_duplicate": False,
            "has_vendor_amount_date_duplicate": False,
        }
        apex_stats = {
            "past_count": 12,
            "avg_amount": 11568.15,
            "std_amount": 873.55,
            "min_amount": 10559.09,
            "max_amount": 12951.92,
        }

        # Normal transaction -> Low
        low_res = assess_risk(
            predicted_class="Invoice",
            classification_confidence=0.96,
            low_confidence=False,
            extracted_fields={
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-1041",
                "date": "2026-11-20",
                "total_amount": 11800.0,
                "currency": "INR",
            },
            duplicate_check=nodup,
            vendor_stats=apex_stats,
        )
        self.assertEqual(low_res["level"], "Low")
        self.assertLess(low_res["score"], 35)

        # Mild ~1.7x outlier -> Medium + AMOUNT_OUTLIER_IF
        med_res = assess_risk(
            predicted_class="Invoice",
            classification_confidence=0.95,
            low_confidence=False,
            extracted_fields={
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-1043",
                "date": "2026-11-25",
                "total_amount": 20000.0,
                "currency": "INR",
            },
            duplicate_check=nodup,
            vendor_stats=apex_stats,
        )
        self.assertEqual(med_res["level"], "Medium")
        self.assertTrue(any(f["flag_code"] == "AMOUNT_OUTLIER_IF" for f in med_res["flags"]))

        # Missing fields + low classification confidence -> elevated with explicit flags (NFR-5)
        missing_res = assess_risk(
            predicted_class="Invoice",
            classification_confidence=0.52,
            low_confidence=True,
            extracted_fields={
                "vendor_name": None,
                "document_number": None,
                "date": None,
                "total_amount": None,
                "currency": "INR",
            },
            duplicate_check=nodup,
            vendor_stats=None,
        )
        self.assertIn(missing_res["level"], {"Medium", "High"})
        flag_codes = {f["flag_code"] for f in missing_res["flags"]}
        self.assertIn("LOW_CLASSIFICATION_CONFIDENCE", flag_codes)
        self.assertIn("MISSING_KEY_FIELDS", flag_codes)

        # Unseen vendor extreme global outlier -> global Isolation Forest flag
        global_outlier = assess_risk(
            predicted_class="Invoice",
            classification_confidence=0.93,
            low_confidence=False,
            extracted_fields={
                "vendor_name": "Brand New Logistics Ltd",
                "document_number": "BNL-9001",
                "date": "2026-11-29",
                "total_amount": 750000.0,
                "currency": "INR",
            },
            duplicate_check=nodup,
            vendor_stats=None,
        )
        global_codes = {f["flag_code"] for f in global_outlier["flags"]}
        self.assertIn("NEW_VENDOR_NO_HISTORY", global_codes)
        self.assertIn("AMOUNT_OUTLIER_IF", global_codes)
        self.assertIn(global_outlier["level"], {"Medium", "High"})


class TestPipelineOrchestrator(unittest.TestCase):
    """Verify end-to-end analyze_document(), health_check(), AC-5, and NFR-1 latency."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "pipeline_test.db"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_health_check_contract(self) -> None:
        res = health_check(db_path=self.db_path)
        self.assertEqual(res["status"], "success")
        data = res["data"]
        self.assertTrue(data["database_ready"])
        self.assertTrue(data["classifier_loaded"])
        self.assertTrue(data["anomaly_model_loaded"])
        self.assertTrue(data["ocr_ready"])
        self.assertEqual(data["seeded_vendors_count"], 8)

    def test_ac5_samples_duplicates_cold_start_and_latency(self) -> None:
        # Warm health check so first-time model load is separate from per-doc NFR-1 check.
        health_check(db_path=self.db_path)

        # 1. Normal invoice -> Low risk
        t0 = time.perf_counter()
        p1 = (SAMPLES_DIR / "sample_01_normal_invoice.pdf").read_bytes()
        res1 = analyze_document(p1, "sample_01_normal_invoice.pdf", db_path=self.db_path)
        self.assertLessEqual(time.perf_counter() - t0, 15.0)
        self.assertEqual(res1["status"], "success")
        d1 = res1["data"]
        self.assertEqual(d1["classification"]["predicted_class"], "Invoice")
        self.assertEqual(d1["risk"]["level"], "Low")
        self.assertLess(d1["risk"]["score"], 35)
        self.assertIsNotNone(get_document(d1["document_id"], db_path=self.db_path))

        # 2. Exact byte duplicate of normal invoice -> High risk + EXACT_FILE_DUPLICATE
        res1_exact = analyze_document(p1, "reupload_copy.pdf", db_path=self.db_path)
        self.assertEqual(res1_exact["status"], "success")
        exact_codes = {f["flag_code"] for f in res1_exact["data"]["risk"]["flags"]}
        self.assertEqual(res1_exact["data"]["risk"]["level"], "High")
        self.assertIn("EXACT_FILE_DUPLICATE", exact_codes)
        self.assertIn("DUPLICATE_DOC_ID", exact_codes)

        # 3. Pre-seeded duplicate PNG invoice (OCR) -> High risk + DUPLICATE_DOC_ID + V+A+D
        t0 = time.perf_counter()
        p2 = (SAMPLES_DIR / "sample_02_duplicate_invoice.png").read_bytes()
        res2 = analyze_document(p2, "sample_02_duplicate_invoice.png", db_path=self.db_path)
        self.assertLessEqual(time.perf_counter() - t0, 15.0)
        self.assertEqual(res2["status"], "success")
        self.assertEqual(res2["data"]["extraction_source"], "ocr")
        self.assertEqual(res2["data"]["risk"]["level"], "High")
        dup_codes = {f["flag_code"] for f in res2["data"]["risk"]["flags"]}
        self.assertIn("DUPLICATE_DOC_ID", dup_codes)
        self.assertIn("DUPLICATE_VENDOR_AMOUNT_DATE", dup_codes)

        # 4. Outlier invoice (~4.2x average) -> High risk + AMOUNT_OUTLIER_IF
        t0 = time.perf_counter()
        p3 = (SAMPLES_DIR / "sample_03_outlier_invoice.pdf").read_bytes()
        res3 = analyze_document(p3, "sample_03_outlier_invoice.pdf", db_path=self.db_path)
        self.assertLessEqual(time.perf_counter() - t0, 15.0)
        self.assertEqual(res3["data"]["risk"]["level"], "High")
        outlier_codes = {f["flag_code"] for f in res3["data"]["risk"]["flags"]}
        self.assertIn("AMOUNT_OUTLIER_IF", outlier_codes)

        # 5. Receipt (OCR), Contract, Bank Statement -> Low risk
        for fname, expected_cls in (
            ("sample_04_receipt.png", "Receipt"),
            ("sample_05_contract.pdf", "Contract"),
            ("sample_06_bank_statement.pdf", "Bank Statement"),
        ):
            t0 = time.perf_counter()
            res = analyze_document((SAMPLES_DIR / fname).read_bytes(), fname, db_path=self.db_path)
            self.assertLessEqual(time.perf_counter() - t0, 15.0)
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["data"]["classification"]["predicted_class"], expected_cls)
            self.assertEqual(res["data"]["risk"]["level"], "Low")

        # 6. Unseen vendor cold start -> Low + NEW_VENDOR_NO_HISTORY, then 4x outlier -> High
        unseen_normal = _make_digital_invoice_pdf(
            vendor_name="Delta Precision Systems",
            doc_number="DPS-2026-001",
            doc_date="2026-11-29",
            total_amount=9500.0,
            tax_amount=1449.15,
        )
        res_u1 = analyze_document(unseen_normal, "delta_001.pdf", db_path=self.db_path)
        self.assertEqual(res_u1["status"], "success")
        self.assertEqual(res_u1["data"]["risk"]["level"], "Low")
        self.assertEqual(res_u1["data"]["risk"]["vendor_history"]["past_count"], 0)
        self.assertIn(
            "NEW_VENDOR_NO_HISTORY",
            {f["flag_code"] for f in res_u1["data"]["risk"]["flags"]},
        )

        unseen_outlier = _make_digital_invoice_pdf(
            vendor_name="Delta Precision Systems",
            doc_number="DPS-2026-002",
            doc_date="2026-11-30",
            total_amount=42000.0,
            tax_amount=6406.78,
        )
        res_u2 = analyze_document(unseen_outlier, "delta_002.pdf", db_path=self.db_path)
        self.assertEqual(res_u2["status"], "success")
        self.assertEqual(res_u2["data"]["risk"]["level"], "High")
        self.assertEqual(res_u2["data"]["risk"]["vendor_history"]["past_count"], 1)
        self.assertIn(
            "AMOUNT_OUTLIER_IF",
            {f["flag_code"] for f in res_u2["data"]["risk"]["flags"]},
        )

        queued = list_documents(db_path=self.db_path)
        self.assertEqual(len(queued), 9)

    def test_error_envelopes_for_invalid_inputs_and_missing_model(self) -> None:
        err_type = analyze_document(b"plain text", "notes.txt", db_path=self.db_path)
        self.assertEqual(err_type["status"], "error")
        self.assertEqual(err_type["error"]["code"], "INVALID_FILE_TYPE")
        self.assertEqual(err_type["error"]["http_status"], 400)

        err_empty = analyze_document(b"", "empty.pdf", db_path=self.db_path)
        self.assertEqual(err_empty["status"], "error")
        self.assertEqual(err_empty["error"]["code"], "FILE_TOO_LARGE")
        self.assertEqual(err_empty["error"]["http_status"], 400)

        p1 = (SAMPLES_DIR / "sample_01_normal_invoice.pdf").read_bytes()
        missing_model = Path(self.temp_dir.name) / "missing_anomaly.joblib"
        err_model = analyze_document(
            p1,
            "sample_01_normal_invoice.pdf",
            db_path=self.db_path,
            anomaly_model_path=missing_model,
        )
        self.assertEqual(err_model["status"], "error")
        self.assertEqual(err_model["error"]["code"], "MODEL_NOT_READY")
        self.assertEqual(err_model["error"]["http_status"], 500)

        # 422 UNREADABLE_DOCUMENT for corrupted PDF and blank PNG
        err_corrupt = analyze_document(b"%PDF-1.4\nbroken", "broken.pdf", db_path=self.db_path)
        self.assertEqual(err_corrupt["status"], "error")
        self.assertEqual(err_corrupt["error"]["code"], "UNREADABLE_DOCUMENT")
        self.assertEqual(err_corrupt["error"]["http_status"], 422)

        blank_buf = BytesIO()
        Image.new("RGB", (600, 400), color=(255, 255, 255)).save(blank_buf, format="PNG")
        err_blank = analyze_document(blank_buf.getvalue(), "blank.png", db_path=self.db_path)
        self.assertEqual(err_blank["status"], "error")
        self.assertEqual(err_blank["error"]["code"], "UNREADABLE_DOCUMENT")
        self.assertEqual(err_blank["error"]["http_status"], 422)

    def test_independent_doc_id_dup_contract_dup_degraded_health_and_flagged_exclusion(self) -> None:
        # 1. Degraded health_check when model artifacts are missing
        missing = Path(self.temp_dir.name) / "missing.joblib"
        degraded = health_check(
            db_path=self.db_path,
            classifier_model_path=missing,
            anomaly_model_path=missing,
        )
        self.assertEqual(degraded["status"], "success")
        self.assertTrue(degraded["data"]["database_ready"])
        self.assertFalse(degraded["data"]["classifier_loaded"])
        self.assertFalse(degraded["data"]["anomaly_model_loaded"])

        # 2. Independent DUPLICATE_DOC_ID (different bytes, amount, date; matching doc_number)
        p1 = (SAMPLES_DIR / "sample_01_normal_invoice.pdf").read_bytes()
        analyze_document(p1, "sample_01_normal_invoice.pdf", db_path=self.db_path)
        altered_pdf = _make_digital_invoice_pdf(
            vendor_name="Apex Supplies Pvt Ltd",
            doc_number="INV-2026-1041",
            doc_date="2026-12-02",
            total_amount=12100.0,
            tax_amount=1845.76,
        )
        res_dup_id = analyze_document(altered_pdf, "altered_inv.pdf", db_path=self.db_path)
        dup_id_codes = {f["flag_code"] for f in res_dup_id["data"]["risk"]["flags"]}
        self.assertEqual(res_dup_id["data"]["risk"]["level"], "High")
        self.assertIn("DUPLICATE_DOC_ID", dup_id_codes)
        self.assertNotIn("EXACT_FILE_DUPLICATE", dup_id_codes)
        self.assertNotIn("DUPLICATE_VENDOR_AMOUNT_DATE", dup_id_codes)

        # 3. Non-financial exact duplicate (Contract uploaded twice -> High + EXACT_FILE_DUPLICATE)
        contract_bytes = (SAMPLES_DIR / "sample_05_contract.pdf").read_bytes()
        c1 = analyze_document(contract_bytes, "contract_v1.pdf", db_path=self.db_path)
        self.assertEqual(c1["data"]["risk"]["level"], "Low")
        c2 = analyze_document(contract_bytes, "contract_v2.pdf", db_path=self.db_path)
        self.assertEqual(c2["data"]["risk"]["level"], "High")
        self.assertIn(
            "EXACT_FILE_DUPLICATE",
            {f["flag_code"] for f in c2["data"]["risk"]["flags"]},
        )

        # 4. Flagged outlier excluded from baseline statistics
        p3 = (SAMPLES_DIR / "sample_03_outlier_invoice.pdf").read_bytes()
        res_outlier = analyze_document(p3, "outlier.pdf", db_path=self.db_path)
        update_review_status(res_outlier["data"]["document_id"], "Flagged", db_path=self.db_path)
        apex = find_vendor_by_name("Apex Supplies Pvt Ltd", db_path=self.db_path)
        assert apex is not None
        stats_after_flag = get_vendor_baseline_stats(apex["id"], db_path=self.db_path)
        assert stats_after_flag is not None
        self.assertLess(stats_after_flag["max_amount"], 48500.0)

        follow_up_35k = _make_digital_invoice_pdf(
            vendor_name="Apex Supplies Pvt Ltd",
            doc_number="INV-2026-1099",
            doc_date="2026-12-03",
            total_amount=35000.0,
            tax_amount=5338.98,
        )
        res_35k = analyze_document(follow_up_35k, "follow_up_35k.pdf", db_path=self.db_path)
        self.assertEqual(res_35k["data"]["risk"]["level"], "High")
        self.assertIn(
            "AMOUNT_OUTLIER_IF",
            {f["flag_code"] for f in res_35k["data"]["risk"]["flags"]},
        )


class TestEvaluationNotebookMilestone4(unittest.TestCase):
    """Verify the extended evaluation notebook includes Isolation Forest outputs."""

    def test_notebook_has_anomaly_evaluation_outputs(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "model_evaluation.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)

        image_cells = 0
        for idx, cell in enumerate(code_cells):
            outputs = cell.get("outputs", [])
            self.assertGreater(len(outputs), 0, f"Code cell {idx} has no outputs")
            for out in outputs:
                self.assertNotEqual(out.get("output_type"), "error", f"Error in cell {idx}: {out}")
                if "image/png" in out.get("data", {}):
                    image_cells += 1
        self.assertGreaterEqual(image_cells, 2)


if __name__ == "__main__":
    unittest.main()
