"""Milestone 3 verification tests for classifier, entity extractor, and evaluation notebook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.extractor as extractor_mod
from scripts.train_models import train_classifier
from src.classifier import (
    classify_document,
    clear_classifier_cache,
    is_classifier_ready,
)
from src.config import (
    CLASSIFIER_MODEL_PATH,
    DEFAULT_CURRENCY,
    LOW_CONFIDENCE_THRESHOLD,
    SAMPLES_DIR,
    UNCERTAIN_CLASS,
    DocSentinelError,
)
from src.extractor import extract_entities
from src.ingestion import validate_and_ingest
from src.ocr_engine import extract_document_text, get_ocr_engine


class TestClassifierTrainingAndInference(unittest.TestCase):
    """Verify classifier training metrics, inference predictions, and error handling."""

    def test_classifier_is_ready_and_missing_model_raises(self) -> None:
        self.assertTrue(CLASSIFIER_MODEL_PATH.exists())
        self.assertTrue(is_classifier_ready())

        missing = Path(tempfile.gettempdir()) / "nonexistent_doc_classifier_12345.joblib"
        self.assertFalse(is_classifier_ready(model_path=missing))
        with self.assertRaises(DocSentinelError) as ctx:
            classify_document("TAX INVOICE #INV-1001 Total INR 500.00", model_path=missing)
        self.assertEqual(ctx.exception.code, "MODEL_NOT_READY")
        self.assertEqual(ctx.exception.http_status, 500)

        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt_path = Path(tmpdir) / "corrupt.joblib"
            corrupt_path.write_bytes(b"not-a-valid-joblib-artifact")
            clear_classifier_cache()
            self.assertFalse(is_classifier_ready(model_path=corrupt_path))
            with self.assertRaises(DocSentinelError) as ctx_corrupt:
                classify_document("TAX INVOICE #INV-1001", model_path=corrupt_path)
            self.assertEqual(ctx_corrupt.exception.code, "MODEL_NOT_READY")

    def test_retrain_achieves_target_macro_f1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "doc_classifier.joblib"
            metrics = train_classifier(output_path=out_path)
            self.assertTrue(out_path.exists())
            self.assertGreaterEqual(metrics["macro_f1"], 0.85)
            self.assertGreaterEqual(metrics["accuracy"], 0.85)

    def test_four_class_and_low_confidence_predictions(self) -> None:
        samples = {
            "Invoice": (
                "TAX INVOICE\nInvoice Number: INV-2026-3310\nSupplier: Orion Industrial Supplies\n"
                "Invoice Date: 2026-10-14\nSubtotal: INR 12,000.00\nGST (18%): INR 2,160.00\n"
                "Total Amount Due: INR 14,160.00"
            ),
            "Receipt": (
                "PAYMENT RECEIPT\nMerchant: Metro Office Mart\nReceipt No: RCP-4412\n"
                "Date: 2026-10-18\nSticky Notes INR 240.00\nTotal Paid: INR 283.20\n"
                "Paid via UPI - Thank you for shopping with us!"
            ),
            "Contract": (
                "MASTER SERVICES AGREEMENT\nAgreement Reference: MSA-2026-991\n"
                "Effective Date: 2026-09-01\nTerm and Termination: 24 months with 60 days notice.\n"
                "Confidentiality and Governing Law clauses. IN WITNESS WHEREOF."
            ),
            "Bank Statement": (
                "HDFC COMMERCIAL BANK - ACCOUNT STATEMENT\nAccount Number: XXXX-XXXX-4821\n"
                "Opening Balance: INR 250,000.00\n2026-10-05 | NEFT CREDIT | Credit: 45,000.00\n"
                "Closing Balance: INR 295,000.00"
            ),
        }
        for expected_cls, text in samples.items():
            res = classify_document(text)
            self.assertEqual(res["predicted_class"], expected_cls)
            self.assertFalse(res["low_confidence"])
            self.assertGreaterEqual(res["confidence"], LOW_CONFIDENCE_THRESHOLD)

        blank_res = classify_document("   ")
        self.assertEqual(blank_res["predicted_class"], UNCERTAIN_CLASS)
        self.assertTrue(blank_res["low_confidence"])
        self.assertEqual(blank_res["confidence"], 0.0)

        unrelated_res = classify_document(
            "The quick brown fox jumps over the lazy dog in the sunny park on Tuesday."
        )
        self.assertEqual(unrelated_res["predicted_class"], UNCERTAIN_CLASS)
        self.assertTrue(unrelated_res["low_confidence"])
        self.assertLess(unrelated_res["confidence"], LOW_CONFIDENCE_THRESHOLD)
        self.assertIn(unrelated_res["top_class"], {"Invoice", "Receipt", "Contract", "Bank Statement"})


class TestEntityExtractor(unittest.TestCase):
    """Verify Regex + spaCy extraction on all 6 demo samples and edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ocr_engine = get_ocr_engine()

    def test_all_six_demo_samples_end_to_end(self) -> None:
        expected_samples = {
            "sample_01_normal_invoice.pdf": {
                "class": "Invoice",
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-1041",
                "date": "2026-11-20",
                "total_amount": 11800.0,
                "tax_amount": 1800.0,
                "currency": "INR",
            },
            "sample_02_duplicate_invoice.png": {
                "class": "Invoice",
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-0988",
                "date": "2026-10-19",
                "total_amount": 12450.0,
                "tax_amount": 1899.15,
                "currency": "INR",
            },
            "sample_03_outlier_invoice.pdf": {
                "class": "Invoice",
                "vendor_name": "Apex Supplies Pvt Ltd",
                "document_number": "INV-2026-1042",
                "date": "2026-11-28",
                "total_amount": 48500.0,
                "tax_amount": 7398.31,
                "currency": "INR",
            },
            "sample_04_receipt.png": {
                "class": "Receipt",
                "vendor_name": "Metro Office Mart",
                "document_number": "RCP-2026-209",
                "date": "2026-11-22",
                "total_amount": 1450.0,
                "tax_amount": 221.19,
                "currency": "INR",
            },
            "sample_05_contract.pdf": {
                "class": "Contract",
                "vendor_name": None,
                "document_number": None,
                "date": None,
                "total_amount": None,
                "tax_amount": None,
                "currency": DEFAULT_CURRENCY,
            },
            "sample_06_bank_statement.pdf": {
                "class": "Bank Statement",
                "vendor_name": None,
                "document_number": None,
                "date": None,
                "total_amount": None,
                "tax_amount": None,
                "currency": DEFAULT_CURRENCY,
            },
        }

        for fname, exp in expected_samples.items():
            ingested = validate_and_ingest((SAMPLES_DIR / fname).read_bytes(), fname)
            text_res = extract_document_text(ingested, ocr_engine=self.ocr_engine)
            clf = classify_document(text_res["normalized_text"])
            self.assertEqual(clf["predicted_class"], exp["class"], f"Class mismatch on {fname}")
            self.assertFalse(clf["low_confidence"], f"Unexpected low confidence on {fname}")

            fields = extract_entities(text_res["normalized_text"], clf["predicted_class"])
            for key in ("vendor_name", "document_number", "date", "total_amount", "tax_amount", "currency"):
                self.assertEqual(fields[key], exp[key], f"{fname} field '{key}' mismatch")

    def test_date_formats_currency_noise_and_spacy_org_fallback(self) -> None:
        noisy_usd_invoice = (
            "Northstar Industrial Corp\n"
            "Bill To: Meridian Enterprises Pvt Ltd\n"
            "COMMERCIAL INVOICE #BILL-2026-7721\n"
            "Date of Issue :  15-Nov-2026 | Payment Due: 15-Dec-2026\n"
            "Subtotal - USD 1,000.00\n"
            "Tax Amount - USD 180.00\n"
            "Grand Total Payable - USD 1,180.00\n"
        )
        fields = extract_entities(noisy_usd_invoice, "Invoice")
        self.assertEqual(fields["vendor_name"], "Northstar Industrial Corp")
        self.assertEqual(fields["document_number"], "BILL-2026-7721")
        self.assertEqual(fields["date"], "2026-11-15")
        self.assertEqual(fields["total_amount"], 1180.0)
        self.assertEqual(fields["tax_amount"], 180.0)
        self.assertEqual(fields["currency"], "USD")

    def test_missing_fields_and_subtotal_not_confused_with_total(self) -> None:
        partial_receipt = (
            "CASH RECEIPT\n"
            "Due  Date: 30/08/2026\n"
            "Date: 05/08/2026\n"
            "Sub-total: Rs. 500.00\n"
            "Sub  Total: Rs. 500.00\n"
            "Thank you!"
        )
        fields = extract_entities(partial_receipt, "Receipt")
        self.assertIsNone(fields["vendor_name"])
        self.assertIsNone(fields["document_number"])
        self.assertEqual(fields["date"], "2026-08-05")
        self.assertIsNone(fields["total_amount"])
        self.assertIsNone(fields["tax_amount"])
        self.assertEqual(fields["currency"], "INR")

    def test_uncommad_amounts_percentage_tax_and_date_after_total(self) -> None:
        uncommad_invoice = (
            "TAX INVOICE\n"
            "Vendor: Apex Supplies Pvt Ltd\n"
            "Invoice Number: INV-2026-5001\n"
            "Date: 2026-11-29\n"
            "GST: 18%\n"
            "Total Amount: INR 12450.00.\n"
        )
        fields = extract_entities(uncommad_invoice, "Invoice")
        self.assertEqual(fields["total_amount"], 12450.0)
        self.assertIsNone(fields["tax_amount"])

        integer_uncommad = "INVOICE\nVendor: Acme Corp\nTotal: INR 1450\n"
        self.assertEqual(extract_entities(integer_uncommad, "Invoice")["total_amount"], 1450.0)

        date_after_total = "INVOICE\nVendor: Acme Corp\nTotal:\n2026-11-20\n"
        date_fields = extract_entities(date_after_total, "Invoice")
        self.assertIsNone(date_fields["total_amount"])
        self.assertEqual(date_fields["date"], "2026-11-20")

    def test_spacy_model_missing_error_and_graceful_fallback(self) -> None:
        original_nlp = extractor_mod._NLP_INSTANCE
        extractor_mod._NLP_INSTANCE = None
        try:
            with patch("src.extractor.spacy.load", side_effect=OSError("missing model")):
                with self.assertRaises(DocSentinelError) as ctx:
                    extractor_mod.get_nlp()
                self.assertEqual(ctx.exception.code, "MODEL_NOT_READY")

                fields = extract_entities(
                    "Northstar Corp\nINVOICE #INV-900\nTotal: INR 950.00",
                    "Invoice",
                )
                self.assertIsNone(fields["vendor_name"])
                self.assertEqual(fields["total_amount"], 950.0)
        finally:
            extractor_mod._NLP_INSTANCE = original_nlp


class TestEvaluationNotebook(unittest.TestCase):
    """Verify the Milestone 3 evaluation notebook ran cleanly with saved outputs."""

    def test_notebook_executed_without_errors(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "model_evaluation.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)

        has_image_output = False
        for idx, cell in enumerate(code_cells):
            outputs = cell.get("outputs", [])
            self.assertGreater(len(outputs), 0, f"Code cell {idx} has no executed outputs")
            for out in outputs:
                self.assertNotEqual(out.get("output_type"), "error", f"Error in cell {idx}: {out}")
                data = out.get("data", {})
                if "image/png" in data:
                    has_image_output = True
        self.assertTrue(has_image_output, "Expected rendered confusion matrix plot in notebook")


if __name__ == "__main__":
    unittest.main()
