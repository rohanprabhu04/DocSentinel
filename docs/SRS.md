# Software Requirements Specification (SRS) — DocSentinel (Phase 1)

**Project Title:** Automated Enterprise Document Classification and Risk Detection (DocSentinel)  
**Phase:** Phase 1 (College Mini Project MVP)  
**Date:** December 6, 2026  

---

## 1. Project Overview
**DocSentinel (Phase 1)** is an automated enterprise document intelligence web application built in Python. It ingests individual unstructured documents (PDFs and images), applies visual preprocessing and Optical Character Recognition (OCR), classifies each document into a business category using Machine Learning (ML), extracts key financial fields, and computes an explainable ML-backed risk score to flag potential duplicates or financial anomalies. Phase 1 focuses on a reliable single-document processing pipeline and an interactive web review interface, establishing the foundation for a broader Phase 2 autonomous platform.

## 2. Problem Statement
Enterprises process large volumes of unstructured financial and operational documents across inconsistent vendor layouts. Manual sorting, data entry, and verification are slow, error-prone, and vulnerable to fraud such as duplicate invoicing and inflated billing. Legacy template-based OCR tools fail when document formats vary or scans are skewed, and standard digitization tools lack automated risk assessment against historical vendor behavior. DocSentinel addresses this gap with a template-free ML classification pipeline coupled with an explainable anomaly and duplicate detection engine.

## 3. Objectives
1. Preprocess uploaded PDFs and images to improve text legibility prior to OCR.
2. Extract clean text using pure-Python OCR and PDF parsing without external OS binary dependencies.
3. Train and integrate a supervised multi-class ML classifier to categorize documents into 4 predefined enterprise classes with confidence scores.
4. Extract core structured fields from financial documents (focused on Invoices and Receipts).
5. Compute an ML-based anomaly/risk score (using historical vendor transaction patterns) combined with duplicate detection, presenting clear reasons for every flagged document.
6. Provide an interactive all-Python web UI for live single-document testing and an evaluation notebook reporting classification metrics (accuracy, precision, recall, F1-score, and confusion matrix).

## 4. Target Audience
* **Primary Users:** Accounts Payable (AP) / Finance Clerks and Internal Auditors / Compliance Reviewers in small-to-mid-sized enterprises who verify incoming documents before payment approval.
* **Academic Evaluators (Demo Context):** Faculty guides and project examiners reviewing live system functionality and ML evaluation results.

## 5. User Roles and Permissions
* **Reviewer / Operator (Default Single Role — No Authentication in Phase 1):**
  * **Permissions:** Upload single documents, view extracted text and fields, inspect classification confidence and risk breakdown, view seeded and processed transaction history, and mark a processed document's review status as `Approved` or `Flagged`.
* **Admin / Developer (Offline ML Role):**
  * **Permissions:** Prepare datasets, retrain classification and anomaly detection models, and inspect evaluation notebooks outside the web UI.

## 6. Functional Requirements
* **FR-1 Document Ingestion & Preprocessing:** The system shall accept single-file uploads in `PDF`, `PNG`, `JPG`, and `JPEG` formats (up to 10 MB and up to 5 pages per PDF). For image inputs or scanned PDF pages, it shall apply preprocessing (grayscale conversion, noise reduction/thresholding, and skew/orientation handling where applicable).
* **FR-2 Text Extraction:** The system shall extract embedded text from digital PDFs and apply OCR to image-based documents and scanned PDFs to produce normalized raw text.
* **FR-3 Document Classification:** The system shall vectorize extracted text and classify the document into one of 4 predefined classes (`Invoice`, `Receipt`, `Contract`, `Bank Statement`), returning the predicted class and confidence score. Low-confidence results shall be explicitly indicated.
* **FR-4 Key Entity Extraction:** For `Invoice` and `Receipt` documents, the system shall extract key structured fields: **Vendor/Merchant Name**, **Document/Invoice ID**, **Date**, and **Total Amount** (plus **Tax** when detected). For `Contract` and `Bank Statement` documents, it shall display basic extracted text summary and metadata.
* **FR-5 Risk & Anomaly Detection:** The system shall evaluate extracted financial parameters against historical vendor transaction data (including both pre-seeded vendor baselines and locally persisted processed uploads) using:
  * An **ML anomaly detection model** (e.g., Isolation Forest) assessing transaction and amount deviations relative to historical vendor patterns.
  * **Duplicate checks** detecting matching Document/Invoice IDs or matching Vendor + Amount + Date combinations.
  * Output of a normalized **Risk Score (0–100)**, **Risk Level (`Low` / `Medium` / `High`)**, and **human-readable explanation flags**.
* **FR-6 Web Interface & Review Queue:** The web application shall display the uploaded document preview, predicted class and confidence, extracted fields, risk score and reason flags, and allow the user to mark the document as `Approved` or `Flagged` in a local persisted log.
* **FR-7 Offline Model Evaluation:** A reproducible evaluation notebook/script shall generate precision, recall, F1-score, and a confusion matrix on a held-out test split.

## 7. Non-Functional Requirements
* **NFR-1 Performance:** Single-document end-to-end processing (preprocessing + OCR + classification + extraction + risk scoring) should complete within **<= 10–15 seconds** on a standard laptop or college PC CPU.
* **NFR-2 Usability:** The web UI shall support a clear, single-page upload-and-inspect workflow understandable without technical training.
* **NFR-3 Reliability & Graceful Degradation:** Unreadable, empty, unsupported, or corrupted files shall return clear user-facing error messages rather than crashing the application; missing extracted fields shall be marked as `Not Detected` and reflected conservatively in risk flags.
* **NFR-4 Portability & Setup Simplicity:** All runtime dependencies shall be installable via `pip` inside a standard Python environment on Windows without requiring external OS binaries (e.g., no system-wide Tesseract or Poppler installation).
* **NFR-5 Explainability:** Every `Medium` or `High` risk score must be accompanied by at least one explicit reason (e.g., *"Anomalous amount vs. vendor history"* or *"Duplicate Invoice ID found"*).

## 8. Core Features (Categorized)

### Must Have (MVP)
* **F1. Single-Document Upload & Preprocessing:** Upload 1 PDF or image and prepare it cleanly for text extraction.
* **F2. Text Extraction / OCR Pipeline:** Pure-Python extraction of text from digital PDFs and scanned images.
* **F3. 4-Class ML Document Classifier:** Trained text classifier returning predicted class (`Invoice`, `Receipt`, `Contract`, `Bank Statement`) and confidence score.
* **F4. Core Financial Field Extraction:** Extraction of Vendor Name, Document ID, Date, and Total Amount on Invoices and Receipts.
* **F5. ML Anomaly + Duplicate Risk Engine:** Isolation Forest anomaly scoring against historical vendor data combined with duplicate detection, producing Risk Score (0–100), Risk Level, and clear reason flags.
* **F6. Interactive Web Dashboard:** Live upload panel, document preview, classification and extraction results, and risk breakdown card.
* **F7. Offline Evaluation Metrics:** Jupyter notebook showing classifier confusion matrix and precision, recall, and F1-score.

### Should Have
* **F8. Persistent Processed Log & Review Actions:** Ability to mark uploaded documents as `Approved` or `Flagged` and store processed records locally so subsequent uploads check against newly submitted documents as well as seeded history.
* **F9. Vendor History Context View:** Display the matched vendor's historical average/range alongside the current invoice amount to visually justify anomaly flags during the demo.
* **F10. Built-in Sample Documents:** Preloaded sample test files (normal invoice, duplicate invoice, high-amount anomaly, non-invoice document) accessible in the UI or repository for fast, reliable demoing.

## 9. Optional Features

### Nice to Have (Only If Time Permits After MVP Freeze)
* **F11. Inline Field Correction:** Allowing the reviewer to manually edit an OCR-misread field (e.g., Total Amount) and re-run risk scoring.
* **F12. Summary Analytics Tab:** Simple counts and charts of processed documents by category and risk level.
* **F13. Batch Upload:** Processing multiple documents in one upload action.

### Explicitly Out of Scope (Deferred to Phase 2)
* User authentication and multi-tenant role-based access control (RBAC).
* Vision Transformers, multimodal deep-learning layout parsing, handwriting recognition, RAG policy chatbots, and multi-agent AI workflows.
* Live external ERP or accounting software integration.

## 10. System Constraints
* **Timeline:** Must be completed, tested, and demo-ready within **2 days (48 hours)**.
* **Team Size:** 2 developers (1 Frontend/UI in Python, 1 Backend/ML).
* **Hardware:** Must run smoothly on a local laptop or college lab PC (CPU-only assumed; no dedicated GPU required).
* **Environment:** Windows-compatible, pure-`pip` Python stack; all-Python web framework; offline/local execution preferred so the live demo does not depend on external APIs or unstable internet.
* **Processing Unit:** Single-document upload flow (`PDF`, `PNG`, `JPG`, `JPEG`; `<= 10 MB`, `<= 5 pages` per PDF).

## 11. Assumptions and Dependencies
* **Historical Transaction Data:** Because public OCR datasets lack multi-month vendor fraud labels, risk detection depends on a realistic **seeded historical transaction dataset** (with known vendor baselines) for training and baseline comparison, updated locally as new documents are processed.
* **Classification Training Data:** A compact, curated dataset (public and/or hybrid varied synthetic documents) across the 4 classes will be sourced/created for training and testing.
* **Language & Quality:** Input documents are assumed to be primarily in **English** and machine-printed (handwritten documents are out of scope for Phase 1).
* **Runtime:** Python 3.x installed locally with `pip` internet access during initial setup.

## 12. Acceptance Criteria for Core Features
* **AC-1 (Upload & Preprocessing - F1):** Uploading a valid `PDF`, `PNG`, `JPG`, or `JPEG` within size/page limits succeeds without error; uploading an unsupported file type, oversized file, or corrupted file displays a clear validation message without crashing.
* **AC-2 (Text Extraction - F2):** Digital PDFs yield accurate text, and reasonably legible scanned images/PDFs yield readable text containing key header and total tokens within the target latency (`<= 15s`).
* **AC-3 (Document Classification - F3):** Given a held-out test set across the 4 document classes (`Invoice`, `Receipt`, `Contract`, `Bank Statement`), the classifier achieves solid multi-class separation (`>= 85%` macro-F1 on the test split) and displays both predicted label and confidence percentage in the UI.
* **AC-4 (Entity Extraction - F4):** On standard sample invoices and receipts, the extractor correctly populates **Vendor Name**, **Document ID**, **Date**, and **Total Amount** (or explicitly labels missing items as `Not Detected`).
* **AC-5 (Risk & Anomaly Detection - F5):**
  * Uploading a **normal** invoice within a vendor's historical range produces a `Low` risk score.
  * Uploading a **duplicate** invoice (matching ID or Vendor + Amount + Date against seeded or previously uploaded records) produces a `High` risk score with an explicit duplicate flag.
  * Uploading an invoice with an **extreme amount outlier** relative to vendor history triggers an anomaly flag from the ML model and elevates the risk level (`Medium` or `High`).
* **AC-6 (Web Dashboard - F6):** A user can complete a full upload-to-review cycle in the browser for 1 document at a time and clearly see document preview, predicted class, extracted fields, risk score, and risk reasons on one screen.
* **AC-7 (Evaluation Notebook - F7):** Running the evaluation notebook outputs a printed classification report (precision, recall, F1-score) and a rendered confusion matrix for the trained classifier.
