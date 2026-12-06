# Technical Architecture — DocSentinel (Phase 1)

**Project:** Automated Enterprise Document Classification and Risk Detection (DocSentinel)  
**Tech Stack:** Streamlit, PyMuPDF, OpenCV / Pillow, RapidOCR, spaCy + Regex, scikit-learn, SQLite, Jupyter Notebook  
**Related Docs:** [SRS.md](./SRS.md) | [API.md](./API.md)

---

## 1. High-Level Architecture Diagram

DocSentinel works like an **assembly line with 5 stations** inside a single Python application. Instead of running separate servers, the Streamlit web interface calls the backend pipeline directly in memory so the app is fast, easy to run on a laptop, and free of setup friction.

```mermaid
flowchart LR
    U["User Browser"] -->|"Upload 1 PDF or Image"| UI["Streamlit Web App (Presentation Layer)"]
    UI -->|"File Bytes"| ING["1. Ingestion & Preprocessing (PyMuPDF + OpenCV/Pillow)"]
    ING -->|"Digital Text or Cleaned Images"| OCR["2. Text Extraction (PyMuPDF Text / RapidOCR)"]
    OCR -->|"Normalized Text"| CLF["3. Document Classifier (TF-IDF + LinearSVC/LogReg)"]
    OCR -->|"Raw Text"| EXT["4. Entity Extractor (spaCy NER + Regex)"]
    CLF -->|"Doc Class + Confidence"| RISK["5. Risk Engine (Duplicate Check + Isolation Forest)"]
    EXT -->|"Vendor, ID, Date, Total"| RISK
    DB[("SQLite Database (Vendors, Docs, History, Flags)")] <-->|"Lookup Baseline & Save Result"| RISK
    UI <-->|"Read Queue & Update Review Status"| DB
    RISK -->|"Score + Level + Flags"| UI
```

### How Data Flows Step-by-Step
1. **Upload:** The user uploads one `PDF`, `PNG`, `JPG`, or `JPEG` file in the browser.
2. **Ingestion & Text Extraction:** `PyMuPDF` checks whether an uploaded PDF already contains selectable digital text. If it does, text is read instantly; if it is a scanned PDF or image, `OpenCV`/`Pillow` cleans the image and `RapidOCR` extracts the text.
3. **Classification:** A trained `scikit-learn` TF-IDF classifier predicts whether the document is an `Invoice`, `Receipt`, `Contract`, or `Bank Statement`, along with a confidence score.
4. **Entity Extraction:** For `Invoice` and `Receipt` documents, `Regex` rules and `spaCy` Named Entity Recognition extract key fields (`Vendor Name`, `Document ID`, `Date`, `Total Amount`, and `Tax`).
5. **Risk & Anomaly Detection:** The Risk Engine checks the local `SQLite` database for duplicate invoices and runs a trained `IsolationForest` model against historical vendor amounts to generate a `0–100` risk score, a risk band (`Low`, `Medium`, `High`), and human-readable explanation flags.
6. **Review:** The Streamlit dashboard displays the page preview, extracted fields, risk score, and flags, allowing the user to mark the document as `Approved` or `Flagged`.

---

## 2. Component-Level Architecture

Each responsibility is isolated in its own Python module so Frontend (`app.py`) and Backend/ML (`src/`) stay cleanly separated:

| Component | Location | Responsibility | Inputs -> Outputs |
| :--- | :--- | :--- | :--- |
| **Web Presentation Layer** | `app.py` | Renders the upload widget, document preview, classification badge, extracted fields table, risk gauge, explanation flags, and review log. Uses Streamlit caching so models and OCR load once at startup. | User file upload & review clicks -> Rendered UI & persisted review updates |
| **Pipeline Orchestrator** | `src/pipeline.py` | Coordinates the end-to-end `analyze_document` flow across all backend modules and returns a single unified response dictionary. | File bytes + filename -> Structured analysis dictionary |
| **Ingestion & Preprocessor** | `src/ingestion.py` | Validates file extension, magic bytes, file size (`<= 10 MB`), and PDF page count (`<= 5`). Converts scanned PDF pages to images (`PyMuPDF`) and applies grayscale, denoising, thresholding, and skew correction (`OpenCV`/`Pillow`). | Raw file bytes -> Validated metadata, preview images, digital text or cleaned page images |
| **OCR & Text Normalizer** | `src/ocr_engine.py` | Reads embedded digital text from PDFs or runs `RapidOCR` on cleaned page images, then normalizes whitespace and line breaks. | Digital text or cleaned images -> Raw text + normalized text + extraction source |
| **ML Document Classifier** | `src/classifier.py` | Loads `models/doc_classifier.joblib` and predicts one of 4 document classes plus a calibrated probability/confidence score. Flags low-confidence predictions (`< 0.60`). | Normalized text -> Predicted class, confidence (`0.0–1.0`), low-confidence indicator |
| **Entity Extractor** | `src/extractor.py` | Applies `Regex` patterns (Document/Invoice ID, dates, totals, tax, currency) and `spaCy` (`en_core_web_sm`) NER (`ORG`) to extract structured fields for financial documents. | Raw text + predicted class -> Extracted field dictionary |
| **Risk & Anomaly Engine** | `src/risk_engine.py` | Executes duplicate checks (exact file hash, matching Doc ID, matching Vendor + Amount + Date) and scores numerical features with `models/anomaly_model.joblib` (`IsolationForest`) against vendor history. | Extracted fields + classification + vendor baseline -> Risk score (`0–100`), risk level, explanation flags |
| **Database Layer** | `src/database.py` | Creates and initializes `data/docsentinel.db`, seeds initial vendor history on first launch, queries baselines/duplicates, saves processed documents, and updates review status. | Structured records & queries -> SQLite rows & summary stats |
| **Offline Training & Eval** | `scripts/` & `notebooks/` | Prepares the 4-class training corpus and seeded vendor dataset, trains/saves `.joblib` models, and generates precision, recall, F1-score, and confusion matrices in Jupyter. | Source/synthetic datasets -> `.joblib` artifacts & evaluation plots |

---

## 3. Database Schema (SQLite)

DocSentinel uses **4 normalized tables** stored in `data/docsentinel.db`. On initial startup, `vendors` and `historical_transactions` are automatically seeded from baseline data so anomaly scoring and duplicate detection work immediately.

### Table 1: `vendors`
Stores canonical vendor identities so minor formatting variations (e.g., `"Apex Supplies Pvt Ltd"` vs. `"Apex Supplies Pvt. Ltd."`) resolve to the same vendor baseline.

| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique internal vendor ID |
| `name` | `TEXT` | `NOT NULL` | Display name of the vendor |
| `normalized_name` | `TEXT` | `NOT NULL UNIQUE` | Lowercase, punctuation-stripped canonical name |
| `created_at` | `TEXT` | `NOT NULL` | ISO-8601 creation timestamp |

### Table 2: `documents`
Stores every processed upload, its classification, extracted fields, computed risk result, and reviewer decision.

| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `TEXT` | `PRIMARY KEY` | UUID identifier for the processed document |
| `filename` | `TEXT` | `NOT NULL` | Sanitized original filename |
| `file_hash` | `TEXT` | `NOT NULL` | SHA-256 digest of uploaded file bytes |
| `file_type` | `TEXT` | `NOT NULL`, `CHECK (file_type IN ('pdf', 'png', 'jpg', 'jpeg'))` | Validated document extension |
| `file_size_bytes` | `INTEGER` | `NOT NULL`, `CHECK (file_size_bytes > 0 AND file_size_bytes <= 10485760)` | Upload size in bytes (max 10 MB) |
| `page_count` | `INTEGER` | `NOT NULL DEFAULT 1`, `CHECK (page_count >= 1 AND page_count <= 5)` | Number of processed pages |
| `extraction_source` | `TEXT` | `NOT NULL`, `CHECK (extraction_source IN ('digital_pdf', 'ocr', 'hybrid'))` | Text extraction method used |
| `raw_text` | `TEXT` | Nullable | Extracted document text |
| `predicted_class` | `TEXT` | `NOT NULL`, `CHECK (predicted_class IN ('Invoice', 'Receipt', 'Contract', 'Bank Statement', 'Uncertain'))` | ML classifier output |
| `classification_confidence` | `REAL` | `NOT NULL`, `CHECK (classification_confidence >= 0.0 AND classification_confidence <= 1.0)` | Classifier confidence score |
| `vendor_id` | `INTEGER` | `FOREIGN KEY (vendor_id) REFERENCES vendors(id) ON DELETE SET NULL`, Nullable | Matched vendor record |
| `extracted_vendor_name` | `TEXT` | Nullable | Extracted vendor/merchant name |
| `extracted_doc_number` | `TEXT` | Nullable | Extracted Invoice / Receipt / Reference number |
| `extracted_date` | `TEXT` | Nullable | Normalized `YYYY-MM-DD` document date |
| `extracted_total_amount` | `REAL` | Nullable | Extracted total amount |
| `extracted_tax_amount` | `REAL` | Nullable | Extracted tax amount if detected |
| `currency` | `TEXT` | `DEFAULT 'INR'` | Currency code |
| `risk_score` | `INTEGER` | `NOT NULL`, `CHECK (risk_score >= 0 AND risk_score <= 100)` | Normalized risk score |
| `risk_level` | `TEXT` | `NOT NULL`, `CHECK (risk_level IN ('Low', 'Medium', 'High'))` | Risk band (`0–34 Low`, `35–69 Medium`, `70–100 High`) |
| `review_status` | `TEXT` | `NOT NULL DEFAULT 'Pending'`, `CHECK (review_status IN ('Pending', 'Approved', 'Flagged'))` | Reviewer action status |
| `reviewed_at` | `TEXT` | Nullable | ISO-8601 timestamp when review status changed |
| `created_at` | `TEXT` | `NOT NULL` | ISO-8601 upload timestamp |

### Table 3: `historical_transactions`
Stores pre-seeded baseline transactions alongside newly uploaded Invoices and Receipts for vendor statistics, Isolation Forest scoring, and duplicate detection.

| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique transaction ID |
| `vendor_id` | `INTEGER` | `NOT NULL`, `FOREIGN KEY (vendor_id) REFERENCES vendors(id) ON DELETE CASCADE` | Owning vendor |
| `source_document_id` | `TEXT` | `FOREIGN KEY (source_document_id) REFERENCES documents(id) ON DELETE SET NULL`, Nullable | Linked `documents.id` (`NULL` for pre-seeded rows) |
| `doc_number` | `TEXT` | Nullable | Invoice or Receipt identifier |
| `doc_type` | `TEXT` | `NOT NULL`, `CHECK (doc_type IN ('Invoice', 'Receipt'))` | Financial document type |
| `transaction_date` | `TEXT` | `NOT NULL` | Transaction date (`YYYY-MM-DD`) |
| `total_amount` | `REAL` | `NOT NULL`, `CHECK (total_amount >= 0.0)` | Monetary amount |
| `is_seeded` | `INTEGER` | `NOT NULL DEFAULT 0`, `CHECK (is_seeded IN (0, 1))` | `1` for baseline seed data, `0` for uploaded records |
| `created_at` | `TEXT` | `NOT NULL` | Record creation timestamp |

### Table 4: `risk_flags`
Stores individual explainable reasons contributing to a document's risk score.

| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique flag ID |
| `document_id` | `TEXT` | `NOT NULL`, `FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE` | Parent document |
| `flag_code` | `TEXT` | `NOT NULL` | Code such as `DUPLICATE_DOC_ID`, `EXACT_FILE_DUPLICATE`, `AMOUNT_OUTLIER_IF`, `MISSING_KEY_FIELDS` |
| `severity` | `TEXT` | `NOT NULL`, `CHECK (severity IN ('Low', 'Medium', 'High'))` | Severity of this signal |
| `message` | `TEXT` | `NOT NULL` | Human-readable explanation rendered in the dashboard |
| `created_at` | `TEXT` | `NOT NULL` | Flag timestamp |

### Relationships & Indexes
* **One-to-Many:** `vendors` -> `historical_transactions`; `vendors` -> `documents`; `documents` -> `risk_flags`.
* **Optional One-to-One:** `documents` -> `historical_transactions` (created when an uploaded document is an `Invoice` or `Receipt` with valid extracted financial fields).
* **Indexes:** Created on `documents(file_hash)`, `historical_transactions(vendor_id, doc_number)`, and `historical_transactions(vendor_id, total_amount, transaction_date)` to keep duplicate lookups fast.

---

## 4. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    VENDORS ||--o{ DOCUMENTS : "is_extracted_in"
    VENDORS ||--o{ HISTORICAL_TRANSACTIONS : "has_history"
    DOCUMENTS ||--o| HISTORICAL_TRANSACTIONS : "logs_transaction"
    DOCUMENTS ||--o{ RISK_FLAGS : "triggers"

    VENDORS {
        INTEGER id PK
        TEXT name
        TEXT normalized_name UK
        TEXT created_at
    }

    DOCUMENTS {
        TEXT id PK
        TEXT filename
        TEXT file_hash
        TEXT file_type
        INTEGER file_size_bytes
        INTEGER page_count
        TEXT extraction_source
        TEXT raw_text
        TEXT predicted_class
        REAL classification_confidence
        INTEGER vendor_id FK
        TEXT extracted_vendor_name
        TEXT extracted_doc_number
        TEXT extracted_date
        REAL extracted_total_amount
        REAL extracted_tax_amount
        TEXT currency
        INTEGER risk_score
        TEXT risk_level
        TEXT review_status
        TEXT reviewed_at
        TEXT created_at
    }

    HISTORICAL_TRANSACTIONS {
        INTEGER id PK
        INTEGER vendor_id FK
        TEXT source_document_id FK
        TEXT doc_number
        TEXT doc_type
        TEXT transaction_date
        REAL total_amount
        INTEGER is_seeded
        TEXT created_at
    }

    RISK_FLAGS {
        INTEGER id PK
        TEXT document_id FK
        TEXT flag_code
        TEXT severity
        TEXT message
        TEXT created_at
    }
```

---

## 5. API Interface Overview

In Phase 1, the Streamlit UI calls the Python service functions in `src/pipeline.py` and `src/database.py` **in-process** to avoid multi-server setup overhead. Each service operation is formally specified with matching REST endpoints, payloads, and JSON response schemas in [API.md](./API.md) so the frontend and backend remain cleanly decoupled and ready for a Phase 2 REST wrapper.

---

## 6. Authentication and Authorization Design

* **Phase 1 (Current MVP):** Authentication is intentionally omitted per [SRS.md](file:///D:/mini%20project%201/Docsentinel/docs/SRS.md). The application operates as a single local Reviewer/Operator workspace with permissions to upload documents, inspect results, and mark documents as `Approved` or `Flagged`.
* **Phase 2 (Planned Evolution):** When deployed for multi-user enterprise teams, authentication will be added using JWT/OAuth2 sessions with Role-Based Access Control (RBAC):
  * **Uploader:** Upload documents and view status.
  * **Auditor:** Review risk explanations, inspect vendor history, and approve/flag transactions.
  * **Admin:** Manage vendor baselines, tune risk thresholds, and retrain ML models.

---

## 7. Error-Handling Strategy

Errors are caught cleanly at each pipeline boundary and translated into structured user-friendly messages so the live dashboard never crashes:

| Failure Scenario | Handling Strategy | User-Visible Outcome |
| :--- | :--- | :--- |
| Unsupported extension, empty file, `> 10 MB`, or `> 5` PDF pages | Reject early in `ingestion.py` before OCR runs | Clear validation banner explaining the exact limit |
| Corrupted, truncated, or password-protected PDF/image | Catch `PyMuPDF`/`Pillow` read exceptions safely | Friendly message asking for a valid unlocked file |
| Blank scan or unreadable OCR output (`< 20` characters) | Abort downstream ML prediction instead of classifying noise | Warning notice stating text could not be read reliably |
| Low classifier confidence (`< 0.60`) | Return `Uncertain` / low-confidence flag alongside top class | Warning badge advising manual verification |
| Missing extracted field (e.g., Invoice ID or Date not found) | Populate as `None` / `Not Detected` and log `MISSING_KEY_FIELDS` | Displays `Not Detected` cleanly and adjusts risk flags |
| New / unseen vendor (cold start in Risk Engine) | Skip vendor-ratio comparisons, run global `IsolationForest` check | Adds `NEW_VENDOR_NO_HISTORY` informational flag |
| Missing `.joblib` model or SQLite error | Log error details internally and return structured error payload | Clear setup/retry message without raw Python stack trace |

---

## 8. Security Considerations

* **File Header & Resource Limits:** Uploaded files are validated by both extension and binary file parsing (`PyMuPDF`/`OpenCV`), capped at `10 MB` and `5 pages` per PDF to prevent memory exhaustion.
* **Passive Processing Only:** Uploaded PDFs and images are parsed solely for text and pixels—embedded scripts, hyperlinks, or macros are never executed. Filenames are sanitized before storage.
* **Parameterized SQL Queries:** Every `SQLite` read/write uses `?` parameter binding to prevent SQL injection.
* **Safe UI Output:** Extracted OCR text and vendor strings are rendered through safe escaped Streamlit widgets (avoiding `unsafe_allow_html=True` on untrusted text) to prevent HTML/XSS injection.
* **Local-First Data Privacy:** All OCR, ML inference, and database storage run offline on the local machine; sensitive financial documents are never transmitted to third-party APIs.

---

## 9. Proposed Project Folder Structure

```text
Docsentinel/
├── docs/
│   ├── SRS.md
│   ├── ARCHITECTURE.md
│   └── API.md
├── data/
│   ├── raw/                     # Curated / synthetic training source documents
│   ├── processed/               # Cleaned training CSV + seeded_vendor_history.csv
│   ├── samples/                 # Ready-to-demo files (normal, duplicate, outlier, contract, etc.)
│   └── docsentinel.db           # Auto-created & seeded SQLite database
├── models/
│   ├── doc_classifier.joblib    # Trained TF-IDF + classifier pipeline
│   └── anomaly_model.joblib     # Trained IsolationForest + feature scaler
├── notebooks/
│   └── model_evaluation.ipynb   # Confusion matrix, precision, recall, F1-score, anomaly tests
├── src/
│   ├── __init__.py
│   ├── config.py                # Paths, file limits, class names, risk thresholds
│   ├── ingestion.py             # File validation, PDF rendering (PyMuPDF), OpenCV cleanup
│   ├── ocr_engine.py            # Digital PDF text extraction + RapidOCR fallback
│   ├── classifier.py            # 4-class ML document classification + confidence
│   ├── extractor.py             # spaCy NER + regex extraction for financial fields
│   ├── risk_engine.py           # Duplicate checks + IsolationForest scoring + flag builder
│   ├── database.py              # SQLite schema initialization, seeding, CRUD, duplicate queries
│   └── pipeline.py              # Main orchestrator (`analyze_document`) & service API
├── scripts/
│   ├── generate_dataset.py      # Builds/augments 4-class dataset & seeded vendor history
│   └── train_models.py          # Trains & saves classifier and anomaly `.joblib` models
├── app.py                       # Streamlit web dashboard (Presentation Layer)
├── requirements.txt             # Pure-pip Python dependencies
└── README.md                    # Setup, training, evaluation, and demo guide
```
