# AGENTS.md — Engineering Guidelines for DocSentinel (Phase 1)

This file defines the mandatory rules, conventions, architecture boundaries, and workflows for any developer or AI coding assistant working in the **DocSentinel** repository.

**Source of Truth Documentation (Read Before Making Changes):**
* [docs/SRS.md](docs/SRS.md) — Functional/non-functional requirements, MoSCoW scope, and acceptance criteria (`AC-1`–`AC-7`)
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, 4-table SQLite schema, error handling, and security rules
* [docs/API.md](docs/API.md) — In-process service function mappings, JSON payload contracts, and error codes
* [docs/ROADMAP.md](docs/ROADMAP.md) — 48-hour milestone plan, parallel tracks, and Definition of Done

---

## 1. Project Overview

**DocSentinel (Phase 1)** is an offline-capable, CPU-friendly Python web application for **Automated Enterprise Document Classification and Risk Detection**.

* **Core Pipeline:** Single-document upload (`PDF`, `PNG`, `JPG`, `JPEG`) -> Ingestion & visual preprocessing -> Digital PDF text extraction or pure-Python OCR -> 4-class ML classification (`Invoice`, `Receipt`, `Contract`, `Bank Statement`) -> Financial entity extraction (`Vendor Name`, `Document ID`, `Date`, `Total Amount`, `Tax`) -> Hybrid ML anomaly detection (`IsolationForest`) + deterministic duplicate checks -> Explainable risk score (`0–100`, `Low`/`Medium`/`High`, reason flags) -> Interactive review dashboard (`Pending`/`Approved`/`Flagged`).
* **Phase 1 Scope Boundary:** Single-role workspace with no authentication, single-document upload workflow, and local SQLite persistence. Phase 2 capabilities (Vision Transformers, RAG chatbots, multi-agent AI, RBAC/login, external ERP integrations) are **explicitly out of scope**.

---

## 2. Approved Tech Stack

Only use the finalized **Option A** pure-`pip` Python stack:

* **Web UI:** `Streamlit` (`app.py`)
* **PDF Parsing & Page Rendering:** `PyMuPDF` (`pymupdf`) — handles digital text and page-to-image rendering without Poppler
* **Image Preprocessing:** `OpenCV` (`opencv-python-headless`) + `Pillow`
* **OCR Engine:** `RapidOCR` (`rapidocr` + `onnxruntime`) — pure-`pip` CPU OCR without `Tesseract.exe` (supports Python 3.10–3.14)
* **ML Classification & Anomaly Detection:** `scikit-learn` (`TfidfVectorizer` + calibrated `LinearSVC`/`LogisticRegression`, `IsolationForest`), `pandas`, `numpy`, `joblib`
* **Entity Extraction:** `spaCy` (`en_core_web_sm`) + Python `re` (regex heuristics)
* **Database:** `SQLite` (`sqlite3`, Python standard library) stored at `data/docsentinel.db`
* **Offline Evaluation & Data Generation:** `Jupyter Notebook`, `matplotlib`, `seaborn`, `fpdf2` (for synthetic training/demo PDFs)

---

## 3. Architecture Overview

DocSentinel follows a **modular layered pipeline inside one Python process**:

1. **Presentation Layer (`app.py`):** Streamlit dashboard calling `src/pipeline.py` and `src/database.py` directly in-process. Uses `@st.cache_resource` so ML models and the OCR engine load once at startup.
2. **Service Orchestrator (`src/pipeline.py`):** Exposes `analyze_document(file_bytes, filename)` and `health_check()`, matching the response and error contracts in `docs/API.md`.
3. **Processing Modules (`src/`):**
   * `src/ingestion.py` — Validates extension, file headers, `10 MB` max size, and `5`-page PDF limit; renders pages and applies OpenCV/Pillow cleanup.
   * `src/ocr_engine.py` — Extracts embedded digital PDF text via `PyMuPDF` or runs `RapidOCR` on cleaned images; enforces the `< 20` character unreadable-document guard.
   * `src/classifier.py` — Loads `models/doc_classifier.joblib` and predicts one of the 4 classes with confidence and `< 0.60` low-confidence flagging.
   * `src/extractor.py` — Extracts structured financial fields for `Invoice` and `Receipt` documents; returns `None` cleanly for undetected fields.
   * `src/risk_engine.py` — Runs duplicate checks (SHA-256 `file_hash`, matching `doc_number`, matching `Vendor + Amount + Date`), missing-field checks, cold-start checks, and `IsolationForest` scoring (`models/anomaly_model.joblib`).
4. **Persistence Layer (`src/database.py`):** Manages the 4 normalized SQLite tables (`vendors`, `documents`, `historical_transactions`, `risk_flags`), auto-seeds baseline vendor history on first launch, and executes parameterized queries.
5. **Offline Scripts & Notebooks (`scripts/`, `notebooks/`):** Data generation (`scripts/generate_dataset.py`), model training (`scripts/train_models.py`), and evaluation (`notebooks/model_evaluation.ipynb`).

**Strict Boundary Rule:** `app.py` must **never** contain OCR logic, ML inference, regex parsing, or raw SQL queries. All business logic belongs in `src/`.

---

## 4. Folder Structure

Preserve this exact repository layout:

```text
Docsentinel/
├── AGENTS.md
├── README.md
├── requirements.txt
├── app.py                        # Streamlit presentation layer (Dev B)
├── docs/
│   ├── SRS.md
│   ├── ARCHITECTURE.md
│   ├── API.md
│   └── ROADMAP.md
├── data/
│   ├── raw/                      # Curated / synthetic training sources
│   ├── processed/                # Cleaned training CSV + seeded_vendor_history.csv
│   ├── samples/                  # Ready-to-demo test files (normal, duplicate, outlier, etc.)
│   └── docsentinel.db            # Auto-created & seeded SQLite database
├── models/
│   ├── doc_classifier.joblib     # Trained TF-IDF + classifier pipeline
│   └── anomaly_model.joblib      # Trained IsolationForest + scaler
├── notebooks/
│   └── model_evaluation.ipynb    # Precision, recall, F1, confusion matrix, anomaly checks
├── scripts/
│   ├── generate_dataset.py       # Generates/prepares 4-class dataset & seeded history
│   └── train_models.py           # Trains & saves .joblib models
└── src/                          # Backend & ML modules (Dev A)
    ├── __init__.py
    ├── config.py                 # Central paths, limits, class names, risk thresholds
    ├── ingestion.py
    ├── ocr_engine.py
    ├── classifier.py
    ├── extractor.py
    ├── risk_engine.py
    ├── database.py
    └── pipeline.py
```

*(Temporary mock fixtures created during Milestone 0/1 UI prototyping may live in `src/mock_data.py` and should be kept cleanly separated or removed/disabled once Milestone 5 wires the live pipeline.)*

---

## 5. Coding Conventions

* **Language & Style:** Python `3.10+`, PEP 8 formatting, 4-space indentation, maximum line length ~100 characters.
* **Type Hints & Docstrings:** Use Python type annotations on all public functions/methods and concise docstrings explaining purpose, inputs, and return structures.
* **Modularity & Single Responsibility:** Keep functions small and focused. Use early returns for validation/error paths instead of deeply nested `if/else` blocks.
* **Centralized Configuration:** Never scatter magic numbers (`10485760`, `5`, `0.60`, `35`, `70`, file paths) across modules—import them from `src/config.py`.
* **No Duplicated Logic:** Reuse shared helpers for vendor name normalization, timestamp generation (ISO-8601 UTC), and structured error dictionary creation.
* **Contract Compliance:** All service outputs and error payloads returned by `src/pipeline.py` and `src/database.py` must match the schemas and error codes in `docs/API.md`.
* **Explain Important Implementation Decisions:** Whenever making non-obvious algorithmic choices (e.g., risk score weighting, regex extraction fallbacks, TF-IDF hyperparameters, or cold-start handling), document the rationale in brief code comments and summarize it in your response/PR notes.

---

## 6. Naming Conventions

* **Files & Modules:** `snake_case.py` (e.g., `ocr_engine.py`, `risk_engine.py`).
* **Functions, Variables & Arguments:** `snake_case` (e.g., `analyze_document`, `normalized_name`, `file_hash`).
* **Classes & Exceptions:** `PascalCase` (e.g., `DocSentinelError`, `ValidationError`).
* **Constants:** `UPPER_SNAKE_CASE` in `src/config.py` (e.g., `MAX_FILE_SIZE_BYTES`, `MAX_PDF_PAGES`, `LOW_CONFIDENCE_THRESHOLD`).
* **Database Tables & Columns:** `snake_case` matching `docs/ARCHITECTURE.md` exactly (`vendors`, `documents`, `historical_transactions`, `risk_flags`).
* **Canonical Labels & Enums (Exact Casing Required):**
  * Document classes: `"Invoice"`, `"Receipt"`, `"Contract"`, `"Bank Statement"`, `"Uncertain"`
  * Risk levels: `"Low"`, `"Medium"`, `"High"`
  * Review statuses: `"Pending"`, `"Approved"`, `"Flagged"`
  * Extraction sources: `"digital_pdf"`, `"ocr"`, `"hybrid"`
  * Error codes: `"INVALID_FILE_TYPE"`, `"FILE_TOO_LARGE"`, `"PAGE_LIMIT_EXCEEDED"`, `"INVALID_REVIEW_STATUS"`, `"NOT_FOUND"`, `"UNREADABLE_DOCUMENT"`, `"MODEL_NOT_READY"`, `"INTERNAL_ERROR"`

---

## 7. Dependency Management Rules

1. **Pure-`pip` Only (`NFR-4`):** Every runtime dependency must install cleanly via `pip install -r requirements.txt` on Windows without external system installers (`Tesseract.exe`, `Poppler`, or C++ build tool requirements).
2. **No Unapproved Dependencies:** **Do not introduce new packages** beyond the approved Option A stack without first explaining:
   * Why existing approved libraries cannot solve the problem,
   * Package size, CPU impact, and Windows pure-`pip` compatibility, and
   * Getting explicit approval before editing `requirements.txt`.
3. **Version Pinning:** Record all approved packages in `requirements.txt` with clean compatible constraints so both teammates and lab PCs reproduce the environment identically.
4. **Offline Execution:** Do not add runtime calls to external paid or cloud AI/OCR APIs in Phase 1.

---

## 8. Testing Requirements

**Always run relevant tests after code changes** before reporting a task complete:

1. **Unit & Module Verification:**
   * `src/database.py`: Verify schema creation, idempotent auto-seeding, vendor normalization, duplicate queries, and `Approved`/`Flagged` status persistence.
   * `src/ingestion.py` & `src/ocr_engine.py`: Test digital PDFs (`digital_pdf`), scanned/noisy images (`ocr`), and all invalid inputs (`.txt`, `0`-byte, corrupted bytes, `> 10 MB`, `> 5` pages).
   * `src/classifier.py` & `src/extractor.py`: Verify `>= 85%` macro-F1 on held-out test data and accurate field extraction on `data/samples/`.
   * `src/risk_engine.py` & `src/pipeline.py`: Test normal invoice (`Low`), duplicate invoice (`High` + duplicate flag), amount outlier (`Medium`/`High` + `AMOUNT_OUTLIER_IF`), unseen vendor (`NEW_VENDOR_NO_HISTORY`), and `health_check()`.
2. **Performance Check (`NFR-1`):** Confirm end-to-end single-document processing completes within `<= 15 seconds` on CPU.
3. **UI Acceptance Verification (`AC-1`–`AC-7`):** After modifying `app.py` or `src/pipeline.py`, run `streamlit run app.py` and verify upload, preview, risk flags, review persistence across refresh, and clean error banners.
4. **No Fake Passes:** Only report tests as passing if executed after the final edit with all assertions succeeding.

---

## 9. Security Guidelines

* **Never Hardcode Secrets or API Keys:** Phase 1 is offline and requires no API keys; never commit credentials, tokens, `.env` secrets, or absolute personal paths into code.
* **Validate Content, Not Just Extensions:** Verify file size (`<= 10 MB`), PDF page count (`<= 5`), and actual binary readability via `PyMuPDF`/`OpenCV`/`Pillow` before processing.
* **Passive File Handling Only:** Parse PDFs and images strictly for text and pixel arrays; never execute embedded PDF scripts/macros or pass raw filenames to shell commands. Sanitize filenames before storing metadata.
* **Parameterized SQL Only:** Always use `?` placeholders in `sqlite3` queries—never f-strings or string concatenation for SQL values.
* **Safe UI Rendering:** Never pass untrusted OCR text, filenames, or extracted vendor strings into `st.markdown(..., unsafe_allow_html=True)`. Use safe escaped Streamlit widgets (`st.text`, `st.code`, `st.dataframe`, `st.metric`).

---

## 10. Important Development Constraints

* **48-Hour MVP Priority:** Follow the milestone sequence in `docs/ROADMAP.md`. Freeze MVP (`Milestones 0–5`) before building Should-Have (`Milestone 6`) or Nice-to-Have (`Milestone 7`) items.
* **CPU-Only Windows Target:** Keep preprocessing, OCR, and ML inference lightweight for standard laptops and college lab PCs without GPUs.
* **Explainability Mandatory (`NFR-5`):** Every `Medium` or `High` risk score must emit at least one concrete human-readable flag in `risk_flags`.
* **Graceful Degradation (`NFR-3`):** Never allow an unreadable document, missing field, or cold-start vendor to raise an unhandled traceback in the Streamlit UI.
* **Scope Discipline:** Do not add authentication, batch zip uploads, Vision Transformers, RAG, or multi-agent workflows unless explicitly requested as a post-MVP change.

---

## 11. Rules for Modifying Existing Code

1. **Follow the Approved Architecture:** Respect the module boundaries in `docs/ARCHITECTURE.md` and the return contracts in `docs/API.md`.
2. **Do Not Silently Change Design Decisions:** Never alter the 4 document classes, SQLite table/column names, risk band cutoffs, file limits, or return JSON keys without first flagging the change and updating documentation.
3. **Read Before Editing:** Inspect existing modules (`src/config.py`, `src/database.py`, `src/pipeline.py`, `app.py`) before modifying them so helpers and conventions are reused rather than duplicated.
4. **Keep Changes Minimal and Reversible:** Scope edits strictly to the active milestone task; avoid unrelated refactors during a 48-hour sprint.
5. **Preserve Existing Comments & Docstrings:** Keep accurate documentation intact unless the underlying behavior changed.

---

## 12. Documentation Update Rules

Whenever a change affects system behavior, schemas, contracts, or setup, **update the matching documentation in the same task**:

* **Requirements, scope, or acceptance criteria changed** -> Update `docs/SRS.md`.
* **Modules, pipeline flow, database tables/columns, or error handling changed** -> Update `docs/ARCHITECTURE.md`.
* **Python service signatures, JSON fields, query filters, or error codes changed** -> Update `docs/API.md`.
* **Milestones, dependencies, or task ownership changed** -> Update `docs/ROADMAP.md`.
* **New setup steps, training commands, or conventions introduced** -> Update `README.md` and `AGENTS.md`.
