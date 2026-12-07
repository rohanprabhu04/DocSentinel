# Implementation Roadmap — DocSentinel (Phase 1)

**Project:** Automated Enterprise Document Classification and Risk Detection (DocSentinel)  
**Sprint Window:** 48 Hours (2 Days)  
**Team:** 2 Developers — **Dev A (Backend & ML)** and **Dev B (Frontend / Streamlit UI)**  
**Related Docs:** [SRS.md](./SRS.md) | [ARCHITECTURE.md](./ARCHITECTURE.md) | [API.md](./API.md)

---

## Priority & Parallelization Strategy

To guarantee a working live demo inside 48 hours, milestones are strictly ordered by **MVP first**:
* **Milestones 0–5 (Hours 0–32):** **Must Have (MVP)** — Core end-to-end pipeline, ML models, SQLite storage, live Streamlit dashboard, and Jupyter evaluation notebook. **Target: Freeze MVP by Hour 32.**
* **Milestone 6 (Hours 32–42):** **Should Have** — Quick-demo sample loader, vendor history context panel, and queue filters.
* **Milestone 7 (Hours 42–48):** **Final QA, Demo Rehearsal & Optional Nice-to-Have** — Fresh-environment test, `README.md`, and stretch features (`F11`/`F12`) *only* if MVP passes 100% of acceptance checks.

### Parallel Work Tracks (Avoiding Bottlenecks)
* **Milestone 0 (Shared):** Agree on environment + folder structure + mock JSON contract (`docs/API.md`).
* **During Milestones 1–4 (Parallel):**
  * **Dev A (Backend/ML)** builds database, dataset/training scripts, ingestion/OCR, classifier, extractor, and risk engine.
  * **Dev B (Frontend/UI)** builds the complete `app.py` Streamlit interface against a **mock response dictionary** matching `docs/API.md`, so UI development never waits on ML training.
* **Milestones 5–7 (Joint):** Wire `app.py` to `src/pipeline.py`, run end-to-end acceptance tests, add Should-Have polish, and rehearse the demo.

---

## Milestone 0: Environment Setup & Project Skeleton (Hours 0–2 | Priority: MVP Foundation | Status: Completed)

### 1. Objective
Prepare a clean, reproducible pure-`pip` Python environment on Windows, create the repository directory structure, and establish central configuration constants so both developers can work in parallel immediately.

### 2. Features to Implement
* Project directory skeleton and dependency manifest (`NFR-4` pure-`pip` setup).
* Central configuration constants (file size/page limits, 4 document class labels, risk thresholds, DB/model paths).
* Mock response fixture matching `docs/API.md` for parallel UI development.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 0.1 (Shared) [Done]:** Verify Python `3.10+` virtual environment and create `requirements.txt` (`streamlit`, `pymupdf`, `opencv-python-headless`, `pillow`, `rapidocr`, `onnxruntime`, `scikit-learn`, `pandas`, `numpy`, `joblib`, `spacy`, `fpdf2`, `jupyter`, `matplotlib`, `seaborn`).
* **Task 0.2 (Dev A) [Done]:** Create folder layout (`src/`, `scripts/`, `data/raw/`, `data/processed/`, `data/samples/`, `models/`, `notebooks/`) and `src/__init__.py` + `src/config.py`.
* **Task 0.3 (Dev B) [Done]:** Create `src/mock_data.py` containing sample responses for `analyze_document`, `list_documents`, `get_vendor_history`, `health_check`, and error payloads matching `docs/API.md`.

### 4. Dependencies on Previous Tasks
* None (starting milestone; depends on approved [SRS.md](./SRS.md), [ARCHITECTURE.md](./ARCHITECTURE.md), and [API.md](./API.md)).

### 5. Expected Output
* Working `.venv` with all pure-`pip` packages installed and `en_core_web_sm` downloaded.
* Clean project directory tree with `src/config.py` and mock contract ready.

### 6. How to Test Completeness
* Run a quick Python import check verifying `pymupdf`, `cv2`, `rapidocr` (`RapidOCR`), `onnxruntime`, `sklearn`, `spacy` (`en_core_web_sm`), `sqlite3`, and `streamlit` all import with zero errors and no external Tesseract/Poppler binaries installed.
* Run `streamlit hello` or a minimal empty `app.py` to confirm local browser launch works.

### 7. Definition of Done
* Both teammates can activate the virtual environment, import every dependency cleanly on Windows CPU, and see the shared project skeleton.

---

## Milestone 1: Database Layer, Seeded History & Hybrid Dataset Generation (Hours 2–6 | Priority: MVP | Parallel Track | Status: Completed)

### 1. Objective
Stand up the SQLite persistence layer (`4` tables) and generate/curate both the 4-class training/evaluation document dataset and realistic seeded vendor transaction history, while Dev B builds the Streamlit UI layout in parallel.

### 2. Features to Implement
* **Dev A:** SQLite schema initialization, vendor normalization, auto-seeding, duplicate query helpers, and review CRUD (`FR-5`, `FR-6`, `F8` foundation).
* **Dev A:** 4-class training/test corpus (`Invoice`, `Receipt`, `Contract`, `Bank Statement`), `seeded_vendor_history.csv`, and curated live demo files in `data/samples/` (`F3`, `F10` foundation).
* **Dev B (Parallel):** Initial Streamlit UI skeleton (`F6`) wired to mock data from Task 0.3.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 1.1 (Dev A) [Done]:** Create `src/database.py` (table creation for `vendors`, `documents`, `historical_transactions`, `risk_flags`; indexes; `seed_database()`, `get_or_create_vendor()`, `check_duplicates()`, `save_document_result()`, `list_documents()`, `get_document()`, `update_review_status()`, `get_vendor_history()`).
* **Task 1.2 (Dev A) [Done]:** Create `scripts/generate_dataset.py` to build:
  * `data/processed/documents_dataset.csv` (balanced labeled text corpus across the 4 classes with varied wording/templates).
  * `data/processed/seeded_vendor_history.csv` (e.g., 8–10 realistic vendors with 10–15 historical transactions each).
  * `data/samples/` containing 6 ready-to-demo PDF/PNG files (normal invoice, duplicate invoice, extreme high-amount outlier invoice, receipt, contract, bank statement).
* **Task 1.3 (Dev B — Parallel) [Done]:** Build initial `app.py` UI layout using mock payloads: header, single-file upload panel, 2-column inspection view (preview + classification/extracted fields + risk gauge/flags), and review queue table.

### 4. Dependencies on Previous Tasks
* Milestone 0 (`requirements.txt`, `src/config.py`, `src/mock_data.py`).

### 5. Expected Output
* Auto-initialized `data/docsentinel.db` populated with seeded vendors and historical transactions.
* Labeled 4-class dataset CSV, vendor history CSV, and 6 realistic sample demo files.
* Clickable Streamlit UI prototype running on mock data.

### 6. How to Test Completeness
* Run `src/database.py` initialization test: verify `docsentinel.db` contains expected row counts in `vendors` and `historical_transactions`, and test `list_documents`, `save_document_result`, and `update_review_status` round-trip.
* Inspect `data/processed/documents_dataset.csv` class counts (balanced across 4 classes) and visually open the 6 generated files in `data/samples/`.
* Launch `streamlit run app.py` (with mock data) and verify all panels render cleanly without runtime errors.

### 7. Definition of Done
* Database CRUD and duplicate queries pass unit checks, dataset and demo samples exist on disk, and the mock-driven Streamlit UI renders all required MVP sections.

---

## Milestone 2: Document Ingestion, Preprocessing & Pure-Python OCR (Hours 6–10 | Priority: MVP | Status: Completed)

### 1. Objective
Build and independently verify the document ingestion, visual cleanup, and text extraction pipeline for both digital PDFs and scanned/photographed images.

### 2. Features to Implement
* **F1 / FR-1:** File type/header validation, `10 MB` size cap, `5`-page PDF limit, PDF page rendering (`PyMuPDF`), image preprocessing (`OpenCV`/`Pillow`: grayscale, denoising, adaptive thresholding, basic skew/orientation handling).
* **F2 / FR-2:** Hybrid text extraction (fast digital PDF text via `PyMuPDF`, `RapidOCR` fallback for scanned PDFs/images), text normalization, and blank/unreadable scan guard (`< 20` characters).

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 2.1 (Dev A) [Done]:** Create `src/ingestion.py` (validate extension & binary readability, enforce size/page limits, extract digital text if present, render page images for preview & OCR, preprocess scanned images).
* **Task 2.2 (Dev A) [Done]:** Create `src/ocr_engine.py` (initialize `RapidOCR` cleanly, run OCR on preprocessed images, combine multi-page text, normalize whitespace, raise structured `UNREADABLE_DOCUMENT` error if extracted text is too short).

### 4. Dependencies on Previous Tasks
* Milestone 0 (`src/config.py`), Milestone 1 (`data/samples/` test files).

### 5. Expected Output
* Clean functions in `src/ingestion.py` and `src/ocr_engine.py` converting any supported PDF/PNG/JPG into normalized text, preview images, and extraction source (`digital_pdf` or `ocr`).

### 6. How to Test Completeness
* Run a test script against:
  1. A digital PDF from `data/samples/` -> verifies `extraction_source == "digital_pdf"` and fast extraction (`< 1s`).
  2. A scanned/PNG invoice image (and a rotated/noisy test image) -> verifies `extraction_source == "ocr"`, readable vendor/total tokens, and latency `<= 10s`.
  3. Invalid inputs (`.txt` file, `0`-byte file, corrupted bytes, `> 5` page PDF) -> verifies clean validation errors (`INVALID_FILE_TYPE`, `FILE_TOO_LARGE`, `PAGE_LIMIT_EXCEEDED`, `UNREADABLE_DOCUMENT`) with zero crashes.

### 7. Definition of Done
* All valid `data/samples/` files extract legible text within latency limits, and all invalid-input edge cases return structured error payloads (`AC-1`, `AC-2`).

---

## Milestone 3: 4-Class ML Classifier, Entity Extractor & Evaluation Notebook (Hours 10–16 | Priority: MVP | Status: Completed)

### 1. Objective
Train and package the 4-class ML document classifier, build the financial field extractor, and produce reproducible academic evaluation metrics in Jupyter.

### 2. Features to Implement
* **F3 / FR-3:** Multi-class ML classifier (`Invoice`, `Receipt`, `Contract`, `Bank Statement`) returning predicted class, confidence score, and low-confidence flag (`< 0.60`).
* **F4 / FR-4:** Key financial entity extraction (`vendor_name`, `document_number`, `date`, `total_amount`, `tax_amount`, `currency`) using `Regex` + `spaCy` (`en_core_web_sm`).
* **F7 / FR-7:** Jupyter evaluation notebook displaying precision, recall, F1-score, and confusion matrix.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 3.1 (Dev A) [Done]:** Create classifier training section in `scripts/train_models.py` (train `TfidfVectorizer` + calibrated `LinearSVC`/`LogisticRegression` on `data/processed/documents_dataset.csv`, save `models/doc_classifier.joblib`).
* **Task 3.2 (Dev A) [Done]:** Create `src/classifier.py` (load `doc_classifier.joblib`, run `classify_document(text)`, apply `< 0.60` low-confidence handling).
* **Task 3.3 (Dev A) [Done]:** Create `src/extractor.py` (extract `vendor_name`, `document_number`, `date`, `total_amount`, `tax_amount`, `currency` for `Invoice`/`Receipt` using regex patterns + `spaCy` `ORG` fallback; return `None` cleanly for missing fields).
* **Task 3.4 (Dev A) [Done]:** Create `notebooks/model_evaluation.ipynb` (load test split, print classification report, plot confusion matrix heatmap with `seaborn`/`matplotlib`).

### 4. Dependencies on Previous Tasks
* Milestone 1 (`data/processed/documents_dataset.csv`, `data/samples/`).
* Milestone 2 (`src/ocr_engine.py` output text for end-to-end sample checks).

### 5. Expected Output
* Saved `models/doc_classifier.joblib`.
* Working `src/classifier.py` and `src/extractor.py` modules.
* Executed `notebooks/model_evaluation.ipynb` showing `>= 85%` macro-F1 and confusion matrix.

### 6. How to Test Completeness
* Run `scripts/train_models.py` and verify `models/doc_classifier.joblib` is created and macro-F1 on held-out test split is `>= 85%`.
* Run `classify_document` and `extract_entities` on OCR output from all 6 `data/samples/` files and verify correct classes and extracted fields (`AC-3`, `AC-4`).
* Execute `notebooks/model_evaluation.ipynb` top-to-bottom without errors (`AC-7`).

### 7. Definition of Done
* Classifier achieves `>= 85%` test macro-F1, extractor accurately captures `Vendor`, `Document ID`, `Date`, and `Total Amount` on sample invoices/receipts, and evaluation notebook runs cleanly.

---

## Milestone 4: ML Risk Engine & End-to-End Pipeline Orchestrator (Hours 16–22 | Priority: MVP | Status: Completed)

### 1. Objective
Train the Isolation Forest anomaly model, combine it with deterministic duplicate detection and explainable risk flags, and wire the complete `src/pipeline.py` orchestrator matching `docs/API.md`.

### 2. Features to Implement
* **F5 / FR-5:** Isolation Forest anomaly detection against vendor baseline features + duplicate detection (exact SHA-256 file hash, matching `doc_number`, matching `Vendor + Amount + Date`), producing `risk_score` (`0–100`), `risk_level` (`Low`/`Medium`/`High`), and human-readable `risk_flags`.
* Service API orchestrator (`analyze_document`, `health_check`) persisting documents, flags, and new transactions into SQLite.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 4.1 (Dev A) [Done]:** Complete anomaly training in `scripts/train_models.py` (compute features from `seeded_vendor_history.csv`: transaction amount, ratio to vendor mean, z-score/deviation; fit scaler + `IsolationForest`; save `models/anomaly_model.joblib`).
* **Task 4.2 (Dev A) [Done]:** Create `src/risk_engine.py` (combine duplicate checks from `src/database.py`, missing-field checks, new-vendor cold-start handling, and `IsolationForest` scoring -> `0–100` score + band + `flags` list).
* **Task 4.3 (Dev A) [Done]:** Create `src/pipeline.py` implementing `analyze_document(file_bytes, filename)` and `health_check()`, matching the exact response and error contracts in `docs/API.md`.
* **Task 4.4 (Dev A) [Done]:** Extend `notebooks/model_evaluation.ipynb` with a short validation section testing Isolation Forest separation on normal vs. synthetic outlier transactions.

### 4. Dependencies on Previous Tasks
* Milestone 1 (`src/database.py`, `seeded_vendor_history.csv`), Milestone 2 (`ingestion.py`, `ocr_engine.py`), Milestone 3 (`classifier.py`, `extractor.py`).

### 5. Expected Output
* Saved `models/anomaly_model.joblib`.
* Complete working backend pipeline (`src/pipeline.py`) that ingests raw bytes and persists full analysis results into SQLite.

### 6. How to Test Completeness
* Run an automated verification script on `analyze_document()` covering all `AC-5` cases:
  1. **Normal invoice:** Returns `Low` risk (`0–34`).
  2. **Duplicate invoice** (re-upload same invoice ID or same vendor+amount+date): Returns `High` risk (`70–100`) with `DUPLICATE_DOC_ID` / `EXACT_FILE_DUPLICATE` / `DUPLICATE_VENDOR_AMOUNT_DATE` flag.
  3. **Inflated outlier invoice** (e.g., 4–5x vendor historical average): Triggers `AMOUNT_OUTLIER_IF` flag and `Medium`/`High` risk score.
  4. **Unseen vendor / non-financial doc (Contract):** Completes cleanly without crashing (`NEW_VENDOR_NO_HISTORY` or non-financial handling).
* Run `health_check()` and verify all booleans return `True`.

### 7. Definition of Done
* End-to-end backend pipeline passes all `AC-1` through `AC-5` tests via Python CLI/test script and adheres strictly to the `docs/API.md` JSON schema.

---

## Milestone 5: Live Web UI Integration & MVP Acceptance Verification (Hours 22–32 | Priority: MVP Freeze | Status: Completed)

### 1. Objective
Connect the Streamlit frontend (`app.py`) to the live backend pipeline and SQLite database, and verify every MVP acceptance criterion in the browser.

### 2. Features to Implement
* **F6 / FR-6:** Live end-to-end single-document upload, page preview, classification badge, extracted fields card, risk score & explanation flags, and `Approved`/`Flagged` review persistence.
* Friendly UI error handling for all `400`/`422`/`500` backend error payloads.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 5.1 (Dev B + Dev A) [Done]:** Update `app.py` to replace mock data with cached resource loaders (`@st.cache_resource` for pipeline/models/OCR) calling `src/pipeline.analyze_document()` and `src/database` functions.
* **Task 5.2 (Dev B) [Done]:** Wire document page preview images, structured error alert banners, and `Approve` / `Flag` buttons updating `review_status` in SQLite.
* **Task 5.3 (Joint) [Done]:** Run full manual browser walkthrough of `AC-1` through `AC-7` on all 6 `data/samples/` files and invalid files, measuring processing time (`<= 15s` CPU target).

### 4. Dependencies on Previous Tasks
* Milestone 1 Task 1.3 (mock UI in `app.py`) and Milestone 4 (`src/pipeline.py`).

### 5. Expected Output
* Fully functional MVP web application launched via `streamlit run app.py` backed by real OCR, ML models, and SQLite.

### 6. How to Test Completeness
* Start `streamlit run app.py` from a fresh terminal and run through a 6-step live browser checklist:
  1. Upload normal invoice -> `Invoice`, fields populated, `Low` risk.
  2. Upload same invoice again (or altered filename with same Invoice ID) -> `High` risk with duplicate flag.
  3. Upload inflated outlier invoice -> `Medium`/`High` risk with Isolation Forest outlier flag.
  4. Upload Receipt, Contract, and Bank Statement -> each classified accurately.
  5. Click `Flagged` / `Approved` -> refresh page and confirm status persists in the review queue table.
  6. Upload invalid file (`.txt` or empty file) -> clean error message, app remains usable.

### 7. Definition of Done (MVP Freeze!)
* Every **Must Have (MVP)** feature (`F1`–`F7`) and **Acceptance Criterion** (`AC-1`–`AC-7`) passes live in the browser with `<= 15s` latency per document.

---

## Milestone 6: Should-Have Enhancements & Demo Polish (Hours 32–42 | Priority: Should Have | Parallel Track | Status: Completed)

### 1. Objective
Make the live college demo smooth, visually convincing, and resilient by adding built-in sample selection, vendor baseline comparison context, and review queue filtering.

### 2. Features to Implement
* **F8:** Persistent review queue filters by `risk_level` and `review_status`.
* **F9:** Vendor History Context view showing past transaction count, average amount, max amount, and recent transactions alongside the current invoice.
* **F10:** Built-in sample document selector in the UI so evaluators can either upload their own file or load a curated demo case in 1 click.

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 6.1 (Dev B) [Done]:** Add sidebar/panel quick-load buttons for `data/samples/` demo files (`F10`).
* **Task 6.2 (Dev B) [Done]:** Add Vendor History Context card/chart using `database.get_vendor_history(vendor_id)` (`F9`).
* **Task 6.3 (Dev B) [Done]:** Add filter controls (`risk_level`, `review_status`) and detail-drawer inspection to the processed documents table (`F8`).

### 4. Dependencies on Previous Tasks
* Milestone 5 (MVP frozen and passing).

### 5. Expected Output
* Polished Streamlit dashboard where an auditor can inspect vendor baselines and test curated samples effortlessly.

### 6. How to Test Completeness
* Select each built-in sample via the UI and confirm results match manual uploads.
* Inspect an outlier invoice and verify the Vendor History card displays the vendor's average/max alongside the flagged amount.
* Filter the review table by `High` risk and `Flagged` status and verify matching rows update accurately.

### 7. Definition of Done
* All **Should Have** features (`F8`–`F10`) work cleanly without introducing regressions into the frozen MVP.

---

## Milestone 7: Final QA, Documentation & Optional Stretch Polish (Hours 42–48 | Priority: Final Release | Status: Completed)

### 1. Objective
Ensure anyone (or any college lab PC) can set up and run DocSentinel from scratch, finalize `README.md`, and complete a timed live demo rehearsal.

### 2. Features to Implement
* Reproducible setup documentation (`README.md`) and clean startup experience.
* *(Optional Nice-to-Have, ONLY if zero bugs remain at Hour 44):*
  * **F11:** Inline manual field correction + risk re-scoring button.
  * **F12:** Simple summary analytics tab (counts by document class and risk level).

### 3. Independent Sub-Tasks & Files Likely to Be Created
* **Task 7.1 (Dev A) [Done]:** Write `README.md` with step-by-step setup (`python -m venv`, `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`, optional retrain commands, `streamlit run app.py`, and Jupyter notebook path).
* **Task 7.2 (Joint) [Done]:** Perform a clean test run (delete `data/docsentinel.db`, launch `streamlit run app.py`, confirm auto-seeding works on first launch, and rehearse the 5-minute viva demo script).
* **Task 7.3 (Optional Stretch - Dev B/A) [Deferred]:** Optional `F11`/`F12` stretch items deferred per user scope selection (Tasks 7.1 + 7.2 release freeze).

### 4. Dependencies on Previous Tasks
* Milestones 5 and 6.

### 5. Expected Output
* Complete, tested repository with `README.md`, trained `.joblib` models, evaluation notebook, sample files, and rehearsed demo flow.

### 6. How to Test Completeness
* Delete `data/docsentinel.db`, start `streamlit run app.py`, confirm auto-seeding + `health_check()` pass, and run through the entire demo script start-to-finish in under 5 minutes without touching code.

### 7. Definition of Done
* Clean clone/startup succeeds with pure-`pip` dependencies on Windows, all MVP + Should-Have tests pass, `notebooks/model_evaluation.ipynb` displays fresh metrics, and both teammates are ready to present.
