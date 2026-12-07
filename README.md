# DocSentinel (Phase 1)

**Automated Enterprise Document Classification and Explainable Risk Detection**

DocSentinel is an offline-capable, CPU-friendly Python web application for Accounts Payable and Compliance reviewers. It ingests single uploaded business documents (`PDF`, `PNG`, `JPG`, `JPEG`), extracts text via digital PDF parsing or pure-Python OCR, classifies documents into 4 enterprise categories using Machine Learning, extracts financial fields, and computes an explainable risk score backed by duplicate detection and Isolation Forest anomaly scoring.

> **Phase 1 Scope:** Single-role local review dashboard with no authentication, single-document processing (`<= 10 MB`, `<= 5` PDF pages), and local SQLite persistence (`data/docsentinel.db`).

---

## Documentation

* [Software Requirements Specification (SRS)](docs/SRS.md) — Functional/non-functional requirements, MoSCoW scope, and acceptance criteria (`AC-1`–`AC-7`)
* [Technical Architecture](docs/ARCHITECTURE.md) — 5-stage pipeline, 4-table SQLite schema, error handling, and security rules
* [API Contract](docs/API.md) — In-process Python service functions, JSON response envelopes, and error codes
* [Implementation Roadmap](docs/ROADMAP.md) — Milestone plan and completion tracking

---

## Tech Stack (Pure-`pip`, No External OS Binaries)

* **Web Dashboard:** `Streamlit` (`app.py`)
* **PDF Parsing & Page Rendering:** `PyMuPDF` (`pymupdf`)
* **Image Preprocessing:** `OpenCV` (`opencv-python-headless`) + `Pillow`
* **Pure-Python CPU OCR:** `RapidOCR` + `onnxruntime` (no `Tesseract.exe` or `Poppler` required)
* **ML Classification & Anomaly Detection:** `scikit-learn` (`TfidfVectorizer` + calibrated `LinearSVC`, `IsolationForest`), `pandas`, `numpy`, `joblib`
* **Financial Entity Extraction:** `spaCy` (`en_core_web_sm`) + Python regex heuristics
* **Persistence:** `SQLite` (`sqlite3`, Python standard library)
* **Evaluation & Synthetic Samples:** `Jupyter Notebook`, `matplotlib`, `seaborn`, `fpdf2`

---

## Repository Structure

```text
DocSentinel/
├── AGENTS.md
├── README.md
├── requirements.txt
├── app.py                        # Streamlit presentation layer
├── docs/                         # SRS, ARCHITECTURE, API, ROADMAP
├── data/
│   ├── raw/                      # Curated / synthetic source files
│   ├── processed/                # documents_dataset.csv (880 rows) & seeded_vendor_history.csv (98 rows)
│   ├── samples/                  # 6 ready-to-demo PDF/PNG test documents
│   └── docsentinel.db            # Auto-created & seeded SQLite database on first launch
├── models/
│   ├── doc_classifier.joblib     # Trained 4-class TF-IDF + calibrated LinearSVC pipeline
│   └── anomaly_model.joblib      # Trained vendor & global IsolationForest bundles
├── notebooks/
│   └── model_evaluation.ipynb    # Precision, recall, F1-score, confusion matrix, anomaly checks
├── scripts/
│   ├── generate_dataset.py       # Generates 4-class dataset, seeded vendor history & 6 demo samples
│   └── train_models.py           # Trains & saves .joblib models
├── src/
│   ├── config.py                 # Centralized paths, limits, canonical labels & error helpers
│   ├── ingestion.py              # Validation, PDF rendering & OpenCV preprocessing
│   ├── ocr_engine.py             # Digital PDF extraction + RapidOCR fallback
│   ├── classifier.py             # 4-class document classifier + <0.60 low-confidence guard
│   ├── extractor.py              # Financial entity extraction (Regex + spaCy NER)
│   ├── risk_engine.py            # Duplicate checks + Isolation Forest scoring + flags
│   ├── database.py               # 4-table SQLite persistence & idempotent seeding
│   └── pipeline.py               # analyze_document() & health_check() orchestrator
└── tests/
    └── test_milestone1.py ... test_milestone7.py
```

---

## Step-by-Step Setup (Windows)

Requires **Python 3.10+** (tested on Python 3.10–3.14).

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If using Command Prompt instead of PowerShell, run `.venv\Scripts\activate.bat`.)*

### 2. Install Dependencies & `spaCy` Language Model

```powershell
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Launch the Application

```powershell
streamlit run app.py
```

On first startup, DocSentinel automatically:
1. Creates `data/docsentinel.db` with the 4 normalized tables (`vendors`, `documents`, `historical_transactions`, `risk_flags`).
2. Seeds baseline vendor history from `data/processed/seeded_vendor_history.csv` (**8 vendors**, **98 historical transactions**).
3. Loads `models/doc_classifier.joblib`, `models/anomaly_model.joblib`, and `RapidOCR` once via `@st.cache_resource`.
4. Displays live readiness status in the sidebar (`System readiness`).

*(To reset the local review queue and start from a clean seeded database at any time, stop the app, delete `data/docsentinel.db`, and run `streamlit run app.py` again.)*

---

## Optional: Regenerate Data & Retrain Models

Pre-trained `.joblib` artifacts and processed CSVs are already included in `models/` and `data/processed/`. To regenerate them from scratch:

```powershell
python scripts/generate_dataset.py
python scripts/train_models.py
```

---

## Offline Model Evaluation (Jupyter Notebook)

To view or re-run classification metrics (accuracy, precision, recall, macro-F1, confusion matrix) and Isolation Forest outlier validation:

```powershell
jupyter notebook notebooks/model_evaluation.ipynb
```

---

## Running the Automated Test Suite

Run all unit, pipeline, database, UI (`AppTest`), and clean-startup QA tests:

```powershell
python -m unittest discover -s tests -p "test_milestone*.py"
```

---

## 5-Minute Live Demo Walkthrough

Use the **Quick-demo samples** panel in the Streamlit sidebar (or upload files directly from `data/samples/`):

1. **System Readiness Check:** Point out the sidebar confirming SQLite (`8` seeded vendors), 4-class Classifier, Isolation Forest, and RapidOCR are all online and offline-capable.
2. **Normal Invoice (`sample_01_normal_invoice.pdf`):** Click **Normal invoice (PDF)** -> classified as `Invoice`, fields extracted (`Apex Supplies Pvt Ltd`, `INV-2026-1041`, `INR 11,800.00`), `Low` risk. Click **Approve document**.
3. **Duplicate Invoice Scan (`sample_02_duplicate_invoice.png`):** Click **Duplicate invoice (PNG)** -> processed via OpenCV + RapidOCR, matched against seeded `INV-2026-0988`, flagged `High` risk with `DUPLICATE_DOC_ID` and `DUPLICATE_VENDOR_AMOUNT_DATE`.
4. **Amount Outlier + Vendor History Context (`sample_03_outlier_invoice.pdf`):** Click **Outlier invoice (PDF)** -> `INR 48,500.00` (~4.1x vendor average) triggers `AMOUNT_OUTLIER_IF` (`High` risk). Scroll to **Vendor history context** to show the historical baseline KPIs and Apache ECharts bar comparison with the average line. Click **Flag for audit**.
5. **Multi-Class Separation (`sample_04_receipt.png`, `sample_05_contract.pdf`, `sample_06_bank_statement.pdf`):** Click each sample to demonstrate `Receipt` (OCR), `Contract` (2-page PDF), and `Bank Statement` classification.
6. **Review Queue Filtering & Audit Drawer:** In **Processed documents review queue**, filter by `High` risk and `Flagged` status, then click **Inspect** on a row to open the right-side audit drawer.
7. **Graceful Error Handling (Optional):** Upload a non-PDF/invalid file to show the clean validation error banner without crashing the app.
