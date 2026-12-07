# API Documentation — DocSentinel (Phase 1)

**Base Path (Logical REST Contract):** `/api/v1`  
**Phase 1 Execution Mode:** In-Process Python Service Layer (`src/pipeline.py` & `src/database.py`) called directly by `app.py` (Streamlit).  
**Related Docs:** [SRS.md](./SRS.md) | [ARCHITECTURE.md](./ARCHITECTURE.md)

> **Architecture Note:** Because DocSentinel Phase 1 uses an all-Python Streamlit stack, these endpoints are invoked directly as Python service functions in Phase 1 (eliminating separate server/CORS overhead), while preserving strict REST-style request/response contracts for clean frontend-backend decoupling and effortless Phase 2 FastAPI exposure.

---

## Endpoint Summary

| Method | Logical Endpoint | Phase 1 Python Call | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/documents/analyze` | `pipeline.analyze_document(file_bytes, filename)` | Upload and analyze a single PDF or image |
| `GET` | `/api/v1/documents` | `database.list_documents(risk_level, review_status, limit)` | List processed documents in the review queue |
| `GET` | `/api/v1/documents/{document_id}` | `database.get_document(document_id)` | Retrieve full details and risk flags for one document |
| `PATCH` | `/api/v1/documents/{document_id}/review` | `database.update_review_status(document_id, review_status)` | Mark a document as `Approved` or `Flagged` |
| `GET` | `/api/v1/vendors/{vendor_id}/history` | `database.get_vendor_history(vendor_id)` | Retrieve vendor summary metrics and past transactions |
| `GET` | `/api/v1/health` | `pipeline.health_check()` | Verify OCR engine, trained models, and database readiness |

---

## 1. Analyze Document

Runs validation, preprocessing, text extraction/OCR, 4-class classification, financial entity extraction, duplicate checks, and Isolation Forest anomaly scoring, then persists the result to SQLite.

* **Method & Path:** `POST /api/v1/documents/analyze`
* **Phase 1 Mapping:** `src.pipeline.analyze_document(file_bytes: bytes, filename: str) -> dict`
* **Request Content-Type:** `multipart/form-data`

### Request Body
| Field | Type | Required | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | `binary` | Yes | `.pdf`, `.png`, `.jpg`, `.jpeg`; `<= 10 MB`; PDF `<= 5` pages | Document file to analyze |

### Success Response (`201 Created`)
```json
{
  "status": "success",
  "data": {
    "document_id": "8c9f4c2e-3b1d-4d6f-9a21-6e2d18c4a101",
    "filename": "apex_invoice_1042.pdf",
    "file_type": "pdf",
    "page_count": 1,
    "extraction_source": "digital_pdf",
    "raw_text": "INVOICE #INV-2026-1042\nVendor: Apex Supplies Pvt Ltd\nDate: 2026-11-28\nTotal: INR 48,500.00",
    "classification": {
      "predicted_class": "Invoice",
      "confidence": 0.94,
      "low_confidence": false
    },
    "extracted_fields": {
      "vendor_id": 3,
      "vendor_name": "Apex Supplies Pvt Ltd",
      "document_number": "INV-2026-1042",
      "date": "2026-11-28",
      "total_amount": 48500.0,
      "tax_amount": 7398.31,
      "currency": "INR"
    },
    "risk": {
      "score": 82,
      "level": "High",
      "flags": [
        {
          "flag_code": "AMOUNT_OUTLIER_IF",
          "severity": "High",
          "message": "Amount (48,500.00) is 4.1x above vendor historical average (11,800.00) and flagged by Isolation Forest."
        }
      ],
      "vendor_history": {
        "past_count": 12,
        "avg_amount": 11800.0,
        "max_amount": 15200.0
      }
    },
    "review_status": "Pending",
    "created_at": "2026-12-06T16:30:10Z"
  }
}
```

### Error Responses
* `400 Bad Request`: Unsupported extension, empty file, file `> 10 MB`, or PDF `> 5` pages.
* `422 Unprocessable Entity`: Corrupted/encrypted file or blank OCR text (`< 20` readable characters).
* `500 Internal Server Error`: Missing ML model artifact or unexpected pipeline failure.

---

## 2. List Processed Documents

Returns a summary list of processed documents ordered newest-first for the review queue.

* **Method & Path:** `GET /api/v1/documents`
* **Phase 1 Mapping:** `src.database.list_documents(risk_level: str | None = None, review_status: str | None = None, limit: int = 50) -> list[dict]`

### Query Parameters
| Parameter | Type | Required | Allowed Values |
| :--- | :--- | :--- | :--- |
| `risk_level` | `string` | No | `Low`, `Medium`, `High` |
| `review_status` | `string` | No | `Pending`, `Approved`, `Flagged` |
| `limit` | `integer` | No | `1` to `200` (default `50`) |

### Success Response (`200 OK`)
```json
{
  "status": "success",
  "data": {
    "count": 2,
    "documents": [
      {
        "document_id": "8c9f4c2e-3b1d-4d6f-9a21-6e2d18c4a101",
        "filename": "apex_invoice_1042.pdf",
        "predicted_class": "Invoice",
        "confidence": 0.94,
        "extracted_vendor_name": "Apex Supplies Pvt Ltd",
        "extracted_doc_number": "INV-2026-1042",
        "extracted_total_amount": 48500.0,
        "risk_score": 82,
        "risk_level": "High",
        "review_status": "Pending",
        "created_at": "2026-12-06T16:30:10Z"
      },
      {
        "document_id": "19e7a04b-9e0a-4a55-b189-1219ab43c900",
        "filename": "metro_receipt_209.png",
        "predicted_class": "Receipt",
        "confidence": 0.89,
        "extracted_vendor_name": "Metro Office Mart",
        "extracted_doc_number": "RCP-209",
        "extracted_total_amount": 1450.0,
        "risk_score": 12,
        "risk_level": "Low",
        "review_status": "Approved",
        "created_at": "2026-12-06T16:22:04Z"
      }
    ]
  }
}
```

---

## 3. Get Single Document Details

Fetches full details, extracted text, and all associated risk flags for one processed document.

* **Method & Path:** `GET /api/v1/documents/{document_id}`
* **Phase 1 Mapping:** `src.database.get_document(document_id: str) -> dict | None`

### Path Parameters
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `document_id` | `string` (UUID) | Yes | Unique ID of the processed document |

### Success Response (`200 OK`)
Returns the same document object structure shown under `data` in `POST /api/v1/documents/analyze`.

### Error Responses
* `404 Not Found`: No document exists with the given `document_id`.

---

## 4. Update Document Review Status

Updates a processed document's human audit decision (`Approved` or `Flagged`).

* **Method & Path:** `PATCH /api/v1/documents/{document_id}/review`
* **Phase 1 Mapping:** `src.database.update_review_status(document_id: str, review_status: str) -> dict`
* **Request Content-Type:** `application/json`

### Request Body
```json
{
  "review_status": "Flagged"
}
```
| Field | Type | Required | Allowed Values |
| :--- | :--- | :--- | :--- |
| `review_status` | `string` | Yes | `Approved`, `Flagged` |

### Success Response (`200 OK`)
```json
{
  "status": "success",
  "data": {
    "document_id": "8c9f4c2e-3b1d-4d6f-9a21-6e2d18c4a101",
    "review_status": "Flagged",
    "reviewed_at": "2026-12-06T16:35:00Z"
  }
}
```

### Error Responses
* `400 Bad Request`: `review_status` is not `Approved` or `Flagged`.
* `404 Not Found`: `document_id` does not exist.

---

## 5. Get Vendor Transaction History

Retrieves historical transaction baselines and past records for a matched vendor so the UI can explain why a new invoice was flagged.

* **Method & Path:** `GET /api/v1/vendors/{vendor_id}/history`
* **Phase 1 Mapping:** `src.database.get_vendor_history(vendor_id: int, recent_limit: int = 20, exclude_document_id: str | None = None, exclude_flagged: bool = False) -> dict | None`

### Path Parameters
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `vendor_id` | `integer` | Yes | Internal vendor ID |

### Success Response (`200 OK`)
```json
{
  "status": "success",
  "data": {
    "vendor_id": 3,
    "vendor_name": "Apex Supplies Pvt Ltd",
    "summary": {
      "transaction_count": 12,
      "avg_amount": 11800.0,
      "min_amount": 8400.0,
      "max_amount": 15200.0
    },
    "recent_transactions": [
      {
        "id": 24,
        "doc_number": "INV-2026-0988",
        "doc_type": "Invoice",
        "transaction_date": "2026-10-19",
        "total_amount": 12450.0,
        "is_seeded": true
      }
    ]
  }
}
```

### Error Responses
* `404 Not Found`: `vendor_id` does not exist.

---

## 6. System Health Check

Verifies that trained ML models, OCR engine, and SQLite database are initialized and ready.

* **Method & Path:** `GET /api/v1/health`
* **Phase 1 Mapping:** `src.pipeline.health_check() -> dict`

### Success Response (`200 OK`)
```json
{
  "status": "success",
  "data": {
    "database_ready": true,
    "classifier_loaded": true,
    "anomaly_model_loaded": true,
    "ocr_ready": true,
    "seeded_vendors_count": 8
  }
}
```

---

## Standard Error Format

All error conditions return a uniform JSON structure (and equivalent structured exception/dict in Phase 1 Python calls):

```json
{
  "status": "error",
  "error": {
    "code": "INVALID_FILE_TYPE",
    "message": "Unsupported file type '.docx'. Please upload a PDF, PNG, JPG, or JPEG file.",
    "http_status": 400
  }
}
```

| Error Code | HTTP Status | Trigger Condition |
| :--- | :--- | :--- |
| `INVALID_FILE_TYPE` | `400` | File extension or header is not `pdf`, `png`, `jpg`, or `jpeg` |
| `FILE_TOO_LARGE` | `400` | File exceeds `10 MB` or is `0` bytes |
| `PAGE_LIMIT_EXCEEDED` | `400` | PDF exceeds `5` pages |
| `INVALID_REVIEW_STATUS` | `400` | Review status is not `Approved` or `Flagged` |
| `NOT_FOUND` | `404` | Requested `document_id` or `vendor_id` does not exist |
| `UNREADABLE_DOCUMENT` | `422` | Corrupted/encrypted file or blank OCR text (`< 20` characters) |
| `MODEL_NOT_READY` | `500` | `.joblib` model file missing or failed to load |
| `INTERNAL_ERROR` | `500` | Unexpected database or runtime exception |
