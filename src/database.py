"""SQLite persistence layer for DocSentinel (Phase 1).

Manages the 4 normalized tables (`vendors`, `documents`, `historical_transactions`,
`risk_flags`), idempotent baseline seeding, vendor normalization/lookup, duplicate
detection queries, and document review CRUD operations.
"""

from __future__ import annotations

import csv
import math
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.config import (
    ALLOWED_REVIEW_UPDATES,
    DB_PATH,
    DEFAULT_CURRENCY,
    DEFAULT_LIST_LIMIT,
    FINANCIAL_DOC_CLASSES,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_LIST_LIMIT,
    REVIEW_STATUSES,
    RISK_LEVELS,
    SEEDED_HISTORY_CSV,
    DocSentinelError,
    normalize_vendor_name,
    sanitize_filename,
    utc_now_iso,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vendors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'png', 'jpg', 'jpeg')),
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes > 0 AND file_size_bytes <= 10485760),
    page_count INTEGER NOT NULL DEFAULT 1 CHECK (page_count >= 1 AND page_count <= 5),
    extraction_source TEXT NOT NULL CHECK (extraction_source IN ('digital_pdf', 'ocr', 'hybrid')),
    raw_text TEXT,
    predicted_class TEXT NOT NULL CHECK (
        predicted_class IN ('Invoice', 'Receipt', 'Contract', 'Bank Statement', 'Uncertain')
    ),
    classification_confidence REAL NOT NULL CHECK (
        classification_confidence >= 0.0 AND classification_confidence <= 1.0
    ),
    vendor_id INTEGER REFERENCES vendors(id) ON DELETE SET NULL,
    extracted_vendor_name TEXT,
    extracted_doc_number TEXT,
    extracted_date TEXT,
    extracted_total_amount REAL,
    extracted_tax_amount REAL,
    currency TEXT DEFAULT 'INR',
    risk_score INTEGER NOT NULL CHECK (risk_score >= 0 AND risk_score <= 100),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    review_status TEXT NOT NULL DEFAULT 'Pending' CHECK (
        review_status IN ('Pending', 'Approved', 'Flagged')
    ),
    reviewed_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id INTEGER NOT NULL REFERENCES vendors(id) ON DELETE CASCADE,
    source_document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
    doc_number TEXT,
    doc_type TEXT NOT NULL CHECK (doc_type IN ('Invoice', 'Receipt')),
    transaction_date TEXT NOT NULL,
    total_amount REAL NOT NULL CHECK (total_amount >= 0.0),
    is_seeded INTEGER NOT NULL DEFAULT 0 CHECK (is_seeded IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    flag_code TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('Low', 'Medium', 'High')),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_file_hash
    ON documents(file_hash);

CREATE INDEX IF NOT EXISTS idx_hist_tx_vendor_doc_number
    ON historical_transactions(vendor_id, doc_number);

CREATE INDEX IF NOT EXISTS idx_hist_tx_vendor_amount_date
    ON historical_transactions(vendor_id, total_amount, transaction_date);
"""


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a parameterized SQLite connection with foreign keys enabled."""
    resolved_path = Path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all DocSentinel SQLite tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def _get_or_create_vendor_conn(conn: sqlite3.Connection, name: str) -> dict[str, Any]:
    """Look up or insert a vendor inside an active SQLite transaction."""
    cleaned_display = " ".join(name.split()).strip()
    normalized = normalize_vendor_name(cleaned_display)
    if not normalized:
        raise ValueError("Vendor name must contain at least one alphanumeric character.")

    row = conn.execute(
        "SELECT id, name, normalized_name, created_at FROM vendors WHERE normalized_name = ?;",
        (normalized,),
    ).fetchone()
    if row is not None:
        return dict(row)

    created_at = utc_now_iso()
    cursor = conn.execute(
        "INSERT INTO vendors (name, normalized_name, created_at) VALUES (?, ?, ?);",
        (cleaned_display, normalized, created_at),
    )
    return {
        "id": int(cursor.lastrowid),
        "name": cleaned_display,
        "normalized_name": normalized,
        "created_at": created_at,
    }


def get_or_create_vendor(name: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return canonical vendor record, creating it if not already present."""
    with get_connection(db_path) as conn:
        return _get_or_create_vendor_conn(conn, name)


def find_vendor_by_name(name: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Look up a vendor by normalized name without creating a new row."""
    normalized = normalize_vendor_name(name)
    if not normalized:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, normalized_name, created_at FROM vendors WHERE normalized_name = ?;",
            (normalized,),
        ).fetchone()
        return dict(row) if row is not None else None


def seed_database(
    csv_path: Path = SEEDED_HISTORY_CSV,
    db_path: Path = DB_PATH,
) -> int:
    """Idempotently seed vendors and baseline transactions from CSV on first launch.

    Returns the number of newly inserted historical transaction rows (0 if already seeded).
    """
    init_db(db_path)
    resolved_csv = Path(csv_path)
    if not resolved_csv.exists():
        raise FileNotFoundError(f"Seeded vendor history CSV not found: {resolved_csv}")

    with get_connection(db_path) as conn:
        existing_seeded = conn.execute(
            "SELECT COUNT(*) AS cnt FROM historical_transactions WHERE is_seeded = 1;"
        ).fetchone()
        if existing_seeded is not None and int(existing_seeded["cnt"]) > 0:
            return 0

        inserted = 0
        now_ts = utc_now_iso()
        with resolved_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                vendor_name = (row.get("vendor_name") or "").strip()
                doc_number = (row.get("doc_number") or "").strip() or None
                doc_type = (row.get("doc_type") or "Invoice").strip()
                tx_date = (row.get("transaction_date") or "").strip()
                amount = float(row["total_amount"])

                vendor = _get_or_create_vendor_conn(conn, vendor_name)
                conn.execute(
                    """
                    INSERT INTO historical_transactions (
                        vendor_id, source_document_id, doc_number, doc_type,
                        transaction_date, total_amount, is_seeded, created_at
                    ) VALUES (?, NULL, ?, ?, ?, ?, 1, ?);
                    """,
                    (vendor["id"], doc_number, doc_type, tx_date, amount, now_ts),
                )
                inserted += 1
        return inserted


def ensure_database_ready(
    db_path: Path = DB_PATH,
    csv_path: Path = SEEDED_HISTORY_CSV,
) -> None:
    """Initialize schema and ensure baseline vendor history is seeded."""
    init_db(db_path)
    if Path(csv_path).exists():
        seed_database(csv_path=csv_path, db_path=db_path)


def check_duplicates(
    file_hash: str,
    vendor_id: int | None = None,
    doc_number: str | None = None,
    total_amount: float | None = None,
    transaction_date: str | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Check for exact file hash duplicates, matching doc numbers, and matching V+A+D."""
    with get_connection(db_path) as conn:
        file_rows = conn.execute(
            """
            SELECT id AS document_id, filename, created_at
            FROM documents
            WHERE file_hash = ?
            ORDER BY created_at DESC;
            """,
            (file_hash,),
        ).fetchall()
        exact_file_matches = [dict(r) for r in file_rows]

        doc_number_matches: list[dict[str, Any]] = []
        cleaned_doc_num = (doc_number or "").strip()
        if vendor_id is not None and cleaned_doc_num:
            doc_num_rows = conn.execute(
                """
                SELECT id, source_document_id, doc_number, doc_type,
                       transaction_date, total_amount, is_seeded
                FROM historical_transactions
                WHERE vendor_id = ?
                  AND doc_number IS NOT NULL
                  AND LOWER(TRIM(doc_number)) = LOWER(TRIM(?))
                ORDER BY transaction_date DESC;
                """,
                (vendor_id, cleaned_doc_num),
            ).fetchall()
            doc_number_matches = [dict(r) for r in doc_num_rows]
            if not doc_number_matches:
                # Fallback to documents table in case an earlier upload lacked total_amount.
                doc_table_rows = conn.execute(
                    """
                    SELECT id AS source_document_id, extracted_doc_number AS doc_number,
                           predicted_class AS doc_type, extracted_date AS transaction_date,
                           extracted_total_amount AS total_amount, 0 AS is_seeded
                    FROM documents
                    WHERE vendor_id = ?
                      AND extracted_doc_number IS NOT NULL
                      AND LOWER(TRIM(extracted_doc_number)) = LOWER(TRIM(?))
                    ORDER BY created_at DESC;
                    """,
                    (vendor_id, cleaned_doc_num),
                ).fetchall()
                doc_number_matches = [dict(r) for r in doc_table_rows]

        vendor_amount_date_matches: list[dict[str, Any]] = []
        cleaned_date = (transaction_date or "").strip()
        if vendor_id is not None and total_amount is not None and cleaned_date:
            vad_rows = conn.execute(
                """
                SELECT id, source_document_id, doc_number, doc_type,
                       transaction_date, total_amount, is_seeded
                FROM historical_transactions
                WHERE vendor_id = ?
                  AND ABS(total_amount - ?) < 0.01
                  AND transaction_date = ?
                ORDER BY id DESC;
                """,
                (vendor_id, float(total_amount), cleaned_date),
            ).fetchall()
            vendor_amount_date_matches = [dict(r) for r in vad_rows]

    return {
        "has_exact_file_duplicate": len(exact_file_matches) > 0,
        "exact_file_matches": exact_file_matches,
        "has_doc_number_duplicate": len(doc_number_matches) > 0,
        "doc_number_matches": doc_number_matches,
        "has_vendor_amount_date_duplicate": len(vendor_amount_date_matches) > 0,
        "vendor_amount_date_matches": vendor_amount_date_matches,
    }


def _fetch_vendor_history_conn(
    conn: sqlite3.Connection,
    vendor_id: int,
    recent_limit: int = 20,
    exclude_document_id: str | None = None,
    exclude_flagged: bool = False,
) -> dict[str, Any] | None:
    """Fetch vendor baseline summary and recent transactions on an open connection."""
    vendor_row = conn.execute(
        "SELECT id, name FROM vendors WHERE id = ?;",
        (vendor_id,),
    ).fetchone()
    if vendor_row is None:
        return None

    conditions = ["h.vendor_id = ?"]
    params: list[Any] = [vendor_id]
    if exclude_document_id is not None:
        conditions.append("(h.source_document_id IS NULL OR h.source_document_id != ?)")
        params.append(exclude_document_id)
    if exclude_flagged:
        conditions.append("(d.review_status IS NULL OR d.review_status != 'Flagged')")

    where_clause = " AND ".join(conditions)
    join_sql = (
        "LEFT JOIN documents d ON h.source_document_id = d.id"
        if exclude_flagged
        else ""
    )

    agg = conn.execute(
        f"""
        SELECT
            COUNT(*) AS transaction_count,
            COALESCE(AVG(h.total_amount), 0.0) AS avg_amount,
            COALESCE(MIN(h.total_amount), 0.0) AS min_amount,
            COALESCE(MAX(h.total_amount), 0.0) AS max_amount
        FROM historical_transactions h
        {join_sql}
        WHERE {where_clause};
        """,
        tuple(params),
    ).fetchone()

    tx_rows = conn.execute(
        f"""
        SELECT h.id, h.doc_number, h.doc_type, h.transaction_date, h.total_amount, h.is_seeded
        FROM historical_transactions h
        {join_sql}
        WHERE {where_clause}
        ORDER BY h.transaction_date DESC, h.id DESC
        LIMIT ?;
        """,
        (*params, recent_limit),
    ).fetchall()

    recent_transactions = [
        {
            "id": int(r["id"]),
            "doc_number": r["doc_number"],
            "doc_type": r["doc_type"],
            "transaction_date": r["transaction_date"],
            "total_amount": round(float(r["total_amount"]), 2),
            "is_seeded": bool(r["is_seeded"]),
        }
        for r in tx_rows
    ]

    return {
        "vendor_id": int(vendor_row["id"]),
        "vendor_name": vendor_row["name"],
        "summary": {
            "transaction_count": int(agg["transaction_count"]),
            "avg_amount": round(float(agg["avg_amount"]), 2),
            "min_amount": round(float(agg["min_amount"]), 2),
            "max_amount": round(float(agg["max_amount"]), 2),
        },
        "recent_transactions": recent_transactions,
    }


def get_vendor_history(
    vendor_id: int,
    db_path: Path = DB_PATH,
    recent_limit: int = 20,
    exclude_document_id: str | None = None,
    exclude_flagged: bool = False,
) -> dict[str, Any] | None:
    """Retrieve historical summary metrics and recent transactions for one vendor."""
    with get_connection(db_path) as conn:
        return _fetch_vendor_history_conn(
            conn,
            vendor_id=vendor_id,
            recent_limit=recent_limit,
            exclude_document_id=exclude_document_id,
            exclude_flagged=exclude_flagged,
        )


def get_vendor_baseline_stats(
    vendor_id: int,
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    """Return full-history baseline statistics (count, avg, std, min, max) for a vendor."""
    with get_connection(db_path) as conn:
        vendor_row = conn.execute(
            "SELECT id, name FROM vendors WHERE id = ?;",
            (vendor_id,),
        ).fetchone()
        if vendor_row is None:
            return None

        rows = conn.execute(
            """
            SELECT h.total_amount
            FROM historical_transactions h
            LEFT JOIN documents d ON h.source_document_id = d.id
            WHERE h.vendor_id = ?
              AND (d.review_status IS NULL OR d.review_status != 'Flagged');
            """,
            (vendor_id,),
        ).fetchall()

    amounts = [float(r["total_amount"]) for r in rows]
    count = len(amounts)
    if count == 0:
        return {
            "vendor_id": int(vendor_row["id"]),
            "vendor_name": vendor_row["name"],
            "past_count": 0,
            "avg_amount": 0.0,
            "std_amount": 0.0,
            "min_amount": 0.0,
            "max_amount": 0.0,
        }

    avg_amount = sum(amounts) / count
    if count > 1:
        variance = sum((val - avg_amount) ** 2 for val in amounts) / (count - 1)
        std_amount = math.sqrt(variance)
    else:
        std_amount = 0.0

    return {
        "vendor_id": int(vendor_row["id"]),
        "vendor_name": vendor_row["name"],
        "past_count": count,
        "avg_amount": round(avg_amount, 2),
        "std_amount": round(std_amount, 2),
        "min_amount": round(min(amounts), 2),
        "max_amount": round(max(amounts), 2),
    }


def _format_document_record(
    doc_row: sqlite3.Row,
    flag_rows: list[sqlite3.Row],
    vendor_history_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the API-compliant document detail dictionary from database rows."""
    confidence = float(doc_row["classification_confidence"])
    predicted_class = doc_row["predicted_class"]
    low_confidence = predicted_class == "Uncertain" or confidence < LOW_CONFIDENCE_THRESHOLD

    return {
        "document_id": doc_row["id"],
        "filename": doc_row["filename"],
        "file_type": doc_row["file_type"],
        "page_count": int(doc_row["page_count"]),
        "extraction_source": doc_row["extraction_source"],
        "raw_text": doc_row["raw_text"] or "",
        "classification": {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "low_confidence": low_confidence,
        },
        "extracted_fields": {
            "vendor_id": doc_row["vendor_id"],
            "vendor_name": doc_row["extracted_vendor_name"],
            "document_number": doc_row["extracted_doc_number"],
            "date": doc_row["extracted_date"],
            "total_amount": doc_row["extracted_total_amount"],
            "tax_amount": doc_row["extracted_tax_amount"],
            "currency": doc_row["currency"] or DEFAULT_CURRENCY,
        },
        "risk": {
            "score": int(doc_row["risk_score"]),
            "level": doc_row["risk_level"],
            "flags": [
                {
                    "flag_code": f["flag_code"],
                    "severity": f["severity"],
                    "message": f["message"],
                }
                for f in flag_rows
            ],
            "vendor_history": vendor_history_summary,
        },
        "review_status": doc_row["review_status"],
        "reviewed_at": doc_row["reviewed_at"],
        "created_at": doc_row["created_at"],
    }


def save_document_result(
    *,
    filename: str,
    file_hash: str,
    file_type: str,
    file_size_bytes: int,
    page_count: int,
    extraction_source: str,
    raw_text: str,
    predicted_class: str,
    classification_confidence: float,
    extracted_fields: dict[str, Any],
    risk_score: int,
    risk_level: str,
    flags: list[dict[str, str]],
    vendor_history_summary: dict[str, Any] | None = None,
    document_id: str | None = None,
    review_status: str = "Pending",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Persist a processed document, its risk flags, and financial transaction record."""
    doc_id = document_id or str(uuid.uuid4())
    safe_name = sanitize_filename(filename)
    created_at = utc_now_iso()

    vendor_id = extracted_fields.get("vendor_id")
    vendor_name = extracted_fields.get("vendor_name")
    doc_number = extracted_fields.get("document_number")
    doc_date = extracted_fields.get("date")
    total_amount = extracted_fields.get("total_amount")
    tax_amount = extracted_fields.get("tax_amount")
    currency = extracted_fields.get("currency") or DEFAULT_CURRENCY

    with get_connection(db_path) as conn:
        if vendor_id is None and vendor_name:
            vendor = _get_or_create_vendor_conn(conn, str(vendor_name))
            vendor_id = vendor["id"]

        conn.execute(
            """
            INSERT INTO documents (
                id, filename, file_hash, file_type, file_size_bytes, page_count,
                extraction_source, raw_text, predicted_class, classification_confidence,
                vendor_id, extracted_vendor_name, extracted_doc_number, extracted_date,
                extracted_total_amount, extracted_tax_amount, currency,
                risk_score, risk_level, review_status, reviewed_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?);
            """,
            (
                doc_id,
                safe_name,
                file_hash,
                file_type.lower(),
                int(file_size_bytes),
                int(page_count),
                extraction_source,
                raw_text,
                predicted_class,
                float(classification_confidence),
                vendor_id,
                vendor_name,
                doc_number,
                doc_date,
                float(total_amount) if total_amount is not None else None,
                float(tax_amount) if tax_amount is not None else None,
                currency,
                int(risk_score),
                risk_level,
                review_status,
                created_at,
            ),
        )

        for flag in flags:
            conn.execute(
                """
                INSERT INTO risk_flags (document_id, flag_code, severity, message, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (doc_id, flag["flag_code"], flag["severity"], flag["message"], created_at),
            )

        # Log financial documents with valid vendor + non-negative amount into history
        # so subsequent uploads detect duplicates against newly processed documents too.
        if (
            predicted_class in FINANCIAL_DOC_CLASSES
            and vendor_id is not None
            and total_amount is not None
            and float(total_amount) >= 0.0
        ):
            tx_date = doc_date or created_at[:10]
            conn.execute(
                """
                INSERT INTO historical_transactions (
                    vendor_id, source_document_id, doc_number, doc_type,
                    transaction_date, total_amount, is_seeded, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?);
                """,
                (
                    vendor_id,
                    doc_id,
                    doc_number,
                    predicted_class,
                    tx_date,
                    float(total_amount),
                    created_at,
                ),
            )

        doc_row = conn.execute("SELECT * FROM documents WHERE id = ?;", (doc_id,)).fetchone()
        flag_rows = conn.execute(
            "SELECT flag_code, severity, message FROM risk_flags WHERE document_id = ? ORDER BY id ASC;",
            (doc_id,),
        ).fetchall()

        resolved_history = vendor_history_summary
        if resolved_history is None and vendor_id is not None:
            history = _fetch_vendor_history_conn(
                conn,
                vendor_id=int(vendor_id),
                exclude_document_id=doc_id,
                exclude_flagged=True,
            )
            if history is not None:
                resolved_history = {
                    "past_count": history["summary"]["transaction_count"],
                    "avg_amount": history["summary"]["avg_amount"],
                    "max_amount": history["summary"]["max_amount"],
                }

    return _format_document_record(doc_row, flag_rows, resolved_history)


def list_documents(
    risk_level: str | None = None,
    review_status: str | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """List processed documents ordered newest-first for the review queue."""
    bounded_limit = max(1, min(int(limit), MAX_LIST_LIMIT))
    clauses: list[str] = []
    params: list[Any] = []

    if risk_level is not None:
        if risk_level not in RISK_LEVELS:
            raise ValueError(
                f"Invalid risk_level filter '{risk_level}'. Expected one of {RISK_LEVELS}."
            )
        clauses.append("risk_level = ?")
        params.append(risk_level)

    if review_status is not None:
        if review_status not in REVIEW_STATUSES:
            raise DocSentinelError(
                "INVALID_REVIEW_STATUS",
                f"Invalid review_status filter '{review_status}'.",
                400,
            )
        clauses.append("review_status = ?")
        params.append(review_status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(bounded_limit)

    query = f"""
        SELECT
            id AS document_id,
            filename,
            predicted_class,
            classification_confidence AS confidence,
            extracted_vendor_name,
            extracted_doc_number,
            extracted_total_amount,
            risk_score,
            risk_level,
            review_status,
            created_at
        FROM documents
        {where_sql}
        ORDER BY created_at DESC, rowid DESC
        LIMIT ?;
    """

    with get_connection(db_path) as conn:
        rows = conn.execute(query, tuple(params)).fetchall()

    return [
        {
            "document_id": r["document_id"],
            "filename": r["filename"],
            "predicted_class": r["predicted_class"],
            "confidence": round(float(r["confidence"]), 4),
            "extracted_vendor_name": r["extracted_vendor_name"],
            "extracted_doc_number": r["extracted_doc_number"],
            "extracted_total_amount": r["extracted_total_amount"],
            "risk_score": int(r["risk_score"]),
            "risk_level": r["risk_level"],
            "review_status": r["review_status"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_document(document_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Retrieve full details and associated risk flags for a single processed document."""
    with get_connection(db_path) as conn:
        doc_row = conn.execute("SELECT * FROM documents WHERE id = ?;", (document_id,)).fetchone()
        if doc_row is None:
            return None

        flag_rows = conn.execute(
            "SELECT flag_code, severity, message FROM risk_flags WHERE document_id = ? ORDER BY id ASC;",
            (document_id,),
        ).fetchall()

        vendor_history_summary: dict[str, Any] | None = None
        if doc_row["vendor_id"] is not None:
            history = _fetch_vendor_history_conn(
                conn,
                vendor_id=int(doc_row["vendor_id"]),
                exclude_document_id=document_id,
                exclude_flagged=True,
            )
            if history is not None:
                vendor_history_summary = {
                    "past_count": history["summary"]["transaction_count"],
                    "avg_amount": history["summary"]["avg_amount"],
                    "max_amount": history["summary"]["max_amount"],
                }

    return _format_document_record(doc_row, flag_rows, vendor_history_summary)


def update_review_status(
    document_id: str,
    review_status: str,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Update a processed document's audit decision to 'Approved' or 'Flagged'."""
    if review_status not in ALLOWED_REVIEW_UPDATES:
        raise DocSentinelError(
            "INVALID_REVIEW_STATUS",
            f"Review status must be one of {ALLOWED_REVIEW_UPDATES}, got '{review_status}'.",
        )

    reviewed_at = utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE documents SET review_status = ?, reviewed_at = ? WHERE id = ?;",
            (review_status, reviewed_at, document_id),
        )
        if cursor.rowcount == 0:
            raise DocSentinelError(
                "NOT_FOUND",
                f"Document '{document_id}' does not exist.",
            )

    return {
        "document_id": document_id,
        "review_status": review_status,
        "reviewed_at": reviewed_at,
    }


def get_seeded_vendor_count(db_path: Path = DB_PATH) -> int:
    """Return the count of distinct vendors that have pre-seeded baseline history."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT vendor_id) AS cnt FROM historical_transactions WHERE is_seeded = 1;"
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0
