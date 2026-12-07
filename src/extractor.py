"""Financial entity extraction module (Regex + spaCy NER) for DocSentinel."""

from __future__ import annotations

import re
import threading
from datetime import datetime
from typing import Any

import spacy

from src.config import DEFAULT_CURRENCY, FINANCIAL_DOC_CLASSES, DocSentinelError

_NLP_LOCK = threading.Lock()
_NLP_INSTANCE: Any | None = None

_IGNORED_ORG_TERMS: frozenset[str] = frozenset(
    {
        "tax invoice",
        "commercial invoice",
        "payment receipt",
        "retail pos receipt",
        "official acknowledgement receipt",
        "gst",
        "cgst",
        "sgst",
        "gstin",
        "neft",
        "rtgs",
        "imps",
        "upi",
        "subtotal",
        "sub total",
        "total",
        "inr",
        "usd",
        "eur",
        "gbp",
        "net 30",
        "net 15",
    }
)

_BUYER_LINE_RE = re.compile(
    r"^(?:bill\s*to|billed\s*to|customer|account|received\s*from|ship\s*to)\b",
    re.IGNORECASE,
)

_CURRENCY_TOKEN_RE = r"(?:INR|Rs\.?|USD|US\$|EUR|GBP|₹|\$|€|£)"
_AMOUNT_CAPTURE_RE = (
    r"((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?)"
    r"(?![0-9,])(?!\.\d)(?!\s*%)(?!\s*[-/]\d)"
)

_VENDOR_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:from\s+vendor|vendor\s+name|vendor|merchant\s+name|merchant|"
        r"supplier\s+name|supplier|issued\s+by|billed\s+by)\s*(?::|-)\s*(.+)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"^(.+?)\s+-\s+RETAIL\s+POS\s+RECEIPT\b",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"^([A-Za-z0-9&.,'()\- ]{3,80})\nGSTIN\s*(?::|-)",
        re.IGNORECASE | re.MULTILINE,
    ),
)

_DOC_NUMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:commercial\s+)?invoice\s*(?:number|no\.?|id|#)\s*(?::|-|#)?\s*"
        r"([A-Z0-9][A-Z0-9/-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:voucher\s*/\s*)?receipt\s*(?:number|no\.?|id|#)\s*(?::|-|#)?\s*"
        r"([A-Z0-9][A-Z0-9/-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdoc(?:ument)?\s*id\s*(?::|-|#)?\s*([A-Z0-9][A-Z0-9/-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\binvoice\s*#\s*([A-Z0-9][A-Z0-9/-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bref(?:erence)?\s*(?:no\.?|number)?\s*(?::|-|#)\s*([A-Z0-9][A-Z0-9/-]{2,})",
        re.IGNORECASE,
    ),
)

_DATE_TOKEN_RE = re.compile(
    r"\b("
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{4}"
    r"|\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}"
    r")\b"
)

_LABELED_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:invoice\s+date|date\s+of\s+issue|billing\s+date|transaction\s+date|"
        r"receipt\s+date|dated)\s*(?::|-)\s*([^\n|]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdate\s*(?::|-)\s*([^\n|]+)",
        re.IGNORECASE,
    ),
)

_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:grand\s+total\s+(?:payable|paid)|total\s+amount\s+due|total\s+amount|"
        rf"invoice\s+total|total\s+payable|total\s+paid|total\s+charged|net\s+payable)\b"
        rf"\s*(?::|-)?\s*(?:{_CURRENCY_TOKEN_RE}\s*)?{_AMOUNT_CAPTURE_RE}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bamount\s+tendered(?:\s*\([^)]*\))?\s*(?::|-)?\s*"
        rf"(?:{_CURRENCY_TOKEN_RE}\s*)?{_AMOUNT_CAPTURE_RE}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\btotal\b\s*(?::|-)\s*"
        rf"(?:{_CURRENCY_TOKEN_RE}\s*)?{_AMOUNT_CAPTURE_RE}",
        re.IGNORECASE,
    ),
)

_TAX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:cgst\s*\+\s*sgst|tax\s+amount|tax\s+incl\.?)\s*(?::|-)?\s*"
        rf"(?:{_CURRENCY_TOKEN_RE}\s*)?{_AMOUNT_CAPTURE_RE}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:gst|vat|tax)(?:\s*\([^)]*\))?\s*(?::|-)\s*"
        rf"(?:{_CURRENCY_TOKEN_RE}\s*)?{_AMOUNT_CAPTURE_RE}",
        re.IGNORECASE,
    ),
)


def get_nlp() -> Any:
    """Lazily load and cache the spaCy English NER model (`en_core_web_sm`)."""
    global _NLP_INSTANCE
    if _NLP_INSTANCE is not None:
        return _NLP_INSTANCE

    with _NLP_LOCK:
        if _NLP_INSTANCE is None:
            try:
                _NLP_INSTANCE = spacy.load(
                    "en_core_web_sm",
                    disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
                )
            except Exception as exc:
                raise DocSentinelError(
                    "MODEL_NOT_READY",
                    (
                        "Failed to load spaCy model 'en_core_web_sm'. "
                        f"Run `python -m spacy download en_core_web_sm`: {exc}"
                    ),
                ) from exc
    return _NLP_INSTANCE


def _clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _parse_amount(num_str: str) -> float | None:
    try:
        cleaned = num_str.replace(",", "").strip()
        value = float(cleaned)
        return round(value, 2) if value >= 0 else None
    except ValueError:
        return None


def _normalize_date_str(raw_date: str) -> str | None:
    candidate = _clean_whitespace(raw_date).rstrip(".,;")
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%b %d %Y",
        "%B %d %Y",
    )
    for fmt in formats:
        try:
            parsed = datetime.strptime(candidate, fmt)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _extract_currency(text: str) -> str:
    """Detect canonical ISO currency code from text, defaulting to INR."""
    # Prefer currency appearing near total/amount lines if multiple tokens exist.
    priority_patterns = (
        (r"\bUSD\b|US\$|\$", "USD"),
        (r"\bINR\b|\bRs\.?\b|₹", "INR"),
        (r"\bEUR\b|€", "EUR"),
        (r"\bGBP\b|£", "GBP"),
    )
    total_section_match = re.search(
        r"\b(?:grand\s+total|total\s+amount(?:\s+due)?|total\s+paid|total\s+payable|"
        r"invoice\s+total|amount\s+tendered|total)\b.{0,80}",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    search_targets = [total_section_match.group(0), text] if total_section_match else [text]
    for target in search_targets:
        for pattern, code in priority_patterns:
            if re.search(pattern, target, re.IGNORECASE):
                return code
    return DEFAULT_CURRENCY


def _extract_vendor_name(text: str) -> str | None:
    """Extract vendor/merchant name using explicit labels first, then spaCy ORG NER."""
    for pattern in _VENDOR_LABEL_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(1).split("|")[0]
            candidate = _clean_whitespace(candidate).strip(" :-")
            if candidate and candidate.lower() not in _IGNORED_ORG_TERMS and len(candidate) >= 2:
                return candidate

    # Fallback: run spaCy ORG NER per line (skipping buyer lines) to avoid
    # merging an adjacent header token across newlines.
    candidate_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not _BUYER_LINE_RE.match(line.strip())
    ][:25]
    if not candidate_lines:
        return None

    try:
        nlp = get_nlp()
    except DocSentinelError:
        # Degrade gracefully when NER model is unavailable so regex fields still succeed.
        return None

    for doc in nlp.pipe(candidate_lines):
        for ent in doc.ents:
            if ent.label_ != "ORG":
                continue
            cand = _clean_whitespace(ent.text).strip(" .:-")
            if len(cand) < 3 or cand.lower() in _IGNORED_ORG_TERMS:
                continue
            return cand
    return None


def _extract_document_number(text: str) -> str | None:
    """Extract Invoice, Receipt, or Document reference identifier."""
    for pattern in _DOC_NUMBER_PATTERNS:
        for match in pattern.finditer(text):
            token = match.group(1).strip().rstrip(".,;:")
            if len(token) >= 3 and any(ch.isdigit() for ch in token):
                return token
    return None


def _line_prefix(text: str, pos: int) -> str:
    """Return lowercase text on the same line preceding `pos`."""
    line_start = text.rfind("\n", 0, pos) + 1
    return text[line_start:pos].strip().lower()


def _extract_date(text: str) -> str | None:
    """Extract and normalize document date to ISO YYYY-MM-DD."""
    for pattern in _LABELED_DATE_PATTERNS:
        for match in pattern.finditer(text):
            prefix = _line_prefix(text, match.start())
            if re.search(r"(?:^|[\s|/])(?:payment\s+)?due$", prefix):
                continue
            token_match = _DATE_TOKEN_RE.search(match.group(1))
            if token_match:
                normalized = _normalize_date_str(token_match.group(1))
                if normalized:
                    return normalized

    # Fallback: scan lines not explicitly labeled as Due Date.
    for line in text.splitlines():
        if re.search(r"\b(?:due\s+date|payment\s+due)\b", line, re.IGNORECASE):
            continue
        token_match = _DATE_TOKEN_RE.search(line)
        if token_match:
            normalized = _normalize_date_str(token_match.group(1))
            if normalized:
                return normalized
    return None


def _extract_amount_from_patterns(
    text: str,
    patterns: tuple[re.Pattern[str], ...],
    *,
    exclude_subtotal: bool = False,
) -> float | None:
    """Run ordered regex patterns and return the parsed monetary float if found."""
    for pattern in patterns:
        valid_matches: list[re.Match[str]] = []
        for match in pattern.finditer(text):
            if exclude_subtotal:
                prefix = _line_prefix(text, match.start())
                if re.search(r"(?:^|[\s|/])(?:net\s+)?sub[-\s]*$", prefix):
                    continue
            valid_matches.append(match)
        if valid_matches:
            parsed = _parse_amount(valid_matches[-1].group(1))
            if parsed is not None:
                return parsed
    return None


def extract_entities(raw_text: str, predicted_class: str) -> dict[str, Any]:
    """Extract structured financial fields for Invoices and Receipts.

    Returns `None` cleanly for undetected fields or non-financial document classes
    (`Contract`, `Bank Statement`, `Uncertain`).
    """
    if predicted_class not in FINANCIAL_DOC_CLASSES or not (raw_text or "").strip():
        return {
            "vendor_name": None,
            "document_number": None,
            "date": None,
            "total_amount": None,
            "tax_amount": None,
            "currency": DEFAULT_CURRENCY,
        }

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    return {
        "vendor_name": _extract_vendor_name(text),
        "document_number": _extract_document_number(text),
        "date": _extract_date(text),
        "total_amount": _extract_amount_from_patterns(
            text, _TOTAL_PATTERNS, exclude_subtotal=True
        ),
        "tax_amount": _extract_amount_from_patterns(text, _TAX_PATTERNS),
        "currency": _extract_currency(text),
    }
