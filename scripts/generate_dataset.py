"""Generate seeded vendor history, 4-class training corpus, and demo sample files.

Outputs:
    1. data/processed/seeded_vendor_history.csv
    2. data/processed/documents_dataset.csv
    3. data/samples/ (6 ready-to-demo PDF/PNG files)
"""

from __future__ import annotations

import os
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image, ImageDraw, ImageFont

# Ensure repository root is importable when invoked as `python scripts/generate_dataset.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_CURRENCY,
    DOCUMENTS_DATASET_CSV,
    PROCESSED_DATA_DIR,
    SAMPLES_DIR,
    SEEDED_HISTORY_CSV,
)

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 220

# Baseline vendor profiles for realistic anomaly separation in Milestone 4.
SEEDED_VENDORS: list[dict[str, Any]] = [
    {
        "name": "Apex Supplies Pvt Ltd",
        "prefix": "INV-2026-",
        "doc_type": "Invoice",
        "base_amount": 11800.0,
        "spread": 1800.0,
        "count": 12,
        "pinned": [
            ("INV-2026-0940", "2026-09-25", 10900.0),
            ("INV-2026-0988", "2026-10-19", 12450.0),
        ],
    },
    {
        "name": "Metro Office Mart",
        "prefix": "RCP-2026-",
        "doc_type": "Receipt",
        "base_amount": 1450.0,
        "spread": 320.0,
        "count": 14,
        "pinned": [],
    },
    {
        "name": "Vertex Logistics India",
        "prefix": "VTX-2026-",
        "doc_type": "Invoice",
        "base_amount": 24500.0,
        "spread": 3500.0,
        "count": 12,
        "pinned": [],
    },
    {
        "name": "Nova Cloud Services",
        "prefix": "NCS-2026-",
        "doc_type": "Invoice",
        "base_amount": 18200.0,
        "spread": 1600.0,
        "count": 13,
        "pinned": [],
    },
    {
        "name": "Zenith Hardware Corp",
        "prefix": "ZHC-2026-",
        "doc_type": "Invoice",
        "base_amount": 32000.0,
        "spread": 4200.0,
        "count": 11,
        "pinned": [],
    },
    {
        "name": "Pinnacle Catering Co",
        "prefix": "PCC-2026-",
        "doc_type": "Receipt",
        "base_amount": 4200.0,
        "spread": 750.0,
        "count": 13,
        "pinned": [],
    },
    {
        "name": "Sterling Print Works",
        "prefix": "SPW-2026-",
        "doc_type": "Invoice",
        "base_amount": 6800.0,
        "spread": 1100.0,
        "count": 12,
        "pinned": [],
    },
    {
        "name": "Horizon Tech Solutions",
        "prefix": "HTS-2026-",
        "doc_type": "Invoice",
        "base_amount": 42000.0,
        "spread": 4800.0,
        "count": 11,
        "pinned": [],
    },
]

SYNTHETIC_COMPANIES = [
    "Bluewave Systems Pvt Ltd",
    "Crestline Trading Co",
    "Orion Industrial Supplies",
    "Summit Logistics Group",
    "Kaveri Office Essentials",
    "Vanguard IT Services",
    "Atlas Packaging LLP",
    "Emerald Facilities Mgmt",
    "Deccan Precision Tools",
    "Northstar Retail Hub",
    "Silverline Couriers",
    "Pacific Cloud Infra",
]

LINE_ITEMS_INVOICE = [
    ("Laser Printer Toner Cartridges", 2400.0),
    ("Ergonomic Office Chairs", 6500.0),
    ("Annual Cloud Backup Subscription", 8200.0),
    ("Network Switch 24-Port Managed", 11500.0),
    ("A4 Copier Paper Boxes (20 Reams)", 3100.0),
    ("Freight & Warehousing Charges", 5400.0),
    ("Workstation Maintenance Retainer", 7900.0),
    ("Security Camera Installation", 9800.0),
]

LINE_ITEMS_RECEIPT = [
    ("Ballpoint Pens & Markers Pack", 240.0),
    ("Sticky Notes & Spiral Notebooks", 360.0),
    ("USB-C Docking Adapter", 1150.0),
    ("Team Working Lunch Combo", 1680.0),
    ("Courier Dispatch Stamp Fee", 410.0),
    ("Coffee Beans & Pantry Supplies", 890.0),
    ("Whiteboard Cleaning Kit", 320.0),
    ("HDMI Cable & Surge Protector", 740.0),
]

BANKS = [
    "HDFC Commercial Bank",
    "ICICI Corporate Banking",
    "State Bank of India - Commercial Branch",
    "Axis Business Bank",
    "Kotak Mahindra Corporate",
]


def _format_date(d: date, style: int) -> str:
    if style == 0:
        return d.strftime("%Y-%m-%d")
    if style == 1:
        return d.strftime("%d/%m/%Y")
    return d.strftime("%d-%b-%Y")


def _format_money(amount: float, currency: str) -> str:
    if currency == "USD":
        return f"USD {amount:,.2f}"
    if currency == "Rs.":
        return f"Rs. {amount:,.2f}"
    return f"INR {amount:,.2f}"


def _maybe_add_ocr_noise(text: str, rng: random.Random) -> str:
    """Apply mild OCR-like spacing/punctuation perturbations to ~25% of training samples."""
    if rng.random() > 0.25:
        return text
    lines = text.splitlines()
    perturbed: list[str] = []
    for line in lines:
        if rng.random() < 0.25:
            line = line.replace(": ", " :  " if rng.random() < 0.5 else " - ")
        if rng.random() < 0.15:
            line = line.upper()
        perturbed.append(line)
    return "\n".join(perturbed)


def generate_seeded_history(rng: random.Random) -> pd.DataFrame:
    """Create realistic baseline transaction history for 8 seeded vendors."""
    rows: list[dict[str, Any]] = []
    start_date = date(2026, 1, 10)

    for vendor in SEEDED_VENDORS:
        pinned_items = list(vendor["pinned"])
        pinned_nums = {doc_num for doc_num, _, _ in pinned_items}
        remaining = vendor["count"] - len(pinned_items)

        for doc_num, tx_date, amount in pinned_items:
            rows.append(
                {
                    "vendor_name": vendor["name"],
                    "doc_number": doc_num,
                    "doc_type": vendor["doc_type"],
                    "transaction_date": tx_date,
                    "total_amount": round(amount, 2),
                }
            )

        used_seqs: set[int] = set()
        for idx in range(remaining):
            seq = 700 + idx * 17 + rng.randint(1, 9)
            while f"{vendor['prefix']}{seq:04d}" in pinned_nums or seq in used_seqs:
                seq += 1
            used_seqs.add(seq)
            tx_date = start_date + timedelta(days=idx * 22 + rng.randint(0, 12))
            if tx_date > date(2026, 11, 15):
                tx_date = date(2026, 11, 15) - timedelta(days=rng.randint(1, 20))
            amount = max(
                100.0,
                rng.gauss(vendor["base_amount"], vendor["spread"] * 0.55),
            )
            # Keep baseline transactions strictly within normal bounds (0.7x - 1.3x).
            low = vendor["base_amount"] * 0.72
            high = vendor["base_amount"] * 1.28
            amount = min(max(amount, low), high)
            rows.append(
                {
                    "vendor_name": vendor["name"],
                    "doc_number": f"{vendor['prefix']}{seq:04d}",
                    "doc_type": vendor["doc_type"],
                    "transaction_date": tx_date.strftime("%Y-%m-%d"),
                    "total_amount": round(amount, 2),
                }
            )

    df = pd.DataFrame(rows).sort_values(["vendor_name", "transaction_date"]).reset_index(drop=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SEEDED_HISTORY_CSV, index=False)
    return df


def _make_invoice_text(idx: int, rng: random.Random) -> str:
    vendor = rng.choice(SYNTHETIC_COMPANIES)
    buyer = rng.choice(["Meridian Tech Pvt Ltd", "Aarav Manufacturing", "Helios Retail India"])
    inv_no = f"{rng.choice(['INV', 'TAX-INV', 'BILL'])}-2026-{1000 + idx}"
    po_no = f"PO-{4000 + rng.randint(1, 999)}"
    inv_date = _format_date(date(2026, 1, 1) + timedelta(days=rng.randint(0, 320)), rng.randint(0, 2))
    due_date = _format_date(date(2026, 2, 1) + timedelta(days=rng.randint(0, 320)), rng.randint(0, 2))
    currency = rng.choice(["INR", "INR", "Rs.", "USD"])
    items = rng.sample(LINE_ITEMS_INVOICE, k=rng.randint(2, 4))
    subtotal = sum(price * rng.randint(1, 3) for _, price in items)
    tax = round(subtotal * rng.choice([0.12, 0.18]), 2)
    total = round(subtotal + tax, 2)

    item_lines = "\n".join(f"- {name} | Qty: {rng.randint(1, 3)} | {_format_money(price, currency)}" for name, price in items)
    variant = idx % 4
    if variant == 0:
        text = (
            f"TAX INVOICE\n"
            f"Invoice Number: {inv_no}\n"
            f"Purchase Order: {po_no}\n"
            f"Supplier: {vendor}\n"
            f"Bill To: {buyer}\n"
            f"Invoice Date: {inv_date}\n"
            f"Due Date: {due_date}\n"
            f"Line Items:\n{item_lines}\n"
            f"Subtotal: {_format_money(subtotal, currency)}\n"
            f"GST (18%): {_format_money(tax, currency)}\n"
            f"Total Amount Due: {_format_money(total, currency)}\n"
            f"Payment Terms: Net 30 Days via NEFT/RTGS."
        )
    elif variant == 1:
        text = (
            f"{vendor}\nGSTIN: 29AABCU9603R1ZM\n"
            f"COMMERCIAL INVOICE #{inv_no}\n"
            f"Date of Issue: {inv_date} | Payment Due: {due_date}\n"
            f"Customer: {buyer}\n"
            f"Description of Goods & Services:\n{item_lines}\n"
            f"Taxable Value: {_format_money(subtotal, currency)}\n"
            f"CGST + SGST: {_format_money(tax, currency)}\n"
            f"Grand Total Payable: {_format_money(total, currency)}\n"
            f"Please remit payment quoting invoice reference {inv_no}."
        )
    elif variant == 2:
        text = (
            f"BILLING STATEMENT / INVOICE\n"
            f"From Vendor: {vendor}\nBilled To: {buyer}\n"
            f"Ref No: {inv_no} | PO Ref: {po_no}\n"
            f"Billing Date: {inv_date}\n"
            f"Services Rendered:\n{item_lines}\n"
            f"Net Subtotal: {_format_money(subtotal, currency)}\n"
            f"Tax Amount: {_format_money(tax, currency)}\n"
            f"Total Payable: {_format_money(total, currency)}"
        )
    else:
        text = (
            f"INVOICE\nVendor Name: {vendor}\nDoc ID: {inv_no}\n"
            f"Dated: {inv_date} | Terms: Net 15\n"
            f"Account: {buyer}\nItems:\n{item_lines}\n"
            f"Sub Total: {_format_money(subtotal, currency)}\n"
            f"Tax: {_format_money(tax, currency)}\n"
            f"Invoice Total: {_format_money(total, currency)}\n"
            f"Authorized Signatory - Accounts Receivable"
        )
    return _maybe_add_ocr_noise(text, rng)


def _make_receipt_text(idx: int, rng: random.Random) -> str:
    merchant = rng.choice(SYNTHETIC_COMPANIES)
    rcp_no = f"{rng.choice(['RCP', 'POS', 'TXN'])}-{2000 + idx}"
    tx_date = _format_date(date(2026, 1, 1) + timedelta(days=rng.randint(0, 320)), rng.randint(0, 2))
    currency = rng.choice(["INR", "INR", "Rs.", "USD"])
    items = rng.sample(LINE_ITEMS_RECEIPT, k=rng.randint(2, 4))
    subtotal = sum(price for _, price in items)
    tax = round(subtotal * 0.18, 2)
    total = round(subtotal + tax, 2)
    pay_mode = rng.choice(["UPI", "Corporate Credit Card ****4412", "Debit Card", "Cash"])
    item_lines = "\n".join(f"{name} .... {_format_money(price, currency)}" for name, price in items)

    variant = idx % 4
    if variant == 0:
        text = (
            f"PAYMENT RECEIPT\n"
            f"Merchant: {merchant}\n"
            f"Receipt No: {rcp_no}\n"
            f"Date: {tx_date}\n"
            f"Items Purchased:\n{item_lines}\n"
            f"Subtotal: {_format_money(subtotal, currency)}\n"
            f"GST: {_format_money(tax, currency)}\n"
            f"Total Paid: {_format_money(total, currency)}\n"
            f"Paid via {pay_mode} - Transaction Approved\n"
            f"Thank you for shopping with us!"
        )
    elif variant == 1:
        text = (
            f"{merchant} - RETAIL POS RECEIPT\n"
            f"Store #04 | Cashier: POS-02\n"
            f"Receipt ID: {rcp_no} | Date: {tx_date}\n"
            f"{item_lines}\n"
            f"Net Amount: {_format_money(subtotal, currency)}\n"
            f"Tax Incl: {_format_money(tax, currency)}\n"
            f"Amount Tendered ({pay_mode}): {_format_money(total, currency)}\n"
            f"Customer Copy - Keep for reimbursement"
        )
    elif variant == 2:
        text = (
            f"CASH / CARD RECEIPT\n"
            f"Vendor: {merchant}\n"
            f"Voucher / Receipt #: {rcp_no}\n"
            f"Transaction Date: {tx_date}\n"
            f"Particulars:\n{item_lines}\n"
            f"Tax: {_format_money(tax, currency)}\n"
            f"Grand Total Paid: {_format_money(total, currency)}\n"
            f"Status: PAID IN FULL ({pay_mode})"
        )
    else:
        text = (
            f"OFFICIAL ACKNOWLEDGEMENT RECEIPT\n"
            f"Received From: Corporate Expense Card\n"
            f"Merchant Name: {merchant}\n"
            f"Ref: {rcp_no} | Date: {tx_date}\n"
            f"Purchases:\n{item_lines}\n"
            f"Tax: {_format_money(tax, currency)}\n"
            f"Total Charged: {_format_money(total, currency)}\n"
            f"Auth Code: {rng.randint(100000, 999999)}"
        )
    return _maybe_add_ocr_noise(text, rng)


def _make_contract_text(idx: int, rng: random.Random) -> str:
    party_a = rng.choice(["Meridian Enterprises Pvt Ltd", "Helios Global Corp", "Aarav Industries"])
    party_b = rng.choice(SYNTHETIC_COMPANIES)
    eff_date = _format_date(date(2026, 1, 1) + timedelta(days=rng.randint(0, 320)), rng.randint(0, 2))
    term_months = rng.choice([12, 24, 36])
    notice_days = rng.choice([30, 60, 90])
    jurisdiction = rng.choice(["Bengaluru, Karnataka", "Mumbai, Maharashtra", "Delhi NCR"])
    contract_title = rng.choice(
        [
            "MASTER SERVICES AGREEMENT",
            "NON-DISCLOSURE AND CONFIDENTIALITY AGREEMENT",
            "VENDOR SUPPLY AND SLA CONTRACT",
            "SOFTWARE LICENSE AND MAINTENANCE AGREEMENT",
        ]
    )

    variant = idx % 3
    if variant == 0:
        text = (
            f"{contract_title}\n"
            f"Contract Reference: MSA-2026-{300 + idx}\n"
            f"This Agreement is entered into as of {eff_date} between {party_a} ('Client') "
            f"and {party_b} ('Service Provider').\n"
            f"1. Scope of Services: Service Provider agrees to deliver milestones defined in Exhibit A.\n"
            f"2. Term and Termination: Effective for {term_months} months; either party may terminate "
            f"with {notice_days} days prior written notice.\n"
            f"3. Confidentiality: Neither party shall disclose proprietary or confidential information "
            f"to third parties without prior written consent.\n"
            f"4. Indemnification & Liability: Total aggregate liability shall not exceed fees paid.\n"
            f"5. Governing Law: Governed by the laws of {jurisdiction}.\n"
            f"IN WITNESS WHEREOF, the authorized signatories execute this Agreement."
        )
    elif variant == 1:
        text = (
            f"{contract_title}\n"
            f"Agreement ID: CTR-{500 + idx} | Effective Date: {eff_date}\n"
            f"Parties: {party_a} and {party_b}.\n"
            f"WHEREAS the Client desires to engage the Contractor for enterprise deliverables;\n"
            f"Article 1 - Obligations & Deliverables: Contractor shall maintain 99.5% service uptime.\n"
            f"Article 2 - Intellectual Property: All work product created hereunder vests in Client.\n"
            f"Article 3 - Non-Solicitation & Confidentiality: Remains binding for {term_months} months.\n"
            f"Article 4 - Dispute Resolution: Arbitration seated in {jurisdiction}.\n"
            f"Signed and Sealed by Authorized Representatives on {eff_date}."
        )
    else:
        text = (
            f"LEGAL CONTRACT - {contract_title}\n"
            f"Executed on {eff_date} by and between {party_a} and {party_b}.\n"
            f"Clause 1 (Duration): Valid for {term_months} months from commencement.\n"
            f"Clause 2 (Termination for Convenience): {notice_days} days written notice required.\n"
            f"Clause 3 (Force Majeure): Neither party is liable for delays beyond reasonable control.\n"
            f"Clause 4 (Compliance & Audit): Books and records open to audit under NDA terms.\n"
            f"Clause 5 (Jurisdiction): Exclusive courts of {jurisdiction}.\n"
            f"Signature Block: Party A Signatory / Party B Signatory."
        )
    return _maybe_add_ocr_noise(text, rng)


def _make_bank_statement_text(idx: int, rng: random.Random) -> str:
    bank = rng.choice(BANKS)
    holder = rng.choice(["Meridian Enterprises Pvt Ltd", "Aarav Manufacturing", "Helios Retail India"])
    acct_last4 = rng.randint(1000, 9999)
    month_idx = (idx % 11) + 1
    period_start = date(2026, month_idx, 1)
    period_end = date(2026, month_idx, 28)
    opening_bal = round(rng.uniform(180000.0, 650000.0), 2)
    currency = rng.choice(["INR", "INR", "USD"])

    bal = opening_bal
    tx_lines: list[str] = []
    for row_i in range(4):
        tx_d = _format_date(period_start + timedelta(days=row_i * 6 + 1), 0)
        is_credit = row_i % 2 == 1
        amt = round(rng.uniform(4500.0, 48000.0), 2)
        if is_credit:
            bal += amt
            desc = rng.choice(["NEFT INWARD REMITTANCE", "CLIENT SETTLEMENT RTGS", "IMPS CREDIT"])
            tx_lines.append(f"{tx_d} | {desc} | Credit: {amt:,.2f} | Balance: {bal:,.2f}")
        else:
            bal -= amt
            desc = rng.choice(["ACH VENDOR PAYOUT", "UPI MERCHANT DEBIT", "UTILITY AUTOPAY", "PAYROLL TRANSFER"])
            tx_lines.append(f"{tx_d} | {desc} | Debit: {amt:,.2f} | Balance: {bal:,.2f}")

    joined_tx = "\n".join(tx_lines)
    variant = idx % 3
    if variant == 0:
        text = (
            f"{bank}\n"
            f"MONTHLY ACCOUNT STATEMENT\n"
            f"Account Holder: {holder}\n"
            f"Account Number: XXXX-XXXX-{acct_last4} | IFSC: HDFC0000412\n"
            f"Statement Period: {period_start.isoformat()} to {period_end.isoformat()}\n"
            f"Currency: {currency}\n"
            f"Opening Balance: {_format_money(opening_bal, currency)}\n"
            f"Transaction Ledger (Date | Description | Debit/Credit | Running Balance):\n"
            f"{joined_tx}\n"
            f"Closing Balance: {_format_money(bal, currency)}\n"
            f"This is a computer-generated bank statement and requires no signature."
        )
    elif variant == 1:
        text = (
            f"CORPORATE BANKING STATEMENT OF ACCOUNT\n"
            f"Issuing Bank: {bank}\n"
            f"Customer Name: {holder} | Current Account *{acct_last4}\n"
            f"Period Covered: {period_start.strftime('%d/%m/%Y')} - {period_end.strftime('%d/%m/%Y')}\n"
            f"Brought Forward Balance: {_format_money(opening_bal, currency)}\n"
            f"{joined_tx}\n"
            f"Available Closing Balance: {_format_money(bal, currency)}\n"
            f"Summary: Total Credits & Debits reconciled at branch."
        )
    else:
        text = (
            f"{bank} - CURRENT ACCOUNT SUMMARY\n"
            f"Account Title: {holder} | Acct No: XXXX{acct_last4}\n"
            f"From: {period_start.isoformat()} To: {period_end.isoformat()}\n"
            f"Opening Bal: {_format_money(opening_bal, currency)}\n"
            f"Account Activity:\n{joined_tx}\n"
            f"Closing Bal: {_format_money(bal, currency)}\n"
            f"Report discrepancies within 15 days of statement date."
        )
    return _maybe_add_ocr_noise(text, rng)


def generate_documents_dataset(rng: random.Random) -> pd.DataFrame:
    """Create a balanced 4-class labeled text dataset (880 samples)."""
    generators = {
        "Invoice": _make_invoice_text,
        "Receipt": _make_receipt_text,
        "Contract": _make_contract_text,
        "Bank Statement": _make_bank_statement_text,
    }
    records: list[dict[str, str]] = []
    for label, gen_fn in generators.items():
        for i in range(SAMPLES_PER_CLASS):
            records.append(
                {
                    "doc_id": f"{label.lower().replace(' ', '_')}_{i + 1:03d}",
                    "text": gen_fn(i, rng),
                    "label": label,
                }
            )
    rng.shuffle(records)
    df = pd.DataFrame(records)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DOCUMENTS_DATASET_CSV, index=False)
    return df


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for font_path in candidates:
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default(size=size)


def _render_text_to_png(lines: list[tuple[str, bool, int]], output_path: Path) -> None:
    """Render clean high-contrast document image suitable for RapidOCR."""
    width, height = 1240, 1550
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Subtle outer frame to mimic a scanned page.
    draw.rectangle([(48, 48), (width - 48, height - 48)], outline=(180, 180, 180), width=2)

    y = 90
    for text, is_bold, size in lines:
        if text == "---":
            draw.line([(80, y + 8), (width - 80, y + 8)], fill=(120, 120, 120), width=2)
            y += 28
            continue
        font = _load_pil_font(size=size, bold=is_bold)
        draw.text((84, y), text, fill=(20, 20, 20), font=font)
        y += size + 18

    img.save(output_path, format="PNG")


def _next_line_cell(pdf: FPDF, w: float, h: float, text: str, **kwargs: Any) -> None:
    """Write a PDF cell and advance cursor to the start of the next line."""
    pdf.cell(w, h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT, **kwargs)


def _write_invoice_pdf(
    output_path: Path,
    vendor_name: str,
    doc_number: str,
    doc_date: str,
    line_items: list[tuple[str, int, float]],
    subtotal: float,
    tax_amount: float,
    total_amount: float,
    note: str,
) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    _next_line_cell(pdf, 0, 12, "TAX INVOICE")
    pdf.set_font("Helvetica", "", 11)
    _next_line_cell(pdf, 0, 7, f"Vendor: {vendor_name}")
    _next_line_cell(pdf, 0, 7, f"Invoice Number: {doc_number}")
    _next_line_cell(pdf, 0, 7, f"Invoice Date: {doc_date}")
    _next_line_cell(pdf, 0, 7, "Bill To: Meridian Enterprises Pvt Ltd")
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(100, 9, "Description", border=1)
    pdf.cell(25, 9, "Qty", border=1, align="R")
    pdf.cell(32, 9, "Unit Price", border=1, align="R")
    _next_line_cell(pdf, 33, 9, "Amount", border=1, align="R")

    pdf.set_font("Helvetica", "", 11)
    for desc, qty, unit_price in line_items:
        line_total = qty * unit_price
        pdf.cell(100, 8, desc, border=1)
        pdf.cell(25, 8, str(qty), border=1, align="R")
        pdf.cell(32, 8, f"{unit_price:,.2f}", border=1, align="R")
        _next_line_cell(pdf, 33, 8, f"{line_total:,.2f}", border=1, align="R")

    pdf.ln(5)
    pdf.cell(135, 8, "Subtotal:", align="R")
    _next_line_cell(pdf, 55, 8, f"{DEFAULT_CURRENCY} {subtotal:,.2f}", align="R")
    pdf.cell(135, 8, "Tax (18% GST):", align="R")
    _next_line_cell(pdf, 55, 8, f"{DEFAULT_CURRENCY} {tax_amount:,.2f}", align="R")
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(135, 10, "Total Amount:", align="R")
    _next_line_cell(pdf, 55, 10, f"{DEFAULT_CURRENCY} {total_amount:,.2f}", align="R")

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 6, note)
    pdf.output(str(output_path))


def _write_contract_pdf(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    _next_line_cell(pdf, 0, 12, "MASTER SERVICES AGREEMENT")
    pdf.set_font("Helvetica", "", 11)
    _next_line_cell(pdf, 0, 7, "Agreement Reference: MSA-2026-0812")
    _next_line_cell(pdf, 0, 7, "Effective Date: 2026-11-01")
    pdf.ln(4)

    paragraphs = [
        (
            "This Master Services Agreement ('Agreement') is entered into as of 2026-11-01 "
            "by and between Meridian Enterprises Pvt Ltd ('Client') and Nova Cloud Services "
            "('Service Provider')."
        ),
        (
            "1. Scope of Services: Service Provider shall furnish cloud infrastructure "
            "monitoring, automated backup operations, and technical support as specified in "
            "Statement of Work #SOW-2026-04."
        ),
        (
            "2. Term and Termination: This Agreement remains in force for an initial term of "
            "twelve (12) months from the Effective Date. Either party may terminate for "
            "convenience upon sixty (60) days prior written notice."
        ),
        (
            "3. Confidentiality and Non-Disclosure: Each party agrees to safeguard all "
            "proprietary, technical, and financial information disclosed under this Agreement "
            "and shall not disclose such information to any third party."
        ),
    ]
    for para in paragraphs:
        pdf.multi_cell(0, 7, para)
        pdf.ln(4)

    # Page 2 to demonstrate multi-page PDF support (<= 5 pages).
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    _next_line_cell(pdf, 0, 10, "Legal Clauses & Execution")
    pdf.set_font("Helvetica", "", 11)
    page2_paragraphs = [
        (
            "4. Intellectual Property: All deliverables developed specifically for Client "
            "under this Agreement shall vest in Client upon full settlement of undisputed fees."
        ),
        (
            "5. Governing Law & Jurisdiction: This Agreement shall be governed by and "
            "construed in accordance with the laws of India, subject to the exclusive "
            "jurisdiction of the courts in Bengaluru, Karnataka."
        ),
        (
            "IN WITNESS WHEREOF, the parties hereto have executed this Agreement through "
            "their duly authorized representatives."
        ),
    ]
    for para in page2_paragraphs:
        pdf.multi_cell(0, 7, para)
        pdf.ln(5)

    pdf.ln(6)
    pdf.cell(95, 8, "For Meridian Enterprises Pvt Ltd", new_x=XPos.RIGHT, new_y=YPos.TOP)
    _next_line_cell(pdf, 95, 8, "For Nova Cloud Services")
    pdf.cell(95, 14, "_____________________________", new_x=XPos.RIGHT, new_y=YPos.TOP)
    _next_line_cell(pdf, 95, 14, "_____________________________")
    pdf.output(str(output_path))


def _write_bank_statement_pdf(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    _next_line_cell(pdf, 0, 12, "HDFC COMMERCIAL BANK - ACCOUNT STATEMENT")
    pdf.set_font("Helvetica", "", 11)
    _next_line_cell(pdf, 0, 7, "Account Holder: Meridian Enterprises Pvt Ltd")
    _next_line_cell(pdf, 0, 7, "Account Number: XXXX-XXXX-4821 | IFSC: HDFC0000412")
    _next_line_cell(pdf, 0, 7, "Statement Period: 2026-11-01 to 2026-11-30")
    _next_line_cell(pdf, 0, 7, "Currency: INR | Opening Balance: INR 345,000.00")
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(28, 9, "Date", border=1)
    pdf.cell(72, 9, "Description", border=1)
    pdf.cell(30, 9, "Debit", border=1, align="R")
    pdf.cell(30, 9, "Credit", border=1, align="R")
    _next_line_cell(pdf, 30, 9, "Balance", border=1, align="R")

    ledger = [
        ("2026-11-03", "ACH VENDOR - APEX SUPPLIES", "11,800.00", "-", "333,200.00"),
        ("2026-11-09", "NEFT INWARD CLIENT REMITTANCE", "-", "85,000.00", "418,200.00"),
        ("2026-11-15", "RTGS - NOVA CLOUD SERVICES", "18,200.00", "-", "400,000.00"),
        ("2026-11-22", "UPI EXPENSE - METRO MART", "1,450.00", "-", "398,550.00"),
        ("2026-11-27", "CLIENT SETTLEMENT WIRE", "-", "62,400.00", "460,950.00"),
    ]
    pdf.set_font("Helvetica", "", 10)
    for tx_date, desc, debit, credit, bal in ledger:
        pdf.cell(28, 8, tx_date, border=1)
        pdf.cell(72, 8, desc, border=1)
        pdf.cell(30, 8, debit, border=1, align="R")
        pdf.cell(30, 8, credit, border=1, align="R")
        _next_line_cell(pdf, 30, 8, bal, border=1, align="R")

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    _next_line_cell(pdf, 0, 8, "Closing Balance as of 2026-11-30: INR 460,950.00")
    pdf.set_font("Helvetica", "I", 9)
    _next_line_cell(pdf, 0, 7, "Computer-generated statement. Please report discrepancies within 15 days.")
    pdf.output(str(output_path))


def generate_demo_samples() -> list[Path]:
    """Generate the 6 ready-to-demo files inside data/samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Normal Invoice (digital PDF) within Apex Supplies Pvt Ltd historical range (~11,800)
    p1 = SAMPLES_DIR / "sample_01_normal_invoice.pdf"
    _write_invoice_pdf(
        output_path=p1,
        vendor_name="Apex Supplies Pvt Ltd",
        doc_number="INV-2026-1041",
        doc_date="2026-11-20",
        line_items=[
            ("A4 Copier Paper Boxes (20 Reams)", 2, 3100.0),
            ("Laser Printer Toner Cartridges", 1, 3800.0),
        ],
        subtotal=10000.0,
        tax_amount=1800.0,
        total_amount=11800.0,
        note="Payment Terms: Net 30 Days. Standard recurring office supply delivery.",
    )
    created.append(p1)

    # 2. Duplicate Invoice (PNG image) matching seeded Apex Supplies INV-2026-0988
    p2 = SAMPLES_DIR / "sample_02_duplicate_invoice.png"
    _render_text_to_png(
        lines=[
            ("TAX INVOICE", True, 40),
            ("---", False, 20),
            ("Vendor: Apex Supplies Pvt Ltd", True, 30),
            ("Invoice Number: INV-2026-0988", True, 30),
            ("Date: 2026-10-19", False, 28),
            ("Bill To: Meridian Enterprises Pvt Ltd", False, 26),
            ("---", False, 20),
            ("Office Supplies & Printer Consumables", False, 26),
            ("Subtotal: INR 10,550.85", False, 28),
            ("GST (18%): INR 1,899.15", False, 28),
            ("Total Amount: INR 12,450.00", True, 32),
            ("---", False, 20),
            ("Remit via NEFT. Quote INV-2026-0988.", False, 24),
        ],
        output_path=p2,
    )
    created.append(p2)

    # 3. High-Amount Outlier Invoice (digital PDF) ~4.1x Apex Supplies historical avg
    p3 = SAMPLES_DIR / "sample_03_outlier_invoice.pdf"
    _write_invoice_pdf(
        output_path=p3,
        vendor_name="Apex Supplies Pvt Ltd",
        doc_number="INV-2026-1042",
        doc_date="2026-11-28",
        line_items=[
            ("Executive Workstation Chairs (Bulk)", 4, 6500.0),
            ("Enterprise Color Laser Printers", 1, 15101.69),
        ],
        subtotal=41101.69,
        tax_amount=7398.31,
        total_amount=48500.0,
        note="Urgent procurement order. Flagged for executive audit review.",
    )
    created.append(p3)

    # 4. Receipt (PNG image) for Metro Office Mart
    p4 = SAMPLES_DIR / "sample_04_receipt.png"
    _render_text_to_png(
        lines=[
            ("PAYMENT RECEIPT", True, 40),
            ("Merchant: Metro Office Mart", True, 30),
            ("Receipt Number: RCP-2026-209", True, 28),
            ("Date: 2026-11-22", False, 28),
            ("---", False, 20),
            ("USB-C Hub Adapter .......... INR 820.00", False, 26),
            ("Whiteboard Markers & Pads .. INR 408.81", False, 26),
            ("---", False, 20),
            ("Subtotal: INR 1,228.81", False, 28),
            ("GST (18%): INR 221.19", False, 28),
            ("Total Paid: INR 1,450.00", True, 32),
            ("Payment Mode: Corporate UPI - Approved", False, 24),
            ("Thank you for your purchase!", False, 24),
        ],
        output_path=p4,
    )
    created.append(p4)

    # 5. Contract (2-page digital PDF)
    p5 = SAMPLES_DIR / "sample_05_contract.pdf"
    _write_contract_pdf(p5)
    created.append(p5)

    # 6. Bank Statement (digital PDF)
    p6 = SAMPLES_DIR / "sample_06_bank_statement.pdf"
    _write_bank_statement_pdf(p6)
    created.append(p6)

    return created


def main() -> None:
    """Run all dataset, seeded history, and sample generation steps."""
    rng = random.Random(RANDOM_SEED)
    history_df = generate_seeded_history(rng)
    corpus_df = generate_documents_dataset(rng)
    sample_paths = generate_demo_samples()

    print(f"Generated {len(history_df)} seeded history rows -> {SEEDED_HISTORY_CSV}")
    print(f"Vendors seeded: {history_df['vendor_name'].nunique()}")
    print(f"Generated {len(corpus_df)} labeled documents -> {DOCUMENTS_DATASET_CSV}")
    print("Class counts:", corpus_df["label"].value_counts().to_dict())
    print(f"Generated {len(sample_paths)} demo samples in {SAMPLES_DIR}:")
    for path in sample_paths:
        print(f"  - {path.name} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
