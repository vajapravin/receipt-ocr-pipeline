"""
parser.py
=========
Rule-based Named Entity Recognition (NER) for receipt OCR output.

Why regex NER here instead of a trained NER model?
    Receipts have a very predictable structure:
      - Item name → whitespace gap → price → optional VAT code
    A well-crafted regex is fast, interpretable, and needs no training data.

    A trained model (e.g. fine-tuned BERT-NER) would be worth adding if:
      - You encounter many different receipt layouts
      - Item names span multiple lines
      - You need to extract harder fields (e.g. loyalty points, weight)

ML relevance:
    This stage produces the raw features that the classifier (utils.py)
    consumes. Garbage in → garbage out: parsing quality directly caps
    classification accuracy.
"""

import re
from .models import LineItem, ReceiptData


# ── Compiled regex patterns ────────────────────────────────────────────────────

# Core item pattern:
#   Group 1 (name)  : one or more non-greedy characters
#   Gap             : 2+ spaces (structural feature of mono-spaced receipts)
#   Group 2 (price) : optional minus, digits, dot, 2 decimal places
#   Trailing        : optional whitespace + optional category letter (A/B)
_ITEM_RE = re.compile(
    r"^(?P<name>(?!TOTAL|CARD|AMOUNT).+?)\s+(?P<price>-?\d+\.\d{2})\s*(?P<category>[A-Z])?\s*$"
)

# Footer patterns — match before item loop to avoid misclassification
_TOTAL_RE    = re.compile(r"(?:TOTAL|AMOUNT)\s+(\d+\.\d{2})", re.IGNORECASE)
_DISCOUNT_RE = re.compile(
    r"(?:PRICE\s*CUT|DISCOUNT|SAVING|PRICE\s*REDUCTION)\s+(-?\d+\.\d{2})",
    re.IGNORECASE
)
_DATE_RE  = re.compile(r"\b(\d{2}[\/\.\-]\d{2}[\/\.\-]\d{2,4})\b")
_STORE_RE = re.compile(
    r"\b(LIDL|TESCO|ASDA|ALDI|SAINSBURY'?S?|WAITROSE|MORRISONS|CO-?OP|M&S)\b",
    re.IGNORECASE
)

# Lines to skip — separators, card details, etc.
_SKIP_RE = re.compile(
    r"^\s*[-=*]{3,}\s*$"                        # divider lines
    r"|VAT\s+(RATE|NO|NUMBER)"                  # VAT table headers
    r"|CARD|VISA|MASTERCARD|CONTACTLESS"         # payment info
    r"|APPROVED|AUTH\s+CODE|TRNS|MID|TID"        # terminal data
    r"|CUSTOMER\s+COPY|RETAIN\s+RECEIPT"         # footer boilerplate
    r"|ENTER\s+SURVEY|WWW\.|HTTP",               # survey / URL lines
    re.IGNORECASE
)


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_items(raw_text: str) -> ReceiptData:
    """
    Parse raw OCR text into a structured ReceiptData object.

    Strategy:
        1. Scan every line for store name and date (greedy — take last match).
        2. Detect footer totals and discounts before the item loop.
        3. Match remaining lines against the item regex.

    Args:
        raw_text: Multi-line string from Tesseract.

    Returns:
        ReceiptData with items populated as LineItem objects (unclassified).
    """
    data = ReceiptData(raw_text=raw_text)
    lines = raw_text.splitlines()

    for line in lines:
        stripped = line.strip()
        if not stripped or _SKIP_RE.search(stripped):
            continue

        # ── Metadata ──────────────────────────────────────────────────────────
        store_match = _STORE_RE.search(stripped)
        if store_match:
            data.store = store_match.group(1).title()

        date_match = _DATE_RE.search(stripped)
        if date_match:
            data.date = date_match.group(1)

        # ── Footer totals (check before item regex to avoid double-count) ─────
        total_match = _TOTAL_RE.search(stripped)
        if total_match:
            data.total = float(total_match.group(1))
            continue

        discount_match = _DISCOUNT_RE.search(stripped)
        if discount_match:
            data.discount = abs(float(discount_match.group(1)))
            continue

        # ── Line items ────────────────────────────────────────────────────────
        item_match = _ITEM_RE.match(stripped)
        if item_match:
            data.items.append(
                LineItem(
                    name=_clean_name(item_match.group("name")),
                    price=float(item_match.group("price")),
                    category=item_match.group("category"),  # "A", "B", or None
                )
            )

    return data


# ── Private helpers ────────────────────────────────────────────────────────────

def _clean_name(raw: str) -> str:
    """
    Normalise a raw item name string.

    - Strip leading/trailing whitespace
    - Collapse internal whitespace runs
    - Title-case for consistency
    - Remove common OCR artefacts (stray digits at start, asterisks)
    """
    name = raw.strip()
    name = re.sub(r"\s{2,}", " ", name)          # collapse whitespace
    name = re.sub(r"^\d+\s+", "", name)           # leading digit artefacts
    name = name.replace("*", "").strip()
    return name.title()