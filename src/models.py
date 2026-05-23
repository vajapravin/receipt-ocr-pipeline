"""
models.py
=========
Dataclass definitions for the receipt OCR pipeline.

Using dataclasses instead of plain dicts gives you:
  - Type hints → catches bugs early
  - Auto-generated __repr__ → easy debugging
  - IDE autocompletion
  - Easy serialisation (asdict / asjson)

ML relevance:
  These are essentially your feature schema. If you move to a
  trained classifier, LineItem becomes your feature vector definition.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json


@dataclass
class LineItem:
    """
    A single parsed line from a receipt.

    Attributes:
        name     : Product name extracted by OCR + regex.
        price    : Price in GBP; negative for discounts.
        category : Assigned spending category (rule-based or ML).
    """
    name: str
    price: float
    category: str = "Other"

    def is_discount(self) -> bool:
        return self.price < 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpendSummary:
    """
    Aggregated spend breakdown, computed from a list of LineItems.

    Attributes:
        by_category : Dict mapping category → total spend (£).
        item_count  : Number of line items (excluding discounts).
        total       : Receipt grand total.
        discount    : Total saved via discounts/price cuts.
    """
    by_category: dict[str, float] = field(default_factory=dict)
    item_count: int = 0
    total: float | None = None
    discount: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ReceiptData:
    """
    Top-level container for a fully parsed receipt.

    Attributes:
        store    : Retailer name detected from OCR text.
        date     : Transaction date string (DD/MM/YYYY).
        items    : Ordered list of LineItem objects.
        total    : Grand total from the receipt footer.
        discount : Total discount/price-cut amount.
        raw_text : Raw Tesseract output (useful for debugging).
        summary  : SpendSummary computed after classification.
    """
    store: str = "Unknown"
    date: str = "Unknown"
    items: list[LineItem] = field(default_factory=list)
    total: float | None = None
    discount: float | None = None
    raw_text: str = ""
    summary: SpendSummary | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialise the full receipt to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)
