"""
bill_ocr_ml
===========
A modular OCR pipeline for extracting and classifying itemised receipt data.

Public API:
    from src import analyse_receipt
"""

from .models import ReceiptData, LineItem, SpendSummary
from .preprocess import preprocess_image
from .ocr_engine import extract_text
from .parser import parse_items
from .utils import classify_items, summarise, print_report


def analyse_receipt(image_path: str) -> ReceiptData:
    """
    Full pipeline: image → pre-process → OCR → parse → classify → summarise.

    Args:
        image_path: Path to the receipt image file.

    Returns:
        ReceiptData dataclass with all extracted fields.
    """
    print(f"[1/5] Pre-processing image: {image_path}")
    img = preprocess_image(image_path)

    print("[2/5] Running Tesseract OCR …")
    raw_text = extract_text(img)

    print("[3/5] Parsing line items …")
    data = parse_items(raw_text)

    print(f"[4/5] Classifying items {data.items}…")
    data.items = classify_items(data.items)

    print("[5/5] Summarising spend …")
    data.summary = summarise(data.items, data.total)

    print_report(data)
    return data


__all__ = [
    "analyse_receipt",
    "ReceiptData",
    "LineItem",
    "SpendSummary",
    "preprocess_image",
    "extract_text",
    "parse_items",
    "classify_items",
    "summarise",
    "print_report",
]
