"""
tests/test_parser.py
====================
Unit tests for parser.py and utils.py

Run with:
    pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.parser import parse_items, _clean_name
from src.utils import classify_item, classify_items, summarise
from src.models import LineItem


# ── Sample OCR text (mirrors the Lidl receipt) ────────────────────────────────

SAMPLE_OCR = """\
LIDL
LIN - Dixon Street

British Whole Milk 4 pints        1.65 A
Tropical Juice Drink              1.49 B
Salt Vinegar Snack                1.09 B
Basmati Rice 1Kg                  1.79 A
Sweet Potatoes 1kg 0080761        1.19 A
Chillies 0080632                  0.79 A
Potatoes 2.5kg 0083245            1.65 A
Plums 0080417                     1.99 A
  Price Cut                      -0.40
Conference Pears 0080272          1.49 A
Garlic 0083634                    0.87 A
Bananas Loose 0080000             0.91 A

TOTAL                             14.51
CARD                              14.51

Date: 20/05/26
"""


# ── Parser tests ──────────────────────────────────────────────────────────────

class TestParseItems:
    def setup_method(self):
        self.data = parse_items(SAMPLE_OCR)

    def test_store_detected(self):
        assert self.data.store == "Lidl"

    def test_date_detected(self):
        assert self.data.date == "20/05/26"

    def test_total_detected(self):
        assert self.data.total == 14.51

    def test_item_count(self):
        # 11 regular items + 1 discount line
        assert len(self.data.items) >= 10

    def test_discount_item_has_negative_price(self):
        discounts = [i for i in self.data.items if i.price < 0]
        assert len(discounts) >= 1
        assert discounts[0].price == -0.40

    def test_milk_item_parsed(self):
        names = [i.name.lower() for i in self.data.items]
        assert any("milk" in n for n in names)


class TestCleanName:
    def test_strips_whitespace(self):
        assert _clean_name("  apple  ") == "Apple"

    def test_title_cases(self):
        assert _clean_name("basmati rice") == "Basmati Rice"

    def test_removes_asterisks(self):
        assert _clean_name("*Offer Item*") == "Offer Item"

    def test_collapses_spaces(self):
        assert _clean_name("sweet   potato") == "Sweet   Potato".replace("   ", " ")


# ── Classifier tests ──────────────────────────────────────────────────────────

class TestClassifyItem:
    def test_milk_is_dairy(self):
        assert classify_item("British Whole Milk 4 Pints") == "Dairy"

    def test_juice_is_beverage(self):
        assert classify_item("Tropical Juice Drink") == "Beverages"

    def test_rice_is_grains(self):
        assert classify_item("Basmati Rice 1Kg") == "Grains & Staples"

    def test_potatoes_is_produce(self):
        assert classify_item("Sweet Potatoes 1kg") == "Produce"

    def test_chillies_is_produce(self):
        assert classify_item("Chillies") == "Produce"

    def test_unknown_is_other(self):
        assert classify_item("Xyz Unknown Product 9000") == "Other"

    def test_empty_string_is_other(self):
        assert classify_item("") == "Other"


class TestClassifyItems:
    def test_discount_item_gets_discount_category(self):
        items = [LineItem(name="Price Cut", price=-0.40)]
        result = classify_items(items)
        assert result[0].category == "Discount"

    def test_all_items_get_category(self):
        items = [
            LineItem(name="Milk", price=1.00),
            LineItem(name="Banana", price=0.50),
        ]
        result = classify_items(items)
        assert all(i.category != "" for i in result)


# ── Summarise tests ───────────────────────────────────────────────────────────

class TestSummarise:
    def test_totals_by_category(self):
        items = [
            LineItem(name="Milk", price=1.65, category="Dairy"),
            LineItem(name="Cheese", price=2.00, category="Dairy"),
            LineItem(name="Banana", price=0.91, category="Produce"),
            LineItem(name="Price Cut", price=-0.40, category="Discount"),
        ]
        summary = summarise(items, receipt_total=5.16)
        assert summary.by_category["Dairy"] == 3.65
        assert summary.by_category["Produce"] == 0.91
        assert "Discount" not in summary.by_category
        assert summary.discount == 0.40
        assert summary.item_count == 3

    def test_sorted_descending(self):
        items = [
            LineItem(name="A", price=1.00, category="Produce"),
            LineItem(name="B", price=5.00, category="Dairy"),
            LineItem(name="C", price=2.00, category="Snacks"),
        ]
        summary = summarise(items)
        values = list(summary.by_category.values())
        assert values == sorted(values, reverse=True)
