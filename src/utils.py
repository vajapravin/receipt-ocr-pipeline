"""
utils.py
========
Classification, aggregation, and reporting utilities.

This module contains the *analytical* layer of the pipeline:
  - classify_items  : assigns a spending category to each LineItem
  - summarise       : aggregates spend by category
  - print_report    : renders a formatted terminal report

Extending the classifier:
    The current implementation is a keyword-lookup classifier (O(n·k) lookup).
    To upgrade to an ML classifier:
      1. Collect labelled data: [(item_name, category), ...]
      2. Vectorise names:  TfidfVectorizer() or SentenceTransformer embeddings
      3. Train:            MultinomialNB, LogisticRegression, or fine-tuned BERT
      4. Replace classify_item() with model.predict([name])[0]
"""

from .models import LineItem, ReceiptData, SpendSummary


# ── Category taxonomy ──────────────────────────────────────────────────────────
# Keys   : category labels (must match CATEGORY_ICONS keys for display)
# Values : keyword lists — item names are lowercased before matching

CATEGORIES: dict[str, list[str]] = {
    "Dairy": [
        "milk", "cheese", "butter", "cream", "yogurt", "yoghurt",
        "dairy", "cheddar", "mozzarella", "brie",
    ],
    "Beverages": [
        "juice", "drink", "water", "cola", "coffee", "tea",
        "soda", "lemonade", "squash", "smoothie", "beer", "wine",
    ],
    "Snacks": [
        "crisp", "snack", "biscuit", "chocolate", "chip",
        "popcorn", "pretzel", "cracker", "nut", "sweet",
    ],
    "Grains & Staples": [
        "rice", "bread", "pasta", "flour", "oat", "noodle",
        "cereal", "couscous", "lentil", "bean", "basmati",
    ],
    "Produce": [
        "apple", "banana", "potato", "pear", "plum", "garlic",
        "onion", "tomato", "carrot", "chilli", "sweet potato",
        "orange", "grape", "lemon", "broccoli", "spinach",
        "cucumber", "pepper", "courgette", "avocado", "mango",
    ],
    "Spices & Condiments": [
        "salt", "pepper", "sauce", "spice", "herb", "mustard",
        "ketchup", "vinegar", "chutney", "relish", "mayo",
    ],
    "Meat & Fish": [
        "chicken", "beef", "pork", "lamb", "fish", "salmon",
        "tuna", "prawn", "sausage", "bacon", "turkey", "mince",
    ],
    "Frozen": [
        "frozen", "ice cream", "gelato", "sorbet",
    ],
    "Household": [
        "washing", "detergent", "bleach", "toilet", "tissue",
        "sponge", "bin", "foil", "wrap", "bag",
    ],
}

CATEGORY_ICONS: dict[str, str] = {
    "Dairy"              : "🥛",
    "Beverages"          : "🧃",
    "Snacks"             : "🍿",
    "Grains & Staples"   : "🌾",
    "Produce"            : "🥦",
    "Spices & Condiments": "🌶️",
    "Meat & Fish"        : "🥩",
    "Frozen"             : "🧊",
    "Household"          : "🧹",
    "Discount"           : "🏷️",
    "Other"              : "📦",
}


# ── Public API ─────────────────────────────────────────────────────────────────

def classify_item(name: str) -> str:
    """
    Assign a spending category to a single item name.

    Algorithm: keyword lookup (zero-shot rule-based classifier).
    Each word in CATEGORIES is checked as a substring of the lowercased name.
    First match wins, so order CATEGORIES by specificity if needed.

    Args:
        name: Item name string (e.g. "Basmati Rice 1Kg").

    Returns:
        Category label string, or "Other" if no keyword matches.
    """
    if not name:
        return "Other"
    name_lower = name.lower()
    for category, keywords in CATEGORIES.items():
        if any(kw in name_lower for kw in keywords):
            return category
    return "Other"


def classify_items(items: list[LineItem]) -> list[LineItem]:
    """
    Classify all items in-place and return the list.

    Discounts (negative prices) are assigned "Discount" automatically.

    Args:
        items: List of LineItem objects (category defaults to "Other").

    Returns:
        The same list with category fields populated.
    """
    for item in items:
        if item.is_discount():
            item.category = "Discount"
        else:
            item.category = classify_item(item.name)
    return items


def summarise(
    items: list[LineItem],
    receipt_total: float | None = None,
) -> SpendSummary:
    """
    Aggregate spend by category.

    Args:
        items         : Classified list of LineItem objects.
        receipt_total : Grand total from the receipt (for validation).

    Returns:
        SpendSummary with by_category sorted descending by spend.
    """
    by_category: dict[str, float] = {}
    discount_total = 0.0
    non_discount_count = 0

    for item in items:
        if item.category == "Discount":
            discount_total += abs(item.price)
        else:
            by_category[item.category] = round(
                by_category.get(item.category, 0.0) + item.price, 2
            )
            non_discount_count += 1

    # Sort by spend descending
    sorted_cats = dict(sorted(by_category.items(), key=lambda x: -x[1]))

    return SpendSummary(
        by_category=sorted_cats,
        item_count=non_discount_count,
        total=receipt_total,
        discount=round(discount_total, 2) if discount_total else None,
    )


def print_report(data: ReceiptData) -> None:
    """
    Print a formatted receipt analysis report to stdout.

    Args:
        data: Fully populated ReceiptData (must have summary set).
    """
    W = 56
    summary = data.summary

    print("\n" + "═" * W)
    print(f"  🧾  RECEIPT ANALYSIS  —  {data.store}")
    print(f"  📅  {data.date}")
    print("═" * W)

    # Line items table
    print(f"\n  {'ITEM':<28} {'CATEGORY':<16} {'PRICE':>6}")
    print("  " + "─" * (W - 2))
    for item in data.items:
        price_str = f"£{item.price:.2f}" if item.price >= 0 else f"-£{abs(item.price):.2f}"
        icon = CATEGORY_ICONS.get(item.category, "📦")
        print(
            f"  {item.name[:27]:<28} "
            f"{icon}{item.category[:14]:<15} "
            f"{price_str:>6}"
        )

    # Category breakdown with ASCII bar chart
    if summary:
        print("\n" + "─" * W)
        print(f"\n{'  CATEGORY SPEND':}")
        print("  " + "─" * (W - 2))
        total_spend = summary.total or sum(summary.by_category.values()) or 1
        for cat, amt in summary.by_category.items():
            bar_len = int((amt / total_spend) * 24)
            bar = "█" * bar_len + "░" * (24 - bar_len)
            icon = CATEGORY_ICONS.get(cat, "📦")
            print(f"  {icon}{cat:<22} {bar}  £{amt:.2f}")

        print("\n" + "─" * W)
        print(f"  Items purchased : {summary.item_count}")
        if summary.total:
            print(f"  Total           : £{summary.total:.2f}")
        if summary.discount:
            print(f"  You saved       : £{summary.discount:.2f}  🎉")

    print("═" * W + "\n")
