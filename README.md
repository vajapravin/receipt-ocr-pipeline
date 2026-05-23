# bill_ocr_ml

A modular Python pipeline that extracts, parses, and classifies itemised spending data from receipt images using Tesseract OCR.

Built as a machine learning coursework project to demonstrate a real-world NLP/CV pipeline: image pre-processing → OCR → regex NER → rule-based classification → spend analytics.

---

## Features

- **Image pre-processing** — grayscale, upscaling, denoising, adaptive thresholding, deskewing
- **Tesseract OCR** — LSTM engine with confidence scoring per word
- **Regex NER parser** — extracts item name, price, and VAT type (`A`/`B`) from each line
- **Keyword classifier** — maps items to spending categories (Dairy, Produce, Snacks, etc.)
- **Spend summariser** — aggregates totals by category with discount tracking
- **JSON output** — full structured output via `--json` flag
- **Jupyter notebook** — interactive exploration and classifier evaluation

---

## Project Structure

```
bill_ocr_ml/
├── src/
│   ├── __init__.py       # Public API — analyse_receipt()
│   ├── models.py         # Dataclasses: LineItem, ReceiptData, SpendSummary
│   ├── preprocess.py     # Image pre-processing pipeline
│   ├── ocr_engine.py     # Tesseract OCR wrapper
│   ├── parser.py         # Regex NER — extracts items from raw OCR text
│   └── utils.py          # Classifier, aggregator, report printer
├── data/
│   └── receipts/         # Put your receipt images here
├── tests/
│   └── test_parser.py    # Unit tests for parser and classifier
├── notebooks/
│   └── exploration.ipynb # Step-by-step interactive exploration
├── main.py               # CLI entry point
└── requirements.txt
```

---

## Installation

### 1. Install Tesseract (system dependency)

```bash
# Ubuntu / Debian
sudo apt install tesseract-ocr

# macOS
brew install tesseract

# Windows
# Download installer: https://github.com/UB-Mannheim/tesseract/wiki
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Command line

```bash
# Formatted report (default)
python main.py data/receipts/receipt.jpg

# JSON output
python main.py data/receipts/receipt.jpg --json
```

### As a Python module

```python
from src import analyse_receipt

data = analyse_receipt("data/receipts/receipt.jpg")

# Access structured data
print(data.store)           # "Lidl"
print(data.total)           # 14.51
print(data.summary.discount)  # 0.40

for item in data.items:
    print(item.name, item.price, item.category, item.vat_type)

# Serialise to JSON
print(data.to_json())
```

### Example output

```
════════════════════════════════════════════════════════
  🧾  RECEIPT ANALYSIS  —  Lidl
  📅  20/05/26
════════════════════════════════════════════════════════

  ITEM                           CATEGORY         PRICE
  ──────────────────────────────────────────────────────
  British Whole Milk 4 Pints   🥛Dairy            £1.65
  Tropical Juice Drink         🧃Beverages        £1.49
  Salt Vinegar Snack           🍿Snacks           £1.69
  Basmati Rice 1Kg             🌾Grains & Stapl   £1.79
  Sweet Potatoes 1Kg @080761   🍿Snacks           £1.19
  Chillies 0080632             🥦Produce          £6.79
  Potatoes 2.5Kg 0083245       🥦Produce          £1.65
  Plums 0080417                🥦Produce          £1.99
  Conference Pears 0080272     🥦Produce          £1.49
  Garlic 0083634               🥦Produce          £6.87
  Bananas Loose 0080000        🥦Produce          £8.91
  A A % 11.93                  📦Other            £6.80
  B 20% 2.58                   📦Other            £6.43

  ──────────────────────────────────────────────────────
  CATEGORY SPEND
  ──────────────────────────────────────────────────────
  🥦Produce             ████████████░░░░░░░░░░░░  £7.81
  🌾Grains & Staples    ████░░░░░░░░░░░░░░░░░░░░  £1.79
  🥛Dairy               ███░░░░░░░░░░░░░░░░░░░░░  £1.65
  🍿Snacks              ██░░░░░░░░░░░░░░░░░░░░░░  £1.09
  🧃Beverages           ██░░░░░░░░░░░░░░░░░░░░░░  £1.49

  Items purchased : 11
  Total           : £14.51
  You saved       : £0.40  🎉
════════════════════════════════════════════════════════
```

---

## Data Models

```python
@dataclass
class LineItem:
    name: str
    price: float
    category: str = "Other"
    vat_type: str | None = None   # "A" = 0% VAT, "B" = 20% VAT, None = discount

@dataclass
class SpendSummary:
    by_category: dict[str, float]
    item_count: int
    total: float | None
    discount: float | None

@dataclass
class ReceiptData:
    store: str
    date: str
    items: list[LineItem]
    total: float | None
    discount: float | None
    raw_text: str
    summary: SpendSummary | None
```

---

## OCR Pipeline

```
Receipt image
     │
     ▼
preprocess.py
  ├── Grayscale conversion
  ├── 2× upscale (bicubic)
  ├── Non-local means denoise
  ├── Adaptive threshold → binary image
  └── Deskew (corrects tilt up to ±10°)
     │
     ▼
ocr_engine.py
  └── Tesseract LSTM (--oem 3 --psm 6)
     │
     ▼
parser.py  (Regex NER)
  ├── Store name, date detection
  ├── Total / discount footer detection
  └── Line item extraction → name, price, vat_type
     │
     ▼
utils.py
  ├── Keyword classifier → category
  └── Spend aggregation → SpendSummary
```

---

## VAT Types

UK receipts label each item with a VAT rate code. This project captures it as `vat_type` on each `LineItem`:

| Code | Rate | Typical items |
|------|------|---------------|
| `A`  | 0%   | Most food (milk, bread, fruit, vegetables) |
| `B`  | 20%  | Snacks, fizzy drinks, alcohol, non-food |
| `None` | — | Discount lines (no VAT code printed) |

---

## Spending Categories

The classifier maps item names to one of these categories via keyword lookup. Categories are checked in order — first match wins, so more specific categories are listed before broader ones to avoid false positives (e.g. `Snacks` before `Produce` so "Onion Rings" → Snacks, not Produce).

| Category | Icon | Example items |
|---|---|---|
| Health & Fitness | 💪 | Whey Protein Powder, Supplements |
| Dairy | 🥛 | Milk, Cheese, Yogurt |
| Eggs | 🥚 | Free Range Eggs |
| Bakery | 🍞 | White Loaf, Custard Creams, Croissants |
| Beverages | 🧃 | Juice, Water, Coffee |
| Snacks | 🍿 | Crisps, Onion Rings, Chocolate |
| Meat & Fish | 🥩 | Chicken Drumsticks, Salmon, Mince |
| Produce | 🥦 | Fruit, Vegetables, Potatoes |
| Grains & Staples | 🌾 | Rice, Pasta, Sugar, Flour |
| Condiments & Spreads | 🫙 | Jam, Ketchup, Mustard, Mayo |
| Spices & Herbs | 🌶️ | Salt, Pepper, Paprika, Oregano |
| Frozen | 🧊 | Ice cream, Frozen meals |
| Household | 🧹 | Cotton Buds, Detergent, Bin bags |
| Discount | 🏷️ | Price cuts, Savings |
| Other | 📦 | Anything unmatched |

To upgrade to an ML classifier, replace `classify_item()` in `utils.py` with a trained model (e.g. `scikit-learn` TF-IDF + Naive Bayes, or a fine-tuned `DistilBERT`).

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Notebook

The Jupyter notebook at `notebooks/exploration.ipynb` lets you:

- Visualise each pre-processing stage side-by-side
- Inspect raw Tesseract output with confidence scores
- View spend charts (bar + pie)
- Run a labelled evaluation of the classifier with precision/recall

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## Troubleshooting

**`None` returned for all items**
Delete stale bytecode cache — Python may be running an old compiled version:
```bash
find . -name "*.pyc" -delete && find . -name "__pycache__" -type d -exec rm -rf {} +
```

**`TesseractNotFoundError`**
Tesseract is not on your PATH. Either install it (see above) or set the path manually in `ocr_engine.py`:
```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

**Low accuracy on a specific receipt**
- Ensure the image is well-lit and in focus
- Try a higher resolution scan (300 DPI+)
- Inspect the pre-processing stages in the notebook to identify where quality degrades

---

## Requirements

- Python 3.11+
- Tesseract 5.x
- See `requirements.txt` for Python packages
