"""
main.py — CLI entry point
=========================
Usage:
    python main.py data/receipts/receipt.jpg
    python main.py data/receipts/receipt.jpg --json
"""

import sys
import argparse
from src import analyse_receipt


def main():
    parser = argparse.ArgumentParser(
        description="bill_ocr_ml — Extract and classify items from receipt images."
    )
    parser.add_argument("image", help="Path to the receipt image file.")
    parser.add_argument(
        "--json", action="store_true",
        help="Output full result as JSON instead of the formatted report."
    )
    args = parser.parse_args()

    result = analyse_receipt(args.image)

    if args.json:
        print(result.to_json())


if __name__ == "__main__":
    main()
