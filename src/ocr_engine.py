"""
ocr_engine.py
=============
Tesseract OCR wrapper with configurable parameters.

Tesseract config reference:
    --oem  (OCR Engine Mode)
        0  : Legacy engine only
        1  : Neural net LSTM only          ← best accuracy
        2  : Legacy + LSTM combined
        3  : Default (picks best available) ← we use this

    --psm  (Page Segmentation Mode)
        3  : Fully automatic segmentation (default)
        4  : Single column of text
        6  : Single uniform block of text  ← good for receipts
        11 : Sparse text (finds what it can, ignores layout)

ML relevance:
    Tesseract's LSTM (Long Short-Term Memory) engine is itself a sequence
    model — it reads character sequences left-to-right, making it much
    more robust than the legacy template-matching engine for unusual fonts.
"""

import numpy as np
import pytesseract
from PIL import Image


# Default Tesseract configuration for receipts
_DEFAULT_CONFIG = "--oem 3 --psm 6"


def extract_text(
    img: np.ndarray,
    lang: str = "eng",
    config: str = _DEFAULT_CONFIG,
) -> str:
    """
    Run Tesseract OCR on a pre-processed image array.

    Args:
        img    : Pre-processed grayscale image (numpy uint8 array).
        lang   : Tesseract language pack. 'eng' for English.
                 Install others with: sudo apt install tesseract-ocr-<lang>
        config : Tesseract CLI config string.

    Returns:
        Raw OCR output as a single multi-line string.
    """
    pil_img = Image.fromarray(img)
    return pytesseract.image_to_string(pil_img, lang=lang, config=config)


def extract_with_confidence(
    img: np.ndarray,
    lang: str = "eng",
    config: str = _DEFAULT_CONFIG,
    min_confidence: int = 60,
) -> tuple[str, float]:
    """
    Run OCR and return text alongside a mean confidence score.

    Tesseract assigns a confidence (0–100) to each recognised word.
    This function filters out low-confidence words and returns the
    mean confidence of the retained words.

    Args:
        img            : Pre-processed image array.
        lang           : Tesseract language pack.
        config         : Tesseract CLI config string.
        min_confidence : Discard words below this confidence threshold.

    Returns:
        Tuple of (filtered_text, mean_confidence).
        mean_confidence is -1.0 if no words were detected.

    Example:
        text, conf = extract_with_confidence(img)
        if conf < 70:
            print("Warning: low OCR confidence — try a higher-res image")
    """
    pil_img = Image.fromarray(img)

    # image_to_data returns a TSV-like dict with per-word metadata
    data = pytesseract.image_to_data(
        pil_img, lang=lang, config=config,
        output_type=pytesseract.Output.DICT
    )

    words, confidences = [], []
    for word, conf in zip(data["text"], data["conf"]):
        conf = int(conf)
        if conf >= min_confidence and word.strip():
            words.append(word)
            confidences.append(conf)

    text = " ".join(words)
    mean_conf = sum(confidences) / len(confidences) if confidences else -1.0
    return text, round(mean_conf, 2)


def get_tesseract_version() -> str:
    """Return the installed Tesseract version string."""
    return pytesseract.get_tesseract_version().vstring
