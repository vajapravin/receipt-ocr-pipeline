"""
preprocess.py
=============
Image pre-processing stage of the OCR pipeline.

Why pre-processing matters for ML/OCR:
    Tesseract's LSTM model was trained on clean printed text at ~300 DPI.
    Real-world receipt photos suffer from:
      - Low resolution (phone camera, close-up shot)
      - Uneven lighting (shadows, specular reflection on thermal paper)
      - Slight rotation (hand-held photo)
      - JPEG compression noise
    Each function below targets one of these failure modes.
"""

import cv2
import numpy as np


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Full pre-processing pipeline for a receipt image.

    Stages (in order):
        1. Load as grayscale
        2. Upscale ×2  (Tesseract accuracy peaks around 300 DPI)
        3. Denoise
        4. Adaptive threshold  →  clean binary image
        5. Deskew

    Args:
        image_path: Absolute or relative path to the image file.

    Returns:
        Pre-processed single-channel uint8 numpy array.

    Raises:
        FileNotFoundError: If the image cannot be loaded.
    """
    img = _load_grayscale(image_path)
    img = _upscale(img)
    img = _denoise(img)
    img = _binarise(img)
    img = _deskew(img)
    return img


# ── Private helpers ────────────────────────────────────────────────────────────

def _load_grayscale(path: str) -> np.ndarray:
    """Load image and convert to grayscale in one step."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(
            f"Could not load image at '{path}'. "
            "Check the path and ensure OpenCV supports the file format."
        )
    return img


def _upscale(img: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """
    Upscale by `factor` using bicubic interpolation.

    Bicubic (vs nearest-neighbour or bilinear) preserves character edges
    better — important for thin strokes in small receipt fonts.
    """
    return cv2.resize(
        img, None,
        fx=factor, fy=factor,
        interpolation=cv2.INTER_CUBIC
    )


def _denoise(img: np.ndarray, strength: int = 10) -> np.ndarray:
    """
    Non-local means denoising.

    `strength` (h parameter): higher = more aggressive smoothing.
    Typical range for receipts: 7–15.
    Too high → blurs character edges; too low → noise survives thresholding.
    """
    return cv2.fastNlMeansDenoising(img, h=strength)


def _binarise(img: np.ndarray) -> np.ndarray:
    """
    Convert grayscale to binary (black text on white background).

    Uses *adaptive* thresholding (Gaussian-weighted neighbourhood mean)
    rather than a global threshold. This handles receipts where one half
    is in shadow — a global threshold would black-out those regions.

    Key parameters:
        blockSize : Neighbourhood size (must be odd). Larger = more context,
                    but slower and less sensitive to local variation.
        C         : Constant subtracted from mean. Positive C makes the
                    threshold stricter (suppresses light noise).
    """
    return cv2.adaptiveThreshold(
        img,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )


def _deskew(img: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
    """
    Rotate the image to correct small tilts.

    Algorithm:
        1. Find all dark pixel coordinates.
        2. Fit a minimum-area bounding rectangle around them.
        3. The rectangle's angle is the text skew angle.
        4. Rotate by that angle.

    Only corrects within ±max_angle to avoid catastrophic rotation on
    images where the bounding box angle is misleading.
    """
    coords = np.column_stack(np.where(img < 128))
    if len(coords) == 0:
        return img

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle

    if abs(angle) > max_angle or abs(angle) < 0.5:
        return img   # skip — either negligible or likely wrong estimate

    h, w = img.shape
    centre = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(centre, angle, scale=1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
