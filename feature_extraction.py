"""Feature extraction: colour, texture (GLCM) and shape features.

A single function :func:`extract_feature_vector` converts *any* image source
into a fixed-length, finite ``float32`` NumPy vector.  It runs the **same**
preprocessing pipeline (:func:`image_processing.process_image`) used during
training and inference, guaranteeing identical feature vectors at train time
and predict time.

Feature groups (all numeric, no NaN/Inf):

COLOR (computed on the final processed image)
  - mean R, mean G, mean B                                  [3]
  - normalised HSV histogram (16 hue + 8 sat + 8 value)     [32]
  - green / yellow / brown pixel percentages                [3]

TEXTURE (GLCM on 32-level grayscale, distances=[1],
         angles=[0, 45, 90, 135], averaged over angles)
  - contrast, homogeneity, energy, correlation              [4]

SHAPE (largest contour of the leaf mask; zeros when no contour)
  - contour area, perimeter, aspect ratio                   [3]

Total feature count: see :data:`FEATURE_NAMES`.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from image_processing import (
    GREEN_HSV_LOWER,
    GREEN_HSV_UPPER,
    ProcessedImage,
    process_image,
    to_hsv,
    to_rgb,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Number of histogram bins per HSV channel.
HSV_HIST_BINS: tuple[int, int, int] = (16, 8, 8)

#: Number of gray levels used for GLCM computation.
GLCM_LEVELS: int = 32

#: GLCM pixel distances.
GLCM_DISTANCES: tuple[int, ...] = (1,)

#: GLCM angles in radians (0, 45, 90, 135 degrees).
GLCM_ANGLES: tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)

#: GLCM properties requested.
GLCM_PROPERTIES: tuple[str, ...] = ("contrast", "homogeneity", "energy", "correlation")

# HSV ranges for disease-colour indicators (OpenCV hue 0-179).
_YELLOW_HSV_LOWER = (15, 40, 40)
_YELLOW_HSV_UPPER = (35, 255, 255)
_BROWN_HSV_LOWER = (5, 30, 20)
_BROWN_HSV_UPPER = (25, 255, 200)


def _hsv_hist_bin_names(prefix: str, bins: int) -> list[str]:
    return [f"hsv_hist_{prefix}_{i}" for i in range(bins)]


def build_feature_names() -> list[str]:
    """Return the ordered list of feature names (stable order)."""
    names: list[str] = ["mean_r", "mean_g", "mean_b"]
    names += _hsv_hist_bin_names("hue", HSV_HIST_BINS[0])
    names += _hsv_hist_bin_names("saturation", HSV_HIST_BINS[1])
    names += _hsv_hist_bin_names("value", HSV_HIST_BINS[2])
    names += ["green_pixel_percentage", "yellow_pixel_percentage", "brown_pixel_percentage"]
    names += [f"glcm_{prop}" for prop in GLCM_PROPERTIES]
    names += ["contour_area", "contour_perimeter", "aspect_ratio"]
    return names


#: Stable, ordered feature names.  ``len(FEATURE_NAMES)`` == feature-vector size.
FEATURE_NAMES: list[str] = build_feature_names()

#: Number of features in every vector.
NUM_FEATURES: int = len(FEATURE_NAMES)


def feature_names() -> list[str]:
    """Return a copy of the ordered feature-name list."""
    return list(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Individual feature groups
# ---------------------------------------------------------------------------


def color_features(image_rgb: np.ndarray) -> dict[str, float]:
    """Colour features: mean RGB, HSV histogram, colour percentages."""
    image_rgb = to_rgb(image_rgb)
    hsv = to_hsv(image_rgb)

    height, width = image_rgb.shape[:2]
    total_pixels = max(height * width, 1)

    mean_r = float(image_rgb[..., 0].mean())
    mean_g = float(image_rgb[..., 1].mean())
    mean_b = float(image_rgb[..., 2].mean())

    # Normalised per-channel HSV histograms (OpenCV ranges).
    hue_n, sat_n, val_n = HSV_HIST_BINS
    hue_hist = cv2.calcHist([hsv], [0], None, [hue_n], [0, 180]).flatten().astype(np.float64)
    sat_hist = cv2.calcHist([hsv], [1], None, [sat_n], [0, 256]).flatten().astype(np.float64)
    val_hist = cv2.calcHist([hsv], [2], None, [val_n], [0, 256]).flatten().astype(np.float64)
    hue_sum, sat_sum, val_sum = hue_hist.sum(), sat_hist.sum(), val_hist.sum()
    if hue_sum > 0:
        hue_hist /= hue_sum
    if sat_sum > 0:
        sat_hist /= sat_sum
    if val_sum > 0:
        val_hist /= val_sum

    green_mask = cv2.inRange(
        hsv, np.array(GREEN_HSV_LOWER, np.uint8), np.array(GREEN_HSV_UPPER, np.uint8)
    )
    yellow_mask = cv2.inRange(
        hsv, np.array(_YELLOW_HSV_LOWER, np.uint8), np.array(_YELLOW_HSV_UPPER, np.uint8)
    )
    brown_mask = cv2.inRange(
        hsv, np.array(_BROWN_HSV_LOWER, np.uint8), np.array(_BROWN_HSV_UPPER, np.uint8)
    )

    green_pct = float(np.count_nonzero(green_mask)) / total_pixels * 100.0
    yellow_pct = float(np.count_nonzero(yellow_mask)) / total_pixels * 100.0
    brown_pct = float(np.count_nonzero(brown_mask)) / total_pixels * 100.0

    result: dict[str, float] = {
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "green_pixel_percentage": green_pct,
        "yellow_pixel_percentage": yellow_pct,
        "brown_pixel_percentage": brown_pct,
    }
    for i in range(hue_n):
        result[f"hsv_hist_hue_{i}"] = float(hue_hist[i])
    for i in range(sat_n):
        result[f"hsv_hist_saturation_{i}"] = float(sat_hist[i])
    for i in range(val_n):
        result[f"hsv_hist_value_{i}"] = float(val_hist[i])
    return result


def texture_features_glcm(image_rgb: np.ndarray) -> dict[str, float]:
    """GLCM texture features averaged over the four angles."""
    image_rgb = to_rgb(image_rgb)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Quantise to GLCM_LEVELS for speed and stability.
    gray_float = gray.astype(np.float64) / 255.0
    quantized = np.round(gray_float * (GLCM_LEVELS - 1)).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=list(GLCM_DISTANCES),
        angles=list(GLCM_ANGLES),
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    features: dict[str, float] = {}
    for prop in GLCM_PROPERTIES:
        value = float(np.mean(graycoprops(glcm, prop)))
        if not np.isfinite(value):
            value = 0.0
        features[f"glcm_{prop}"] = value
    return features


def shape_features(image_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> dict[str, float]:
    """Shape features from the largest contour.

    Returns ``contour_area``, ``contour_perimeter`` and ``aspect_ratio``
    (bounding-box width / height).  Returns zeros when no contour is found.
    """
    image_rgb = to_rgb(image_rgb)

    if mask is None:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        _, bin_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Non-black pixels (background-suppressed images).
        nonzero = (image_rgb.any(axis=2).astype(np.uint8)) * 255
        bin_mask = cv2.bitwise_or(bin_mask, nonzero)
    else:
        bin_mask = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255

    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    area = 0.0
    perimeter = 0.0
    aspect_ratio = 0.0

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        _, _, w, h = cv2.boundingRect(largest)
        aspect_ratio = float(w) / float(h) if h > 0 else 0.0

    return {
        "contour_area": area,
        "contour_perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
    }


# ---------------------------------------------------------------------------
# Feature vector assembly
# ---------------------------------------------------------------------------


def _safe(value: float) -> float:
    """Replace NaN / +-Inf with 0.0."""
    return float(value) if np.isfinite(value) else 0.0


def extract_features(processed: ProcessedImage) -> dict[str, float]:
    """Extract the full named feature dict from a :class:`ProcessedImage`."""
    final = processed.final
    color = color_features(final)
    texture = texture_features_glcm(final)
    shape = shape_features(final, mask=processed.leaf_mask)
    merged = {**color, **texture, **shape}
    return {name: _safe(merged.get(name, 0.0)) for name in FEATURE_NAMES}


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert a named feature dict to an ordered ``float32`` vector."""
    return np.array([_safe(features.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def extract_feature_vector(source: Union[Any, ProcessedImage]) -> np.ndarray:
    """End-to-end: preprocess *source* then return a fixed-length vector.

    ``source`` may be any image source accepted by
    :func:`image_processing.load_image`, or an already-built
    :class:`ProcessedImage`.  The returned vector always has length
    :data:`NUM_FEATURES` and contains only finite values.
    """
    if isinstance(source, ProcessedImage):
        processed = source
    else:
        processed = process_image(source)
    return features_to_vector(extract_features(processed))


def extract_feature_dict(source: Union[Any, ProcessedImage]) -> dict[str, float]:
    """End-to-end named feature extraction (preprocesses if needed)."""
    if isinstance(source, ProcessedImage):
        processed = source
    else:
        processed = process_image(source)
    return extract_features(processed)
