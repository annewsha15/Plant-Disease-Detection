"""Image loading, enhancement and segmentation utilities.

This module implements the complete image-processing pipeline used both during
training (:mod:`train_model`) and inference (:mod:`prediction`).  Keeping the
preprocessing in a single place guarantees that *exactly* the same steps are
applied to every image, which is essential for a machine-learning system to
produce consistent feature vectors.

Pipeline (see :func:`process_image`)
------------------------------------
1. **Image loading**        - path / bytes / file-like / PIL / NumPy input.
2. **Resize**               - fixed ``IMG_SIZE x IMG_SIZE`` (default 256x256).
3. **RGB conversion**       - guaranteed 3-channel ``uint8`` RGB output.
4. **Noise reduction**      - Gaussian blur.
5. **Contrast enhancement** - CLAHE (Contrast Limited Adaptive Histogram
                              Equalization) on the LAB luminance channel.
6. **Sharpening**           - unsharp masking.
7. **HSV conversion**       - colour-space conversion for segmentation.
8. **Green segmentation**   - HSV mask isolating green (leaf) pixels.
9. **Background suppression** - leaf mask removes uniform background where
                              appropriate (falls back to the full frame when
                              segmentation would erase the image).

Only OpenCV, NumPy and Pillow are used - no extra dependencies.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Fixed square size every image is resized to before processing.
IMG_SIZE: int = 256

#: Image file extensions accepted by :func:`load_image`.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm", ".gif"}
)

#: CLAHE parameters.
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)

#: Gaussian-blur kernel for noise reduction.
GAUSSIAN_KERNEL_SIZE: tuple[int, int] = (5, 5)

#: Unsharp-mask strength for sharpening.
SHARPEN_AMOUNT: float = 1.5

#: HSV inclusive range for "green" leaf pixels (OpenCV hue is 0-179).
GREEN_HSV_LOWER: tuple[int, int, int] = (25, 40, 40)
GREEN_HSV_UPPER: tuple[int, int, int] = (95, 255, 255)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ImageProcessingError(Exception):
    """Base class for all image-processing errors."""


class UnsupportedImageFormatError(ImageProcessingError):
    """Raised when the file extension / format is not supported."""


class CorruptedImageError(ImageProcessingError):
    """Raised when an image cannot be decoded (corrupted / invalid data)."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ProcessedImage:
    """Container for the six outputs of :func:`process_image`."""

    original: np.ndarray  # 1. original RGB image (untouched)
    resized: np.ndarray  # 2. resized to IMG_SIZE x IMG_SIZE (RGB)
    denoised: np.ndarray  # 3. Gaussian-blur denoised
    enhanced: np.ndarray  # 4. CLAHE + sharpened
    hsv_segmented: np.ndarray  # 5. green-segmented image (HSV mask applied)
    final: np.ndarray  # 6. fully processed image used for feature extraction
    hsv: np.ndarray  # bonus: HSV representation of `enhanced`
    leaf_mask: np.ndarray  # bonus: 0/255 leaf mask used for background suppression

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return the six required outputs (+ extras) as a dict."""
        return {
            "original": self.original,
            "resized": self.resized,
            "denoised": self.denoised,
            "enhanced": self.enhanced,
            "hsv_segmented": self.hsv_segmented,
            "final": self.final,
            "hsv": self.hsv,
            "leaf_mask": self.leaf_mask,
        }


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

ImageSource = Union[str, Path, bytes, bytearray, io.BytesIO, np.ndarray, Image.Image, Any]


def is_supported_extension(path: Union[str, Path]) -> bool:
    """Return True if *path* has a supported image extension."""
    return Path(str(path)).suffix.lower() in SUPPORTED_EXTENSIONS


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalise an array to 3-channel ``uint8`` RGB."""
    if image is None:
        raise CorruptedImageError("Image data is empty.")

    img = np.asarray(image)

    if img.size == 0:
        raise CorruptedImageError("Image data is empty.")

    # Floating point inputs: rescale to 0-255 when in [0, 1], else clip.
    if np.issubdtype(img.dtype, np.floating):
        img = np.nan_to_num(img, nan=0.0, posinf=255.0, neginf=0.0)
        if img.max() <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.integer):
            info = np.iinfo(img.dtype)
            scale = 255.0 / max(info.max, 1)
            img = np.clip(img.astype(np.float64) * scale, 0, 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    # Channel handling.
    if img.ndim == 2:  # grayscale -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3:
        if img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:  # RGBA -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif img.shape[2] == 2:  # grayscale + alpha -> RGB
            img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2RGB)
        elif img.shape[2] != 3:
            raise CorruptedImageError(f"Unsupported number of channels: {img.shape[2]}")
    else:
        raise CorruptedImageError(f"Unsupported image shape: {img.shape}")

    return np.ascontiguousarray(img)


def _decode_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes into an RGB array (OpenCV first, Pillow fallback)."""
    if not data:
        raise CorruptedImageError("Image byte stream is empty.")

    # OpenCV returns BGR; convert to RGB.
    buf = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is not None:
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    # Fall back to Pillow (handles some formats OpenCV cannot).
    try:
        with Image.open(io.BytesIO(data)) as pil:
            return np.array(pil.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptedImageError(
            "Could not decode image. The file may be corrupted or in an "
            "unsupported format."
        ) from exc


def load_image(source: ImageSource) -> np.ndarray:
    """Load *source* and return an RGB ``uint8`` NumPy array.

    ``source`` may be:
      * a path (``str`` / ``os.PathLike``) to an image file,
      * raw image ``bytes`` / ``bytearray``,
      * a binary file-like object (e.g. ``io.BytesIO`` or a Streamlit
        ``UploadedFile``),
      * an existing ``PIL.Image.Image``,
      * a ``numpy.ndarray`` (assumed RGB; grayscale / RGBA handled).

    Raises
    ------
    UnsupportedImageFormatError
        If a path has an unsupported extension.
    CorruptedImageError
        If the image data cannot be decoded.
    FileNotFoundError
        If a path does not exist.
    """
    # PIL image
    if isinstance(source, Image.Image):
        try:
            return np.array(source.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise CorruptedImageError("Could not read PIL image.") from exc

    # Already an array
    if isinstance(source, np.ndarray):
        return _ensure_rgb_uint8(source)

    # Raw bytes
    if isinstance(source, (bytes, bytearray)):
        return _ensure_rgb_uint8(_decode_bytes(bytes(source)))

    # File-like object (e.g. Streamlit UploadedFile, io.BytesIO, open file)
    read = getattr(source, "read", None)
    if callable(read) and not isinstance(source, (str, bytes, Path)):
        name = getattr(source, "name", None)
        if isinstance(name, str) and name and not is_supported_extension(name):
            raise UnsupportedImageFormatError(
                f"Unsupported image format '{Path(name).suffix}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        position = None
        try:
            position = source.tell()  # type: ignore[attr-defined]
        except (OSError, AttributeError):
            position = None
        data = read()
        if position is not None:
            try:
                source.seek(position)  # type: ignore[attr-defined]
            except (OSError, AttributeError):
                pass
        if isinstance(data, str):
            data = data.encode("utf-8")
        return _ensure_rgb_uint8(_decode_bytes(bytes(data)))

    # Path-like
    path = Path(str(source)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise CorruptedImageError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageFormatError(
            f"Unsupported image format '{path.suffix}' for '{path.name}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorruptedImageError(f"Could not read image file '{path}': {exc}") from exc
    if len(data) == 0:
        raise CorruptedImageError(f"Image file is empty: {path}")
    return _ensure_rgb_uint8(_decode_bytes(data))


def is_valid_image(source: ImageSource) -> bool:
    """Return True if *source* can be loaded as a valid image (no exception)."""
    try:
        load_image(source)
        return True
    except (ImageProcessingError, FileNotFoundError, OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Individual processing steps
# ---------------------------------------------------------------------------


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure RGB ``uint8`` output."""
    return _ensure_rgb_uint8(image)


def resize_image(image: np.ndarray, size: tuple[int, int] = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Resize *image* to *size* (width, height)."""
    image = to_rgb(image)
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Resize dimensions must be positive integers.")
    # INTER_AREA is best for shrinking; INTER_LINEAR for enlarging.
    interpolation = cv2.INTER_AREA if (image.shape[1] > width or image.shape[0] > height) else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def reduce_noise(image: np.ndarray, kernel_size: tuple[int, int] = GAUSSIAN_KERNEL_SIZE) -> np.ndarray:
    """Gaussian-blur noise reduction."""
    image = to_rgb(image)
    kx, ky = kernel_size
    kx = kx if kx % 2 == 1 else kx + 1
    ky = ky if ky % 2 == 1 else ky + 1
    return cv2.GaussianBlur(image, (kx, ky), 0)


def enhance_contrast_clahe(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Contrast enhancement using CLAHE on the LAB luminance channel."""
    image = to_rgb(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def sharpen(image: np.ndarray, amount: float = SHARPEN_AMOUNT) -> np.ndarray:
    """Sharpen via unsharp masking."""
    image = to_rgb(image)
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    sharpened = cv2.addWeighted(image, amount, blurred, -(amount - 1.0), 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to HSV (OpenCV ranges: H 0-179, S/V 0-255)."""
    return cv2.cvtColor(to_rgb(image), cv2.COLOR_RGB2HSV)


def green_segmentation(
    image: np.ndarray,
    lower: tuple[int, int, int] = GREEN_HSV_LOWER,
    upper: tuple[int, int, int] = GREEN_HSV_UPPER,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment green pixels using an HSV mask.

    Returns ``(segmented_rgb, mask)`` where ``segmented_rgb`` keeps only green
    pixels (everything else black) and ``mask`` is the 0/255 binary mask.
    """
    image = to_rgb(image)
    hsv = to_hsv(image)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    segmented = cv2.bitwise_and(image, image, mask=mask)
    return segmented, mask


def leaf_mask(image: np.ndarray) -> np.ndarray:
    """Build a 0/255 mask separating leaf pixels from uniform background.

    A pixel is considered "leaf" if it has enough saturation/value and is not
    near-white / near-black background.  Morphological opening + closing remove
    speckle noise.  Returns a uint8 mask the same HxW as *image*.
    """
    image = to_rgb(image)
    hsv = to_hsv(image)
    saturation = hsv[..., 1].astype(np.int32)
    value = hsv[..., 2].astype(np.int32)

    mask = np.where((saturation >= 35) & (value >= 30) & (value <= 245), 255, 0).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    return mask


def remove_background(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-out (black) pixels outside *mask*; keep pixels inside."""
    image = to_rgb(image)
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_bool = mask.astype(bool)
    return np.where(mask_bool[..., None], image, 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def process_image(
    source: ImageSource,
    size: tuple[int, int] = (IMG_SIZE, IMG_SIZE),
    apply_background_suppression: bool = True,
) -> ProcessedImage:
    """Run the complete enhancement + segmentation pipeline on *source*.

    Returns a :class:`ProcessedImage` with the six required outputs:

    1. ``original``      - original RGB image
    2. ``resized``       - resized to ``size`` (default 256x256)
    3. ``denoised``      - Gaussian-blur denoised
    4. ``enhanced``      - CLAHE contrast + sharpening
    5. ``hsv_segmented`` - green-segmented image (HSV mask applied)
    6. ``final``         - final processed image (enhanced + optional
                           background suppression) used for feature extraction

    Invalid images raise :class:`ImageProcessingError` subclasses.
    """
    original = load_image(source)  # keep untouched original

    resized = resize_image(original, size)

    denoised = reduce_noise(resized)

    contrasted = enhance_contrast_clahe(denoised)
    enhanced = sharpen(contrasted)

    hsv = to_hsv(enhanced)
    hsv_segmented, _green_mask = green_segmentation(enhanced)

    # Background suppression where appropriate, with a safe fallback.
    if apply_background_suppression:
        mask = leaf_mask(enhanced)
        suppressed = remove_background(enhanced, mask)
        # Fall back to the unsuppressed enhanced image if masking removes
        # (almost) everything, which would destroy all signal.
        if int(np.count_nonzero(mask)) >= max(16, int(mask.size * 0.01)):
            final = suppressed
        else:
            final = enhanced
            mask = np.full(enhanced.shape[:2], 255, dtype=np.uint8)
    else:
        final = enhanced
        mask = np.full(enhanced.shape[:2], 255, dtype=np.uint8)

    return ProcessedImage(
        original=original,
        resized=resized,
        denoised=denoised,
        enhanced=enhanced,
        hsv_segmented=hsv_segmented,
        final=final,
        hsv=hsv,
        leaf_mask=mask,
    )


def image_properties(image: np.ndarray) -> dict[str, Any]:
    """Return basic metadata about an image array."""
    img = np.asarray(image)
    if img.ndim == 2:
        height, width = img.shape
        channels = 1
    else:
        height, width, channels = img.shape
    return {
        "height": int(height),
        "width": int(width),
        "channels": int(channels),
        "dtype": str(img.dtype),
        "min_pixel": int(img.min()) if img.size else 0,
        "max_pixel": int(img.max()) if img.size else 0,
        "mean_pixel": float(img.mean()) if img.size else 0.0,
        "file_size_pixels": int(height * width),
    }
