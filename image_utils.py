"""
Image validation and encoding utilities for Agri Doctor.

Responsibilities:
- Validate uploaded image format, size, and minimum dimensions.
- Strip EXIF metadata (removes GPS coordinates, device info).
- Resize large images to stay within model token budgets.
- Encode images to Base64 for multimodal LLM calls.
"""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from typing import Optional

from PIL import Image, UnidentifiedImageError

from utils.logger import get_logger

logger = get_logger(__name__)

# Constants
MAX_IMAGE_SIZE_MB: float = 10.0
MIN_DIMENSION: int = 100
MAX_DIMENSION: int = 1024  # resize target for cost efficiency
ALLOWED_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "JPG"})
ALLOWED_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/jpg"})


@dataclass
class ImageValidationResult:
    valid: bool
    error_message: Optional[str]
    width: int = 0
    height: int = 0
    format: str = ""
    size_bytes: int = 0
    sha256_hash: str = ""


@dataclass
class EncodedImage:
    base64_string: str
    mime_type: str
    width: int
    height: int
    size_bytes: int
    sha256_hash: str


def validate_image(
    image_bytes: bytes,
    max_size_mb: float = MAX_IMAGE_SIZE_MB,
    min_dimension: int = MIN_DIMENSION,
) -> ImageValidationResult:
    """
    Validate that image_bytes represent a supported, safe, usable image.

    Returns ImageValidationResult with valid=True if all checks pass.
    """
    size_bytes = len(image_bytes)
    max_size_bytes = int(max_size_mb * 1024 * 1024)

    # Size check
    if size_bytes == 0:
        return ImageValidationResult(valid=False, error_message="Uploaded file is empty.")
    if size_bytes > max_size_bytes:
        mb = size_bytes / (1024 * 1024)
        return ImageValidationResult(
            valid=False,
            error_message=f"Image is {mb:.1f} MB. Maximum allowed size is {max_size_mb} MB.",
        )

    # Format and dimension check
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = img.format or ""
            if fmt.upper() not in ALLOWED_FORMATS:
                return ImageValidationResult(
                    valid=False,
                    error_message=(
                        f"Unsupported image format '{fmt}'. "
                        "Please upload a JPG or PNG file."
                    ),
                )
            width, height = img.size
            if width < min_dimension or height < min_dimension:
                return ImageValidationResult(
                    valid=False,
                    error_message=(
                        f"Image is too small ({width}×{height} px). "
                        f"Minimum dimension is {min_dimension}×{min_dimension} px."
                    ),
                )

            sha256 = hashlib.sha256(image_bytes).hexdigest()
            return ImageValidationResult(
                valid=True,
                error_message=None,
                width=width,
                height=height,
                format=fmt,
                size_bytes=size_bytes,
                sha256_hash=sha256,
            )
    except UnidentifiedImageError:
        return ImageValidationResult(
            valid=False,
            error_message="Cannot read the uploaded file as an image. Please upload a valid JPG or PNG.",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Image validation error: %s", type(exc).__name__)
        return ImageValidationResult(
            valid=False,
            error_message="An error occurred while reading the image. Please try again.",
        )


def prepare_image(
    image_bytes: bytes,
    max_dimension: int = MAX_DIMENSION,
) -> EncodedImage:
    """
    Prepare image for LLM submission:
    1. Strip EXIF metadata (removes GPS, device serial numbers).
    2. Resize if larger than max_dimension while preserving aspect ratio.
    3. Encode to Base64.

    Always outputs JPEG for consistency and smaller payload size.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        # Strip EXIF by converting through raw pixel data
        # Creating a new image from getdata() drops all metadata
        clean = Image.new(img.mode, img.size)
        clean.putdata(list(img.getdata()))

        # Convert to RGB (handles RGBA PNG, palette images, etc.)
        if clean.mode not in ("RGB", "L"):
            clean = clean.convert("RGB")

        # Resize if too large (preserve aspect ratio)
        width, height = clean.size
        if width > max_dimension or height > max_dimension:
            clean.thumbnail((max_dimension, max_dimension), Image.LANCZOS)
            logger.info(
                "Image resized from %dx%d to %dx%d",
                width,
                height,
                clean.width,
                clean.height,
            )

        # Encode to JPEG bytes
        buf = io.BytesIO()
        clean.save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()

    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
    sha256 = hashlib.sha256(jpeg_bytes).hexdigest()

    return EncodedImage(
        base64_string=b64,
        mime_type="image/jpeg",
        width=clean.width,
        height=clean.height,
        size_bytes=len(jpeg_bytes),
        sha256_hash=sha256,
    )


def get_image_data_url(encoded: EncodedImage) -> str:
    """Return a data: URL suitable for embedding in multimodal LLM messages."""
    return f"data:{encoded.mime_type};base64,{encoded.base64_string}"
