"""
image_validator.py — Server-Side Image Validation & Safe Temporary Storage

Validates uploaded images before they reach the prediction service:
1. Presence check (non-empty filename and stream).
2. Allowed extension check (.jpg, .jpeg, .png).
3. Optional MIME type check (image/jpeg, image/png when provided).
4. Exact maximum size check (<= 5 MB = 5,242,880 bytes).
5. Magic-bytes / binary file signature check (rejects renamed non-images).
6. Full Pillow integrity verify + pixel decode (catches corrupted/truncated files).
7. Safe UUID-based temporary filename inside backend/uploads/ (never trusts client paths).
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB exact limit
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
ALLOWED_PILLOW_FORMATS = {"JPEG", "PNG"}

# Canonical extension mapping per detected Pillow format
FORMAT_TO_EXTENSION = {
    "JPEG": ".jpg",
    "PNG": ".png",
}


class ImageValidationError(Exception):
    """Structured validation error returned cleanly as JSON by Flask routes."""

    def __init__(self, message: str, error_code: str, http_status: int = 400):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.http_status = http_status


@dataclass(frozen=True)
class ValidatedImage:
    """Metadata describing a validated, temporarily saved uploaded image."""

    temp_path: Path
    original_filename: str
    detected_format: str
    size_bytes: int
    width: int
    height: int


def _get_extension(filename: str) -> str:
    """Return the lowercase file extension (including leading dot) or empty string."""
    return Path(filename).suffix.lower()


def _has_valid_magic_bytes(header: bytes) -> bool:
    """Check JPEG (FF D8 FF) or PNG (89 50 4E 47 0D 0A 1A 0A) file signature."""
    if len(header) < 4:
        return False
    is_jpeg = header[:3] == b"\xff\xd8\xff"
    is_png = header[:8] == b"\x89PNG\r\n\x1a\n"
    return is_jpeg or is_png


def _measure_file_size(file_storage: FileStorage) -> int:
    """Determine stream byte length safely without loading unbounded data into RAM."""
    stream = file_storage.stream
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(0)
    return size


def cleanup_temp_file(temp_path: Optional[Path]) -> None:
    """Remove a temporary uploaded file safely, ignoring already-deleted files."""
    if temp_path is None:
        return
    try:
        if temp_path.exists():
            temp_path.unlink()
    except OSError:
        # Caller/app logger may record cleanup issues; never crash response flow.
        pass


def validate_and_save_image(file_storage: Optional[FileStorage], upload_dir: Path) -> ValidatedImage:
    """
    Validate an uploaded FileStorage object and save it under a safe UUID filename.

    The caller MUST call `cleanup_temp_file(validated.temp_path)` inside a `finally`
    block after processing completes (including when prediction raises an error).
    """
    # 1. File presence check
    if file_storage is None or not file_storage.filename or not file_storage.filename.strip():
        raise ImageValidationError(
            message="Please select an image first.",
            error_code="MISSING_IMAGE",
            http_status=400,
        )

    original_filename = Path(file_storage.filename).name.strip()
    extension = _get_extension(original_filename)

    # 2. Extension validation
    if extension not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            message="Unsupported file format. Please upload a JPG, JPEG, or PNG image.",
            error_code="UNSUPPORTED_FILE_TYPE",
            http_status=415,
        )

    # 3. MIME type validation (when provided by client)
    mimetype = (file_storage.mimetype or "").lower().strip()
    if mimetype and mimetype != "application/octet-stream" and mimetype not in ALLOWED_MIME_TYPES:
        raise ImageValidationError(
            message="Unsupported image MIME type. Please upload a JPG, JPEG, or PNG image.",
            error_code="UNSUPPORTED_FILE_TYPE",
            http_status=415,
        )

    # 4. Exact file size check (empty & > 5 MB)
    size_bytes = _measure_file_size(file_storage)
    if size_bytes == 0:
        raise ImageValidationError(
            message="The uploaded file is empty and cannot be analysed.",
            error_code="CORRUPTED_IMAGE",
            http_status=400,
        )

    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            message="This image exceeds the maximum allowed size of 5 MB.",
            error_code="FILE_TOO_LARGE",
            http_status=413,
        )

    # 5. Magic-bytes check (prevents renamed .txt / executable files)
    header = file_storage.stream.read(16)
    file_storage.stream.seek(0)
    if not _has_valid_magic_bytes(header):
        raise ImageValidationError(
            message="The file content does not match a valid JPG or PNG image.",
            error_code="INVALID_IMAGE_CONTENT",
            http_status=400,
        )

    # 6. Save to temporary UUID filename inside uploads/
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"{uuid.uuid4().hex}{extension}"
    file_storage.save(str(temp_path))

    # 7. Deep decode & corruption verification via Pillow
    try:
        with Image.open(temp_path) as img:
            detected_format = (img.format or "").upper()
            if detected_format not in ALLOWED_PILLOW_FORMATS:
                cleanup_temp_file(temp_path)
                raise ImageValidationError(
                    message="Unsupported image content. Only valid JPG and PNG images are allowed.",
                    error_code="INVALID_IMAGE_CONTENT",
                    http_status=400,
                )
            # First pass verifies container integrity
            img.verify()

        # Re-open to decode actual pixel data (catches truncated/corrupted payloads)
        with Image.open(temp_path) as img:
            img.load()
            width, height = img.size

        if width <= 0 or height <= 0:
            cleanup_temp_file(temp_path)
            raise ImageValidationError(
                message="The uploaded image has invalid dimensions.",
                error_code="CORRUPTED_IMAGE",
                http_status=400,
            )

    except ImageValidationError:
        cleanup_temp_file(temp_path)
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        cleanup_temp_file(temp_path)
        raise ImageValidationError(
            message="The uploaded image appears corrupted or unreadable. Please try another file.",
            error_code="CORRUPTED_IMAGE",
            http_status=400,
        )

    return ValidatedImage(
        temp_path=temp_path,
        original_filename=original_filename,
        detected_format=detected_format,
        size_bytes=size_bytes,
        width=width,
        height=height,
    )
