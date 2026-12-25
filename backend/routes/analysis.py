"""
analysis.py — Flask API Blueprint for Health Checks and Image Deepfake Analysis

Endpoints:
    GET  /api/health   — Server & model readiness check.
    POST /api/analyze  — Validate uploaded image, run prediction service, clean up temp file.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from services.image_validator import (
    ImageValidationError,
    cleanup_temp_file,
    validate_and_save_image,
)
from services.prediction_service import (
    ModelNotAvailableError,
    PredictionError,
)

logger = logging.getLogger(__name__)

analysis_bp = Blueprint("analysis", __name__, url_prefix="/api")

EXPECTED_FIELD_NAME = "image"


def _error_response(error_code: str, message: str, status_code: int):
    """Return a consistent JSON error payload with the appropriate HTTP status."""
    return (
        jsonify(
            {
                "status": "error",
                "error_code": error_code,
                "message": message,
            }
        ),
        status_code,
    )


@analysis_bp.route("/health", methods=["GET"])
def health_check():
    """Lightweight health check endpoint exposing server status and model readiness."""
    prediction_service = current_app.extensions["prediction_service"]
    model_status = prediction_service.get_status()
    return (
        jsonify(
            {
                "status": "ok",
                "service": "Multimedia Deepfake Detection System API",
                "scope": "image-only-mvp",
                "max_file_size_mb": 5,
                "allowed_formats": ["jpg", "jpeg", "png"],
                **model_status,
            }
        ),
        200,
    )


@analysis_bp.route("/analyze", methods=["POST"])
def analyze_image():
    """
    Accept a single uploaded image (multipart/form-data, field name: "image"),
    validate format/size/content/decodability, pass it to the prediction service,
    and ALWAYS delete the temporary upload afterwards.
    """
    # Reject non-multipart requests cleanly
    if not request.content_type or "multipart/form-data" not in request.content_type.lower():
        return _error_response(
            error_code="INVALID_REQUEST",
            message="Expected a multipart/form-data request containing an image file.",
            status_code=400,
        )

    if EXPECTED_FIELD_NAME not in request.files:
        return _error_response(
            error_code="MISSING_IMAGE",
            message="Please select an image first. Expected multipart field name: 'image'.",
            status_code=400,
        )

    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    prediction_service = current_app.extensions["prediction_service"]
    validated_image = None

    try:
        # 1. Validate extension, MIME, size (<= 5 MB), magic bytes, and Pillow decode
        validated_image = validate_and_save_image(request.files[EXPECTED_FIELD_NAME], upload_dir)

        # 2. Pass validated temporary image path to the modular prediction service
        result = prediction_service.predict(validated_image.temp_path)
        return jsonify(result), 200

    except ImageValidationError as err:
        return _error_response(err.error_code, err.message, err.http_status)

    except ModelNotAvailableError as err:
        return _error_response(err.error_code, err.message, 503)

    except PredictionError as err:
        return _error_response(err.error_code, err.message, 500)

    except Exception:
        logger.exception("Unhandled error during /api/analyze request")
        return _error_response(
            error_code="INTERNAL_SERVER_ERROR",
            message="An internal server error occurred while processing the request.",
            status_code=500,
        )

    finally:
        # 3. Guarantee temporary uploaded file removal even when errors occur
        if validated_image is not None:
            cleanup_temp_file(validated_image.temp_path)
