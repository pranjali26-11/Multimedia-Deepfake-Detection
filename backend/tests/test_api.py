"""
test_api.py — Automated Tests for the Flask Backend API

Runs cleanly with Python's built-in unittest module (or pytest if installed):
    python -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from services.image_validator import MAX_FILE_SIZE_BYTES  # noqa: E402
from services.prediction_service import (  # noqa: E402
    PredictionError,
    PredictionService,
)


def _make_valid_image_bytes(img_format: str = "PNG", size=(64, 64)) -> bytes:
    """Create a real in-memory PNG or JPEG image using Pillow."""
    buffer = io.BytesIO()
    img = Image.new("RGB", size, color=(56, 189, 248))
    img.save(buffer, format=img_format)
    buffer.seek(0)
    return buffer.getvalue()


class DeepfakeApiTestCase(unittest.TestCase):
    """End-to-end tests using Flask's built-in test client."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.temp_dir.name) / "uploads"
        self.nonexistent_model = Path(self.temp_dir.name) / "missing_model.pth"

        self.service = PredictionService(model_path=self.nonexistent_model)
        self.service.load_model()

        self.app = create_app(
            prediction_service=self.service,
            upload_folder=self.upload_dir,
        )
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _assert_no_leftover_uploads(self) -> None:
        files = [p for p in self.upload_dir.iterdir() if p.is_file()]
        self.assertEqual(files, [], f"Temporary upload files were not cleaned up: {files}")

    # 1. Health check & frontend serving
    def test_health_check_reports_model_unavailable(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertFalse(data["model_available"])
        self.assertEqual(data["allowed_formats"], ["jpg", "jpeg", "png"])
        self.assertEqual(data["max_file_size_mb"], 5)

    def test_frontend_index_and_about_served(self) -> None:
        with self.client.get("/") as index_res:
            self.assertEqual(index_res.status_code, 200)
            self.assertIn(b"Image Deepfake Check", index_res.data)

        with self.client.get("/about.html") as about_res:
            self.assertEqual(about_res.status_code, 200)
            self.assertIn(b"About", about_res.data)

        with self.client.get("/css/style.css") as css_res:
            self.assertEqual(css_res.status_code, 200)

        with self.client.get("/js/app.js") as js_res:
            self.assertEqual(js_res.status_code, 200)

    # 2. Valid image upload -> returns explicit MODEL_NOT_AVAILABLE (no fake prediction)
    def test_valid_png_upload_returns_model_not_available(self) -> None:
        png_bytes = _make_valid_image_bytes("PNG")
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(png_bytes), "sample.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 503)
        data = response.get_json()
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["error_code"], "MODEL_NOT_AVAILABLE")
        self.assertIn("not available", data["message"].lower())
        self.assertNotIn("predicted_class", data)
        self._assert_no_leftover_uploads()

    def test_valid_jpeg_upload_returns_model_not_available(self) -> None:
        jpg_bytes = _make_valid_image_bytes("JPEG")
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(jpg_bytes), "photo.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 503)
        data = response.get_json()
        self.assertEqual(data["error_code"], "MODEL_NOT_AVAILABLE")
        self._assert_no_leftover_uploads()

    # 3. Missing image & empty filename
    def test_missing_image_field_returns_400(self) -> None:
        response = self.client.post(
            "/api/analyze",
            data={"wrong_field": (io.BytesIO(_make_valid_image_bytes()), "a.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["error_code"], "MISSING_IMAGE")
        self._assert_no_leftover_uploads()

    def test_empty_filename_returns_400(self) -> None:
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b""), "", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error_code"], "MISSING_IMAGE")

    # 4. Unsupported file types
    def test_unsupported_extension_returns_415(self) -> None:
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b"plain text"), "notes.txt", "text/plain")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)
        data = response.get_json()
        self.assertEqual(data["error_code"], "UNSUPPORTED_FILE_TYPE")
        self._assert_no_leftover_uploads()

    def test_unsupported_gif_returns_415(self) -> None:
        gif_bytes = _make_valid_image_bytes("GIF")
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(gif_bytes), "anim.gif", "image/gif")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.get_json()["error_code"], "UNSUPPORTED_FILE_TYPE")
        self._assert_no_leftover_uploads()

    # 5. Oversized image (> 5 MB)
    def test_oversized_image_returns_413(self) -> None:
        # Just over 5 MB exact limit (within multipart envelope buffer so validator runs)
        oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * (MAX_FILE_SIZE_BYTES + 1024))
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(oversized), "huge.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error_code"], "FILE_TOO_LARGE")
        self._assert_no_leftover_uploads()

    def test_massive_payload_rejected_by_flask_413(self) -> None:
        massive = b"0" * (MAX_FILE_SIZE_BYTES + 256 * 1024)
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(massive), "massive.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error_code"], "FILE_TOO_LARGE")

    # 6. Corrupted & disguised image files
    def test_renamed_text_file_as_jpg_rejected(self) -> None:
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b"not a real jpeg"), "fake.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error_code"], "INVALID_IMAGE_CONTENT")
        self._assert_no_leftover_uploads()

    def test_corrupted_truncated_png_rejected(self) -> None:
        # Real PNG magic header followed by corrupted bytes
        corrupt_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDRgarbage"
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(corrupt_png), "broken.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error_code"], "CORRUPTED_IMAGE")
        self._assert_no_leftover_uploads()

    def test_empty_png_file_rejected(self) -> None:
        response = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b""), "empty.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error_code"], "CORRUPTED_IMAGE")
        self._assert_no_leftover_uploads()

    # 7. Invalid API requests
    def test_get_on_analyze_returns_405_json(self) -> None:
        response = self.client.get("/api/analyze")
        self.assertEqual(response.status_code, 405)
        self.assertEqual(response.get_json()["error_code"], "METHOD_NOT_ALLOWED")

    def test_unknown_api_endpoint_returns_404_json(self) -> None:
        response = self.client.get("/api/does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error_code"], "NOT_FOUND")

    def test_non_multipart_post_returns_400_json(self) -> None:
        response = self.client.post(
            "/api/analyze",
            json={"image": "not-multipart"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error_code"], "INVALID_REQUEST")

    # 8. Prediction failure handling & cleanup guarantee
    def test_prediction_failure_returns_500_and_cleans_temp_file(self) -> None:
        with patch.object(
            self.service,
            "predict",
            side_effect=PredictionError("Image analysis failed while running the model."),
        ):
            response = self.client.post(
                "/api/analyze",
                data={"image": (io.BytesIO(_make_valid_image_bytes("PNG")), "sample.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 500)
        data = response.get_json()
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["error_code"], "PREDICTION_FAILED")
        self._assert_no_leftover_uploads()

    # 9. Test-only contract check (verifies route passes through real model output format cleanly)
    def test_success_contract_passthrough_with_mocked_service(self) -> None:
        mock_payload = self.service.format_prediction_response(
            predicted_class="potentially_manipulated",
            confidence=0.945,
        )
        with patch.object(self.service, "predict", return_value=mock_payload):
            response = self.client.post(
                "/api/analyze",
                data={"image": (io.BytesIO(_make_valid_image_bytes("PNG")), "sample.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["predicted_class"], "potentially_manipulated")
        self.assertEqual(data["confidence"], 0.945)
        self.assertIn("model_name", data)
        self.assertIn("model_version", data)
        self.assertIn("disclaimer", data)
        self._assert_no_leftover_uploads()


if __name__ == "__main__":
    unittest.main()
