"""
app.py — Flask Application Factory & Local Development Entry Point

Serves:
- REST API endpoints under /api/* (POST /api/analyze, GET /api/health)
- Existing frontend static files from ../frontend/ on the same origin so running
  `python backend/app.py` connects the UI and API immediately without extra setup.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

# Ensure `backend/` is importable whether invoked as `python app.py` or `python backend/app.py`
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from routes.analysis import analysis_bp  # noqa: E402
from services.image_validator import MAX_FILE_SIZE_BYTES  # noqa: E402
from services.prediction_service import PredictionService  # noqa: E402

FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
DEFAULT_UPLOAD_DIR = BACKEND_DIR / "uploads"

# Allow small multipart boundary overhead so an exact 5 MB image is checked precisely
# by image_validator.py while oversized bodies are still cut off early by Flask.
MULTIPART_OVERHEAD_BUFFER_BYTES = 128 * 1024


def create_app(
    prediction_service: Optional[PredictionService] = None,
    upload_folder: Optional[Path | str] = None,
) -> Flask:
    """Create and configure the Flask application instance."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = Flask(
        __name__,
        static_folder=None,
    )

    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES + MULTIPART_OVERHEAD_BUFFER_BYTES
    app.config["UPLOAD_FOLDER"] = str(Path(upload_folder or DEFAULT_UPLOAD_DIR))
    app.config["JSON_SORT_KEYS"] = False

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    # Enable CORS on API routes only so local frontend dev servers (e.g., Live Server) can connect
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Attach modular prediction service and attempt startup load (gracefully stays unavailable if no weights)
    service = prediction_service or PredictionService()
    if prediction_service is None:
        service.load_model()
    app.extensions["prediction_service"] = service

    # Register API blueprint (/api/health, /api/analyze)
    app.register_blueprint(analysis_bp)

    # Serve existing frontend pages and asset folders explicitly so no catch-all
    # route shadows HTTP method checks (405) or unknown endpoints (404) under /api/*.
    @app.route("/", methods=["GET"])
    @app.route("/index.html", methods=["GET"])
    def serve_index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.route("/about", methods=["GET"])
    @app.route("/about.html", methods=["GET"])
    def serve_about():
        return send_from_directory(FRONTEND_DIR, "about.html")

    @app.route("/css/<path:filename>", methods=["GET"])
    def serve_css(filename: str):
        return send_from_directory(FRONTEND_DIR / "css", filename)

    @app.route("/js/<path:filename>", methods=["GET"])
    def serve_js(filename: str):
        return send_from_directory(FRONTEND_DIR / "js", filename)

    @app.route("/assets/<path:filename>", methods=["GET"])
    def serve_assets(filename: str):
        return send_from_directory(FRONTEND_DIR / "assets", filename)

    # Structured JSON error handlers (never expose stack traces or server paths)
    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error_code": "FILE_TOO_LARGE",
                    "message": "This image exceeds the maximum allowed size of 5 MB.",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(err):
        from flask import request  # noqa: PLC0415

        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "error_code": "NOT_FOUND",
                        "message": "The requested API endpoint does not exist.",
                    }
                ),
                404,
            )
        return err

    @app.errorhandler(405)
    def handle_method_not_allowed(err):
        from flask import request  # noqa: PLC0415

        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "error_code": "METHOD_NOT_ALLOWED",
                        "message": "HTTP method not allowed for this API endpoint.",
                    }
                ),
                405,
            )
        return err

    @app.errorhandler(500)
    def handle_internal_error(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error_code": "INTERNAL_SERVER_ERROR",
                    "message": "An internal server error occurred.",
                }
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
