"""Real ResNet18 inference service for the Stage 4 checkpoint."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)
DEFAULT_DISCLAIMER = (
    "This is an AI prediction, not proof of authenticity. Results may be wrong "
    "and are not legal or forensic certification."
)
CLASS_LABELS = ("genuine", "potentially_manipulated")
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "deepfake_model.pth"


class ModelNotAvailableError(Exception):
    error_code = "MODEL_NOT_AVAILABLE"

    def __init__(self, message: str = "The trained image detection model is not available."):
        super().__init__(message)
        self.message = message


class PredictionError(Exception):
    error_code = "PREDICTION_FAILED"

    def __init__(self, message: str = "Image analysis failed."):
        super().__init__(message)
        self.message = message


class PredictionService:
    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        model_name: str = "ImageDeepfakeClassifier",
        model_version: str = "1.0",
        input_size: Tuple[int, int] = (224, 224),
    ) -> None:
        self.model_path = Path(model_path or os.getenv("MODEL_PATH") or DEFAULT_MODEL_PATH)
        self.model_name = model_name
        self.model_version = model_version
        self.input_size = input_size
        self._model: Any = None
        self._torch: Any = None
        self._device: Any = None
        self._load_error: Optional[str] = None
        self._idx_to_class = {0: "genuine", 1: "potentially_manipulated"}
        self._mean = (0.485, 0.456, 0.406)
        self._std = (0.229, 0.224, 0.225)

    @property
    def is_model_file_present(self) -> bool:
        return self.model_path.is_file() and self.model_path.stat().st_size > 0

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_available": self.is_model_loaded,
            "model_file_present": self.is_model_file_present,
            "model_name": self.model_name if self.is_model_loaded else None,
            "model_version": self.model_version if self.is_model_loaded else None,
            "supported_categories": list(CLASS_LABELS),
            "load_error": self._load_error,
        }

    def load_model(self) -> None:
        if not self.is_model_file_present:
            self._model = None
            self._load_error = f"Model weights file not found: {self.model_path}"
            logger.error(self._load_error)
            return
        try:
            import torch
            import torch.nn as nn
            from torchvision import models

            self._torch = torch
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Stage 4 checkpoint contains metadata and model_state_dict.
            try:
                checkpoint = torch.load(self.model_path, map_location=self._device, weights_only=True)
            except TypeError:
                checkpoint = torch.load(self.model_path, map_location=self._device)
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError("Checkpoint does not contain model_state_dict.")

            metadata = checkpoint
            self.model_name = str(metadata.get("model_name", self.model_name))
            self.model_version = str(metadata.get("model_version", self.model_version))
            size = metadata.get("input_size", [224, 224])
            self.input_size = (int(size[0]), int(size[1]))
            norm = metadata.get("normalization", {})
            self._mean = tuple(norm.get("mean", self._mean))
            self._std = tuple(norm.get("std", self._std))
            idx_map = metadata.get("idx_to_class", {"0": "genuine", "1": "potentially_manipulated"})
            self._idx_to_class = {int(k): str(v) for k, v in idx_map.items()}

            model = models.resnet18(weights=None)
            model.fc = nn.Sequential(nn.Dropout(p=float(metadata.get("dropout", 0.3))), nn.Linear(512, 2))
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.to(self._device)
            model.eval()
            self._model = model
            self._load_error = None
            logger.info("Loaded %s on %s", self.model_path.name, self._device)
        except Exception as exc:
            self._model = None
            self._load_error = f"Could not load trained model: {exc}"
            logger.exception(self._load_error)

    def preprocess_image(self, image_path: Path):
        if not self.is_model_loaded:
            raise ModelNotAvailableError(self._load_error or "The trained model is not loaded.")
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB").resize(self.input_size, Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - np.asarray(self._mean, dtype=np.float32)) / np.asarray(self._std, dtype=np.float32)
            tensor = self._torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)
            return tensor.to(self._device)
        except Exception as exc:
            logger.exception("Image preprocessing failed")
            raise PredictionError("Unable to preprocess the uploaded image.") from exc

    def format_prediction_response(self, predicted_class: str, confidence: float) -> Dict[str, Any]:
        return {
            "status": "success",
            "predicted_class": predicted_class,
            "confidence": round(float(confidence), 4),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "disclaimer": DEFAULT_DISCLAIMER,
        }

    def predict(self, image_path: Path) -> Dict[str, Any]:
        if not self.is_model_loaded:
            raise ModelNotAvailableError(self._load_error or "The trained model is not loaded.")
        try:
            tensor = self.preprocess_image(Path(image_path))
            with self._torch.inference_mode():
                probabilities = self._torch.softmax(self._model(tensor), dim=1)[0]
                index = int(self._torch.argmax(probabilities).item())
                confidence = float(probabilities[index].item())
            label = self._idx_to_class.get(index)
            if label not in CLASS_LABELS:
                raise ValueError(f"Unexpected class label at index {index}: {label}")
            return self.format_prediction_response(label, confidence)
        except (ModelNotAvailableError, PredictionError):
            raise
        except Exception as exc:
            logger.exception("Model inference failed for %s", Path(image_path).name)
            raise PredictionError("Image analysis failed while running the model.") from exc
