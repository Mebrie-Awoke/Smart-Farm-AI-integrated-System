"""Validated plant-leaf image inference.

The committed model was trained with 0..1 image scaling. Newly trained models
record their preprocessing mode in disease_model_metadata.json so training and
inference stay consistent.
"""
from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MIN_IMAGE_DIMENSION = 32
MAX_IMAGE_DIMENSION = 4096
IMAGE_SIZE = (224, 224)


class ImageValidationError(ValueError):
    """Raised when an uploaded image is missing, invalid, or too large."""


class DiseaseModelUnavailable(RuntimeError):
    """Raised when the disease model is not ready for inference."""


def _read_leaf_image(
    uploaded_file: Any,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    if uploaded_file is None or not getattr(uploaded_file, "filename", ""):
        raise ImageValidationError("Please select a plant-leaf image.")

    if max_image_bytes < 1:
        raise ValueError("max_image_bytes must be at least 1 byte.")

    raw = uploaded_file.read(max_image_bytes + 1)
    if not raw:
        raise ImageValidationError("The uploaded image is empty.")
    if len(raw) > max_image_bytes:
        limit_mb = max_image_bytes / (1024 * 1024)
        limit_label = f"{limit_mb:g} MB" if limit_mb >= 1 else f"{max_image_bytes} bytes"
        raise ImageValidationError(f"Image is too large. Maximum upload size is {limit_label}.")

    try:
        with Image.open(BytesIO(raw)) as source:
            source.verify()
        with Image.open(BytesIO(raw)) as source:
            width, height = source.size
            if min(width, height) < MIN_IMAGE_DIMENSION:
                raise ImageValidationError("Image dimensions must be at least 32 × 32 pixels.")
            if max(width, height) > MAX_IMAGE_DIMENSION:
                raise ImageValidationError("Image dimensions cannot exceed 4096 pixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize(image_size, Image.Resampling.BILINEAR)
            return np.array(image, dtype=np.float32, copy=True)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("The uploaded file is not a valid image.") from exc


def _model_image_size(model: Any) -> tuple[int, int]:
    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, (tuple, list)) and len(input_shape) == 4:
        height, width = input_shape[1:3]
        if isinstance(height, int) and height > 0 and isinstance(width, int) and width > 0:
            return width, height
    return IMAGE_SIZE


def predict_leaf_disease(
    uploaded_file: Any,
    model: Any,
    class_indices: dict[str, int],
    disease_info: dict[str, dict[str, str]],
    preprocessing: str = "rescale_0_1",
    minimum_confidence: float = 0.50,
    max_image_bytes: int = MAX_IMAGE_BYTES,
) -> dict[str, Any]:
    """Run one image through the trained classifier and return safe guidance."""
    if not 0.0 <= minimum_confidence <= 1.0:
        raise ValueError("minimum_confidence must be between 0 and 1.")
    if model is None or not class_indices:
        raise DiseaseModelUnavailable("Plant disease detection model is not available.")

    image = _read_leaf_image(
        uploaded_file,
        max_image_bytes=max_image_bytes,
        image_size=_model_image_size(model),
    )
    batch = np.expand_dims(image, axis=0)

    if preprocessing == "mobilenet_v2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        batch = preprocess_input(batch)
    elif preprocessing == "rescale_0_1":
        batch = batch / 255.0
    else:
        raise DiseaseModelUnavailable(
            f"Unsupported model preprocessing configuration: {preprocessing}"
        )

    probabilities = np.asarray(model.predict(batch, verbose=0), dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise DiseaseModelUnavailable("The disease model returned an unexpected output shape.")
    if probabilities.shape[1] != len(class_indices):
        raise DiseaseModelUnavailable(
            "The disease model output does not match the configured disease classes."
        )
    if not np.isfinite(probabilities).all():
        raise DiseaseModelUnavailable("The disease model returned invalid prediction values.")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise DiseaseModelUnavailable("The disease model returned values outside the probability range.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3):
        raise DiseaseModelUnavailable("The disease model output is not a valid probability distribution.")

    class_names = {int(index): name for name, index in class_indices.items()}
    predicted_index = int(np.argmax(probabilities[0]))
    predicted_name = class_names.get(predicted_index)
    if predicted_name is None:
        raise DiseaseModelUnavailable("The predicted class is missing from the class mapping.")

    confidence = float(np.clip(probabilities[0][predicted_index], 0.0, 1.0))
    is_confident = confidence >= minimum_confidence
    info = disease_info.get(predicted_name, {})

    if not is_confident:
        return {
            "prediction": "Uncertain",
            "predicted_class": predicted_name,
            "confidence": round(confidence * 100, 2),
            "advice": "The model is not confident enough to identify this image. Try a clear, well-lit photo of one leaf and consult a local agricultural extension expert.",
            "impact": "No reliable disease conclusion can be made from this prediction.",
            "message": "Low-confidence model prediction",
            "requires_expert_review": True,
        }

    return {
        "prediction": predicted_name,
        "confidence": round(confidence * 100, 2),
        "advice": info.get(
            "advice",
            "Consult a local agricultural extension expert to confirm the diagnosis and choose an appropriate treatment.",
        ),
        "impact": info.get("impact", "Disease impact information is not available."),
        "message": "Prediction generated by the trained CNN model",
        "requires_expert_review": True,
    }
