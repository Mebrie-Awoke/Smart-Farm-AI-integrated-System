"""Unit tests for validated plant-leaf inference without loading TensorFlow."""
import io
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from services.disease_service import (
    ImageValidationError,
    _read_leaf_image,
    predict_leaf_disease,
)


def png_upload(width=64, height=64):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 180, 80)).save(buffer, format="PNG")
    return SimpleNamespace(filename="leaf.png", read=io.BytesIO(buffer.getvalue()).read)


class FakeDiseaseModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.seen_batch = None

    def predict(self, batch, verbose=0):
        self.seen_batch = batch
        return np.asarray([self.probabilities], dtype=np.float32)


class DiseaseServiceTests(unittest.TestCase):
    def test_image_is_resized_and_converted_to_float_array(self):
        image = _read_leaf_image(png_upload())
        self.assertEqual(image.shape, (224, 224, 3))
        self.assertEqual(image.dtype, np.float32)

    def test_configured_upload_limit_is_enforced(self):
        upload = png_upload()
        with self.assertRaisesRegex(ImageValidationError, "Maximum upload size is 10 bytes"):
            _read_leaf_image(upload, max_image_bytes=10)

    def test_invalid_image_is_rejected(self):
        upload = SimpleNamespace(filename="leaf.png", read=io.BytesIO(b"not-an-image").read)
        with self.assertRaises(ImageValidationError):
            _read_leaf_image(upload)

    def test_prediction_uses_existing_rescale_preprocessing(self):
        model = FakeDiseaseModel([0.95, 0.05])
        result = predict_leaf_disease(
            png_upload(),
            model,
            {"Healthy": 0, "Blight": 1},
            {"Healthy": {"advice": "Keep monitoring."}},
            preprocessing="rescale_0_1",
        )
        self.assertEqual(result["prediction"], "Healthy")
        self.assertAlmostEqual(float(model.seen_batch.max()), 180 / 255, places=4)
        self.assertEqual(result["advice"], "Keep monitoring.")

    def test_prediction_resizes_to_model_input_shape(self):
        model = FakeDiseaseModel([0.95, 0.05])
        model.input_shape = (None, 96, 96, 3)

        predict_leaf_disease(
            png_upload(),
            model,
            {"Healthy": 0, "Blight": 1},
            {},
        )

        self.assertEqual(model.seen_batch.shape, (1, 96, 96, 3))

    def test_low_confidence_prediction_is_reported_as_uncertain(self):
        model = FakeDiseaseModel([0.52, 0.48])
        result = predict_leaf_disease(
            png_upload(),
            model,
            {"Healthy": 0, "Blight": 1},
            {},
            minimum_confidence=0.60,
        )
        self.assertEqual(result["prediction"], "Uncertain")
        self.assertTrue(result["requires_expert_review"])


if __name__ == "__main__":
    unittest.main()
