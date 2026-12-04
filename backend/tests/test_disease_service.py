import io
import unittest

import numpy as np
from PIL import Image

from services.disease_service import (
    DiseaseModelUnavailable,
    ImageValidationError,
    predict_leaf_disease,
)


class FakeUpload:
    filename = "leaf.png"

    def __init__(self, content):
        self._stream = io.BytesIO(content)

    def read(self, size=-1):
        return self._stream.read(size)


class FakeModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray([probabilities], dtype=float)

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 224, 224, 3)
        return self.probabilities


def make_image():
    stream = io.BytesIO()
    Image.new("RGB", (128, 128), (30, 150, 40)).save(stream, format="PNG")
    return stream.getvalue()


class DiseaseServiceTests(unittest.TestCase):
    def setUp(self):
        self.classes = {"Healthy leaf": 0, "Leaf blight": 1}
        self.info = {
            "Healthy leaf": {"advice": "Continue monitoring.", "impact": "No visible issue."},
            "Leaf blight": {"advice": "Seek local advice.", "impact": "May affect crop health."},
        }

    def test_returns_high_confidence_prediction(self):
        result = predict_leaf_disease(
            FakeUpload(make_image()),
            FakeModel([0.1, 0.9]),
            self.classes,
            self.info,
        )
        self.assertEqual(result["prediction"], "Leaf blight")
        self.assertEqual(result["confidence"], 90.0)

    def test_low_confidence_is_uncertain(self):
        result = predict_leaf_disease(
            FakeUpload(make_image()),
            FakeModel([0.51, 0.49]),
            self.classes,
            self.info,
            minimum_confidence=0.60,
        )
        self.assertEqual(result["prediction"], "Uncertain")
        self.assertTrue(result["requires_expert_review"])

    def test_rejects_invalid_image(self):
        with self.assertRaises(ImageValidationError):
            predict_leaf_disease(
                FakeUpload(b"not an image"),
                FakeModel([0.1, 0.9]),
                self.classes,
                self.info,
            )

    def test_rejects_oversized_image(self):
        oversized = FakeUpload(b"x" * (8 * 1024 * 1024 + 1))
        with self.assertRaises(ImageValidationError):
            predict_leaf_disease(oversized, FakeModel([0.1, 0.9]), self.classes, self.info)

    def test_rejects_model_class_count_mismatch(self):
        with self.assertRaises(DiseaseModelUnavailable):
            predict_leaf_disease(
                FakeUpload(make_image()),
                FakeModel([1.0]),
                self.classes,
                self.info,
            )

    def test_rejects_invalid_confidence_threshold(self):
        with self.assertRaises(ValueError):
            predict_leaf_disease(
                FakeUpload(make_image()),
                FakeModel([0.1, 0.9]),
                self.classes,
                self.info,
                minimum_confidence=1.5,
            )

    def test_rejects_missing_model(self):
        with self.assertRaises(DiseaseModelUnavailable):
            predict_leaf_disease(FakeUpload(make_image()), None, self.classes, self.info)


if __name__ == "__main__":
    unittest.main()
