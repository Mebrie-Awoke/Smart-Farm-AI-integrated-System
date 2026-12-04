import io
import unittest

import numpy as np
from flask import Flask
from PIL import Image

from routes.disease import disease_bp


class FakeModel:
    def predict(self, batch, verbose=0):
        self.last_shape = batch.shape
        return np.asarray([[0.05, 0.95]], dtype=float)


def image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), (20, 130, 30)).save(stream, format="PNG")
    return stream.getvalue()


class DiseaseRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config.update(
            DISEASE_MODEL=FakeModel(),
            DISEASE_CLASSES={"Healthy": 0, "Leaf blight": 1},
            DISEASE_INFO={"Leaf blight": {"advice": "Seek expert advice.", "impact": "May damage leaves."}},
            DISEASE_PREPROCESSING="rescale_0_1",
        )
        self.app.register_blueprint(disease_bp)
        self.client = self.app.test_client()

    def test_predict_endpoint_returns_model_result(self):
        response = self.client.post(
            "/api/predict/disease",
            data={"image": (io.BytesIO(image_bytes()), "leaf.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prediction"], "Leaf blight")

    def test_predict_endpoint_rejects_invalid_image(self):
        response = self.client.post(
            "/api/predict/disease",
            data={"image": (io.BytesIO(b"not an image"), "leaf.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["code"], "INVALID_IMAGE")

    def test_predict_endpoint_reports_missing_model(self):
        self.app.config["DISEASE_MODEL"] = None
        response = self.client.post("/api/predict/disease")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["code"], "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
