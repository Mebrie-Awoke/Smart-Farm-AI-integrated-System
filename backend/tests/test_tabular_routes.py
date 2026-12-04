import unittest

import numpy as np
from flask import Flask

from routes.tabular import tabular_bp


class FakeModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, features):
        return np.asarray([self.prediction])


class FakeEncoder:
    def transform(self, values):
        return np.asarray([0])

    def inverse_transform(self, values):
        return np.asarray(["Maize"])


class TabularRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config.update(
            FERTILIZER_MODEL=FakeModel("NPK"),
            SOIL_ENCODER=FakeEncoder(),
            CROP_ENCODER=FakeEncoder(),
            YIELD_MODEL=FakeModel(4.25),
            CROP_RECOMMENDATION_MODEL=FakeModel(0),
            RECOMMENDATION_ENCODER=FakeEncoder(),
        )
        self.app.register_blueprint(tabular_bp)
        self.client = self.app.test_client()

    def test_yield_endpoint_returns_numeric_prediction(self):
        response = self.client.post(
            "/api/predict/yield",
            json={
                "rainfall": 200,
                "soil_quality": 7,
                "farm_size": 2,
                "sunlight": 8,
                "fertilizer_amount": 50,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prediction"], 4.25)

    def test_crop_recommendation_endpoint_decodes_class(self):
        response = self.client.post(
            "/api/predict/recommend-crop",
            json={"N": 90, "P": 40, "K": 40, "ph": 6.5, "moisture": 70,
                  "temperature": 22, "humidity": 80, "rainfall": 150},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prediction"], "Maize")

    def test_fertilizer_endpoint_uses_encoders(self):
        response = self.client.post(
            "/api/predict/fertilizer",
            json={"temperature": 25, "humidity": 70, "moisture": 60,
                  "soil_type": "Loamy", "crop_type": "Wheat",
                  "nitrogen": 90, "potassium": 40, "phosphorous": 35},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prediction"], "NPK")

    def test_rejects_non_finite_numeric_input(self):
        response = self.client.post(
            "/api/predict/yield",
            json={"rainfall": float("nan"), "soil_quality": 7, "farm_size": 2,
                  "sunlight": 8, "fertilizer_amount": 50},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["code"], "INVALID_INPUT")

    def test_reports_missing_model(self):
        self.app.config["YIELD_MODEL"] = None
        response = self.client.post("/api/predict/yield", json={})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["code"], "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
