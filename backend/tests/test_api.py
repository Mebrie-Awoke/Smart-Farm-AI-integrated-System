"""FastAPI smoke tests for stable API contracts."""
import asyncio
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import app as smartfarm

class FakePredictionModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, features):
        return [self.prediction]


class FakePredictionCollection:
    def __init__(self, fail=False):
        self.documents = []
        self.fail = fail

    async def insert_one(self, document):
        if self.fail:
            raise RuntimeError("simulated MongoDB outage")
        self.documents.append(document)


class SmartFarmApiTests(unittest.TestCase):
    def setUp(self):
        models = {
            "fertilizer": None, "yield": None, "crop_recommendation": None,
            "soil_encoder": None, "crop_encoder": None, "recommendation_encoder": None,
            "disease_model": None, "disease_classes": {}, "disease_info": {},
            "disease_preprocessing": "rescale_0_1",
        }
        self.models = models
        self.patcher = patch.object(smartfarm, "load_model_registry", return_value=(models, {}))
        self.patcher.start()
        self.context = TestClient(smartfarm.app)
        self.client = self.context.__enter__()

    def tearDown(self):
        self.context.__exit__(None, None, None)
        self.patcher.stop()

    def test_health_reports_model_and_database_status(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertIn("database", response.json())

    def test_missing_model_returns_unavailable_error(self):
        response = self.client.post("/api/predict/yield", json={
            "rainfall": 100, "soil_quality": 5, "farm_size": 2,
            "sunlight": 8, "fertilizer_amount": 50
        })
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "MODEL_UNAVAILABLE")

    def test_invalid_payload_is_rejected(self):
        self.models["crop_recommendation"] = object()
        self.models["recommendation_encoder"] = object()
        response = self.client.post("/api/predict/recommend-crop", json={"N": 10})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_yield_prediction_persists_inputs_result_and_utc_timestamp(self):
        self.models["yield"] = FakePredictionModel(12.3456)
        collection = FakePredictionCollection()
        self.client.app.state.prediction_collection = collection

        response = self.client.post("/api/predict/yield", json={
            "rainfall": 100, "soil_quality": 5, "farm_size": 2,
            "sunlight": 8, "fertilizer_amount": 50
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": 12.35})
        self.assertEqual(len(collection.documents), 1)
        saved = collection.documents[0]
        self.assertEqual(saved["type"], "yield")
        self.assertEqual(saved["inputs"]["farm_size"], 2)
        self.assertEqual(saved["result"], {"prediction": 12.35})
        self.assertIsNotNone(saved["created_at"].tzinfo)

    def test_prediction_succeeds_if_history_database_write_fails(self):
        self.models["yield"] = FakePredictionModel(7.5)
        self.client.app.state.prediction_collection = FakePredictionCollection(fail=True)

        response = self.client.post("/api/predict/yield", json={
            "rainfall": 100, "soil_quality": 5, "farm_size": 2,
            "sunlight": 8, "fertilizer_amount": 50
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": 7.5})

    def test_disease_history_does_not_store_uploaded_image(self):
        self.models["disease_model"] = object()
        collection = FakePredictionCollection()
        self.client.app.state.prediction_collection = collection
        prediction = {
            "prediction": "Healthy", "confidence": 98.2,
            "advice": "No disease detected.", "impact": "No impact.",
            "message": "Prediction generated", "requires_expert_review": True,
        }
        with patch.object(smartfarm, "predict_leaf_disease", return_value=prediction):
            response = self.client.post(
                "/api/predict/disease",
                files={"image": ("leaf.png", b"image-bytes", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(collection.documents), 1)
        saved = collection.documents[0]
        self.assertEqual(saved["inputs"], {"image_submitted": True})
        self.assertNotIn("image", saved["inputs"])
        self.assertNotIn("filename", saved["inputs"])
        self.assertNotIn("image-bytes", str(saved))

    def test_history_endpoint_rejects_missing_key(self):
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["code"], "UNAUTHORIZED")

    def test_malformed_json_is_rejected_as_client_error(self):
        self.models["yield"] = FakePredictionModel(1.0)
        response = self.client.post(
            "/api/predict/yield",
            content="{not-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_chat_endpoint_responds(self):
        response = self.client.post("/api/chat", json={"message": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Smart Farm Assistant", response.json()["response"])

    def test_crop_guide_requires_query(self):
        response = self.client.get("/api/guide")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

if __name__ == "__main__":
    unittest.main()
