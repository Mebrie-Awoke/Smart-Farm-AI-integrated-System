"""FastAPI smoke tests for stable API contracts."""
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import app as smartfarm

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
