"""FastAPI smoke tests for stable API contracts."""
import asyncio
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
import app as smartfarm

class FakePredictionModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.features = None

    def predict(self, features):
        self.features = features
        return [self.prediction]


class FakeRecommendationEncoder:
    def inverse_transform(self, values):
        return ["rice"]


class FakeMongoCollection:
    def __init__(self):
        self.indexes = []

    async def create_index(self, field):
        self.indexes.append(field)
        return field


class FakeMongoDatabase:
    def __init__(self, collection):
        self.collection = collection

    def __getitem__(self, name):
        return self.collection


class FakeMongoAdmin:
    def __init__(self, error=None):
        self.error = error

    async def command(self, command):
        if self.error:
            raise self.error
        return {"ok": 1}


class FakeMongoClient:
    def __init__(self, collection, error=None):
        self.admin = FakeMongoAdmin(error)
        self.collection = collection
        self.closed = False

    def __getitem__(self, name):
        return FakeMongoDatabase(self.collection)

    def close(self):
        self.closed = True


class FakeHistoryCursor:
    def __init__(self, documents, error=None):
        self.documents = documents
        self.error = error
        self.maximum = 50

    def sort(self, field, direction):
        return self

    def limit(self, maximum):
        self.maximum = maximum
        return self

    async def to_list(self, length):
        if self.error:
            raise self.error
        return self.documents[:min(length, self.maximum)]


class FakeHistoryCollection:
    def __init__(self, documents=None, error=None):
        self.cursor = FakeHistoryCursor(documents or [], error)

    def find(self, query, projection):
        return self.cursor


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
            "fertilizer": None, "crop_recommendation": None,
            "soil_encoder": None, "crop_encoder": None, "recommendation_encoder": None,
            "disease_model": None, "disease_classes": {}, "disease_info": {},
            "disease_preprocessing": "rescale_0_1",
        }
        self.models = models
        self.patcher = patch.object(smartfarm, "load_model_registry", return_value=(models, {}))
        self.patcher.start()
        self.mongo_env_patcher = patch.dict("os.environ", {"MONGODB_URI": ""})
        self.mongo_env_patcher.start()
        self.context = TestClient(smartfarm.app)
        self.client = self.context.__enter__()

    def tearDown(self):
        self.context.__exit__(None, None, None)
        self.mongo_env_patcher.stop()
        self.patcher.stop()

    def test_mongodb_startup_connects_and_creates_history_index(self):
        collection = FakeMongoCollection()
        client = FakeMongoClient(collection)
        with patch.dict("os.environ", {"MONGODB_URI": "mongodb://localhost:27017/test"}):
            with patch.object(smartfarm, "AsyncIOMotorClient", return_value=client):
                async def start():
                    async with smartfarm.lifespan(smartfarm.app):
                        return smartfarm.app.state.database_status
                status = asyncio.run(start())

        self.assertTrue(status["connected"])
        self.assertIsNone(status["error"])
        self.assertEqual(collection.indexes, ["created_at"])
        self.assertTrue(client.closed)

    def test_mongodb_startup_failure_degrades_without_crashing(self):
        collection = FakeMongoCollection()
        client = FakeMongoClient(collection, error=RuntimeError("connection failed"))
        with patch.dict("os.environ", {"MONGODB_URI": "mongodb://localhost:27017/test"}):
            with patch.object(smartfarm, "AsyncIOMotorClient", return_value=client):
                async def start():
                    async with smartfarm.lifespan(smartfarm.app):
                        return smartfarm.app.state.database_status
                status = asyncio.run(start())

        self.assertFalse(status["connected"])
        self.assertEqual(status["error"], "RuntimeError")
        self.assertTrue(client.closed)

    def test_health_reports_model_and_database_status(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertIn("database", response.json())

    def test_yield_prediction_route_is_removed(self):
        response = self.client.post("/api/predict/yield", json={})
        self.assertEqual(response.status_code, 404)

    def test_missing_crop_model_returns_unavailable_error(self):
        response = self.client.post("/api/predict/recommend-crop", json={})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "MODEL_UNAVAILABLE")

    def test_invalid_payload_is_rejected(self):
        self.models["crop_recommendation"] = object()
        self.models["recommendation_encoder"] = object()
        response = self.client.post("/api/predict/recommend-crop", json={"N": 10})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_crop_recommendation_uses_dataset_feature_schema(self):
        model = FakePredictionModel(0)
        self.models["crop_recommendation"] = model
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()

        response = self.client.post("/api/predict/recommend-crop", json={
            "N": 90, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "ph": 6.5, "rainfall": 202.9,
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"], "rice")
        self.assertEqual(model.features, [[90, 42, 43, 6.5, 20.8, 82, 202.9]])

        missing_ph = self.client.post("/api/predict/recommend-crop", json={
            "N": 90, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "rainfall": 202.9,
        })
        self.assertEqual(missing_ph.status_code, 400)

    def test_crop_prediction_includes_groq_explanation_without_changing_prediction(self):
        self.models["crop_recommendation"] = FakePredictionModel(0)
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        with patch.object(
            smartfarm, "generate_prediction_explanation",
            new=AsyncMock(return_value="Why the model returned this result:\nThe submitted field values were evaluated."),
        ) as explain:
            response = self.client.post("/api/predict/recommend-crop", json={
                "N": 90, "P": 42, "K": 43, "temperature": 20.8,
                "humidity": 82, "ph": 6.5, "rainfall": 202.9,
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"], "rice")
        self.assertEqual(response.json()["explanation_status"], "generated")
        self.assertIn("submitted field values", response.json()["ai_explanation"])
        explain.assert_awaited_once()
        self.assertEqual(explain.await_args.args[0], "crop")
        self.assertEqual(explain.await_args.args[1]["prediction"], "rice")
        self.assertEqual(explain.await_args.args[2]["N"], 90)

    def test_crop_prediction_survives_groq_explanation_failure(self):
        from services.chat_service import GroqServiceError
        self.models["crop_recommendation"] = FakePredictionModel(0)
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        with patch.object(
            smartfarm, "generate_prediction_explanation",
            new=AsyncMock(side_effect=GroqServiceError("Groq unavailable")),
        ):
            response = self.client.post("/api/predict/recommend-crop", json={
                "N": 90, "P": 42, "K": 43, "temperature": 20.8,
                "humidity": 82, "ph": 6.5, "rainfall": 202.9,
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"], "rice")
        self.assertEqual(response.json()["explanation_status"], "unavailable")
        self.assertIsNone(response.json()["ai_explanation"])

    def test_crop_prediction_persists_inputs_result_and_utc_timestamp(self):
        model = FakePredictionModel(0)
        self.models["crop_recommendation"] = model
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        collection = FakePredictionCollection()
        self.client.app.state.prediction_collection = collection
        response = self.client.post("/api/predict/recommend-crop", json={
            "N": 90, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "ph": 6.5, "rainfall": 202.9,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": "rice"})
        self.assertEqual(len(collection.documents), 1)
        saved = collection.documents[0]
        self.assertEqual(saved["type"], "recommend-crop")
        self.assertEqual(saved["inputs"]["N"], 90)
        self.assertEqual(saved["result"], {"prediction": "rice"})
        self.assertIsNotNone(saved["created_at"].tzinfo)

    def test_crop_prediction_succeeds_if_history_database_write_fails(self):
        self.models["crop_recommendation"] = FakePredictionModel(0)
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        self.client.app.state.prediction_collection = FakePredictionCollection(fail=True)
        response = self.client.post("/api/predict/recommend-crop", json={
            "N": 90, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "ph": 6.5, "rainfall": 202.9,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"prediction": "rice"})

    def test_crop_recommendation_rejects_out_of_range_inputs(self):
        self.models["crop_recommendation"] = FakePredictionModel(0)
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        response = self.client.post("/api/predict/recommend-crop", json={
            "N": 90, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "ph": 16, "rainfall": 202.9,
        })
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_crop_recommendation_rejects_boolean_numeric_inputs(self):
        self.models["crop_recommendation"] = FakePredictionModel(0)
        self.models["recommendation_encoder"] = FakeRecommendationEncoder()
        response = self.client.post("/api/predict/recommend-crop", json={
            "N": True, "P": 42, "K": 43, "temperature": 20.8,
            "humidity": 82, "ph": 6.5, "rainfall": 202.9,
        })
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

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

    def test_disease_upload_limit_is_checked_before_inference(self):
        self.models["disease_model"] = object()
        with patch.dict("os.environ", {"MAX_UPLOAD_SIZE_MB": "0.00001"}):
            response = self.client.post(
                "/api/predict/disease",
                files={"image": ("leaf.png", b"0123456789abcdef", "image/png")},
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["code"], "IMAGE_TOO_LARGE")

    def test_history_endpoint_returns_recent_items_for_valid_key(self):
        created_at = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
        self.client.app.state.prediction_collection = FakeHistoryCollection([
            {"type": "recommend-crop", "created_at": created_at, "result": {"prediction": "rice"}}
        ])
        with patch.dict("os.environ", {"HISTORY_API_KEY": "test-secret"}):
            response = self.client.get(
                "/api/history?limit=5",
                headers={"X-History-Key": "test-secret"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        self.assertEqual(response.json()["items"][0]["type"], "recommend-crop")
        self.assertEqual(response.json()["items"][0]["created_at"], created_at.isoformat())

    def test_history_database_read_failure_returns_503(self):
        self.client.app.state.prediction_collection = FakeHistoryCollection(error=RuntimeError("database offline"))
        with patch.dict("os.environ", {"HISTORY_API_KEY": "test-secret"}):
            response = self.client.get(
                "/api/history",
                headers={"X-History-Key": "test-secret"},
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "DATABASE_UNAVAILABLE")

    def test_history_endpoint_rejects_missing_key(self):
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["code"], "UNAUTHORIZED")

    def test_malformed_json_is_rejected_as_client_error(self):
        self.models["crop_recommendation"] = object()
        self.models["recommendation_encoder"] = object()
        response = self.client.post(
            "/api/predict/recommend-crop",
            content="{not-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_chat_endpoint_uses_groq_and_preserves_response_contract(self):
        with patch.object(smartfarm, "generate_groq_response", new=AsyncMock(return_value="Hello from Groq.")) as generate:
            response = self.client.post("/api/chat", json={"message": "hello"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"response": "Hello from Groq."})
        generate.assert_awaited_once_with("hello")

    def test_chat_rejects_empty_or_oversized_messages(self):
        empty = self.client.post("/api/chat", json={"message": "  "})
        oversized = self.client.post("/api/chat", json={"message": "x" * 2001})

        self.assertEqual(empty.status_code, 400)
        self.assertEqual(empty.json()["code"], "INVALID_INPUT")
        self.assertEqual(oversized.status_code, 400)
        self.assertEqual(oversized.json()["code"], "INVALID_INPUT")

    def test_chat_reports_missing_groq_configuration(self):
        from services.chat_service import GroqConfigurationError
        with patch.object(smartfarm, "generate_groq_response", new=AsyncMock(side_effect=GroqConfigurationError())):
            response = self.client.post("/api/chat", json={"message": "How do I improve my soil?"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "AI_NOT_CONFIGURED")

    def test_crop_guide_requires_query(self):
        response = self.client.get("/api/guide")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_INPUT")

    def test_climate_endpoint_serves_precomputed_summary_without_raw_csv(self):
        missing_csv = smartfarm.CLIMATE_DATA_PATH.with_name("missing-climate.csv")
        with patch.object(smartfarm, "CLIMATE_DATA_PATH", missing_csv):
            response = self.client.get("/api/climate-data")

        self.assertEqual(response.status_code, 200)
        self.assertGreater(len(response.json()), 0)
        self.assertEqual(
            set(response.json()[0]),
            {"Year", "Average_Temperature_C", "Total_Precipitation_mm", "CO2_Emissions_MT"},
        )

if __name__ == "__main__":
    unittest.main()
