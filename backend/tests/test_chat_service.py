"""Unit tests for the Groq-backed agricultural assistant."""
import unittest
from unittest.mock import patch

from services.chat_service import generate_groq_response


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "Improve soil with tested compost."}}]}


class FakeAsyncClient:
    def __init__(self, timeout):
        self.timeout = timeout
        self.request = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def post(self, url, headers, json):
        self.request = {"url": url, "headers": headers, "json": json}
        return FakeResponse()


class GroqChatServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_groq_request_uses_configured_model_and_safe_system_prompt(self):
        client = FakeAsyncClient(timeout=25)
        with patch.dict("os.environ", {
            "GROQ_API_KEY": "test-key",
            "GROQ_MODEL": "test-model",
            "GROQ_TIMEOUT_SECONDS": "25",
        }):
            with patch("services.chat_service.httpx.AsyncClient", return_value=client):
                answer = await generate_groq_response("How can I improve my soil?")

        self.assertEqual(answer, "Improve soil with tested compost.")
        self.assertEqual(client.request["json"]["model"], "test-model")
        self.assertEqual(client.request["json"]["messages"][-1]["content"], "How can I improve my soil?")
        self.assertIn("agricultural assistant", client.request["json"]["messages"][0]["content"].lower())
        self.assertEqual(client.request["headers"]["Authorization"], "Bearer test-key")

    async def test_prediction_explanation_uses_ml_result_and_farmer_inputs(self):
        from services.chat_service import generate_prediction_explanation
        client = FakeAsyncClient(timeout=25)
        with patch.dict("os.environ", {
            "GROQ_API_KEY": "test-key",
            "GROQ_MODEL": "test-model",
            "GROQ_TIMEOUT_SECONDS": "25",
        }):
            with patch("services.chat_service.httpx.AsyncClient", return_value=client):
                answer = await generate_prediction_explanation(
                    "crop",
                    {"prediction": "rice"},
                    {"N": 90, "P": 42, "K": 43, "ph": 6.5},
                )

        self.assertEqual(answer, "Improve soil with tested compost.")
        self.assertEqual(client.request["json"]["model"], "test-model")
        self.assertIn("machine_learning_prediction", client.request["json"]["messages"][-1]["content"])
        self.assertIn('"prediction": "rice"', client.request["json"]["messages"][-1]["content"])
        self.assertIn("Do NOT claim to know exact feature importance", client.request["json"]["messages"][0]["content"])

    async def test_prediction_explanation_requires_groq_api_key(self):
        from services.chat_service import GroqConfigurationError, generate_prediction_explanation
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            with self.assertRaises(GroqConfigurationError):
                await generate_prediction_explanation("crop", {"prediction": "rice"}, {"N": 90})

    async def test_missing_api_key_is_reported_as_configuration_error(self):
        from services.chat_service import GroqConfigurationError
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            with self.assertRaises(GroqConfigurationError):
                await generate_groq_response("Hello")

    async def test_invalid_timeout_is_rejected(self):
        from services.chat_service import GroqConfigurationError
        with patch.dict("os.environ", {
            "GROQ_API_KEY": "test-key",
            "GROQ_TIMEOUT_SECONDS": "500",
        }):
            with self.assertRaises(GroqConfigurationError):
                await generate_groq_response("Hello")


if __name__ == "__main__":
    unittest.main()
