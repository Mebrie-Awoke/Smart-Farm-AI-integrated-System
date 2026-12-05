"""Groq-powered agricultural assistant service."""
from __future__ import annotations

import os

import httpx


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """You are SmartFarm AI, a practical agricultural assistant.
Help farmers with crop selection, soil health, fertilizer planning, irrigation,
plant disease prevention, crop yield, and climate-smart farming.

Be clear, concise, respectful, and practical. Prefer steps farmers can apply.
Do not pretend to inspect a plant or soil without an uploaded image or measurements.
Do not invent local weather, market prices, pesticide registrations, or exact
agronomic measurements. Ask a short clarifying question when essential details
such as crop, location, growth stage, or symptoms are missing.
For possible plant disease, explain that image-based predictions are preliminary
and recommend local agricultural expert confirmation before treatment.
Do not recommend mixing chemicals or unsafe pesticide use.
Use plain text only; do not output HTML, scripts, or markdown links.
Keep most answers under 180 words unless the user asks for detail."""


class GroqConfigurationError(RuntimeError):
    """Raised when Groq credentials or settings are missing/invalid."""


class GroqServiceError(RuntimeError):
    """Raised when Groq cannot provide a valid assistant response."""


async def generate_groq_response(message: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise GroqConfigurationError("The AI assistant is not configured.")

    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    try:
        timeout_seconds = float(os.getenv("GROQ_TIMEOUT_SECONDS", "25"))
        if not 2 <= timeout_seconds <= 90:
            raise ValueError
    except ValueError as exc:
        raise GroqConfigurationError("GROQ_TIMEOUT_SECONDS must be between 2 and 90.") from exc

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        "temperature": 0.4,
        "max_tokens": 600,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(GROQ_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()
    except httpx.TimeoutException as exc:
        raise GroqServiceError("The AI assistant took too long to respond. Please try again.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 429:
            message_text = "The AI assistant is busy right now. Please try again in a moment."
        elif status in (401, 403):
            message_text = "The AI assistant configuration needs attention."
        else:
            message_text = "The AI assistant is temporarily unavailable. Please try again."
        raise GroqServiceError(message_text) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise GroqServiceError("The AI assistant is temporarily unavailable. Please try again.") from exc

    try:
        answer = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise GroqServiceError("The AI assistant returned an invalid response. Please try again.") from exc

    if not isinstance(answer, str) or not answer.strip():
        raise GroqServiceError("The AI assistant returned an empty response. Please try again.")
    return answer.strip()
