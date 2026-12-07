"""FastAPI backend for Smart Farm AI."""
from __future__ import annotations

import asyncio
import json
import hmac
import logging
import math
import os
import pickle
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from motor.motor_asyncio import AsyncIOMotorClient
from starlette.concurrency import run_in_threadpool

from services.disease_service import DiseaseModelUnavailable, ImageValidationError, predict_leaf_disease
from services.chat_service import (
    GroqConfigurationError, GroqServiceError, generate_groq_response,
    generate_prediction_explanation,
)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

def configured_path(name: str, default: Path) -> Path:
    value = Path(os.getenv(name, str(default)))
    return value.resolve() if value.is_absolute() else (BACKEND_DIR / value).resolve()

MODEL_DIR = configured_path("SMARTFARM_MODEL_DIR", BACKEND_DIR)
CLIMATE_DATA_PATH = configured_path(
    "SMARTFARM_CLIMATE_DATA",
    BACKEND_DIR / "data" / "climate" / "climate_change_impact_on_agriculture_2024.csv",
)
IMAGE_DIR = PROJECT_ROOT / "frontend" / "Images"

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("smartfarm")

ARTIFACTS = {
    "fertilizer": "fertilizer_model.pkl",
    "crop_recommendation": "crop_recommendation_model.pkl",
    "soil_encoder": "le_soil.pkl",
    "crop_encoder": "le_crop.pkl",
    "recommendation_encoder": "le_rec_crop.pkl",
}

def load_model_registry():
    models: dict[str, Any] = {}
    status: dict[str, dict[str, Any]] = {}
    for key, filename in ARTIFACTS.items():
        try:
            with (MODEL_DIR / filename).open("rb") as file:
                models[key] = pickle.load(file)
            status[key] = {"available": True, "error": None}
        except Exception as exc:
            models[key] = None
            status[key] = {"available": False, "error": type(exc).__name__}
            logger.warning("Model artifact %s unavailable: %s", filename, type(exc).__name__)

    tabular_features = {
        "fertilizer": ["Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type", "Nitrogen", "Potassium", "Phosphorous"],
        "crop_recommendation": ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"],
    }
    try:
        metadata = json.loads((MODEL_DIR / "tabular_model_metadata.json").read_text(encoding="utf-8"))
        if metadata.get("scikit_learn_version") != sklearn.__version__:
            raise ValueError("Tabular model scikit-learn version does not match the runtime.")
        declared_models = metadata.get("models", {})
        for key, features in tabular_features.items():
            declared = declared_models.get(key, {}).get("features")
            model = models.get(key)
            if declared != features:
                raise ValueError(f"{key} metadata does not match the prediction API schema.")
            if model is not None and getattr(model, "n_features_in_", None) != len(features):
                raise ValueError(f"{key} model input size does not match its metadata.")
        status["tabular_metadata"] = {"available": True, "error": None}
    except Exception as exc:
        status["tabular_metadata"] = {"available": False, "error": type(exc).__name__}
        logger.warning("Tabular model metadata unavailable or incompatible: %s", type(exc).__name__)

    try:
        models["disease_info"] = json.loads((MODEL_DIR / "disease_info.json").read_text(encoding="utf-8"))
        status["disease_info"] = {"available": True, "error": None}
    except Exception as exc:
        models["disease_info"] = {}
        status["disease_info"] = {"available": False, "error": type(exc).__name__}

    try:
        metadata_file = MODEL_DIR / "disease_model_metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
        model_name = metadata.get("model_file", "disease_model.h5")
        classes_name = metadata.get("class_mapping_file", "class_indices.json")
        if Path(model_name).name != model_name or Path(classes_name).name != classes_name:
            raise ValueError("Unsafe model artifact filename in metadata.")
        model_path, classes_path = MODEL_DIR / model_name, MODEL_DIR / classes_name
        if not model_path.is_file() or not classes_path.is_file():
            raise FileNotFoundError("Disease model or class mapping is missing.")
        classes = {str(k): int(v) for k, v in json.loads(classes_path.read_text(encoding="utf-8")).items()}
        if not classes or sorted(classes.values()) != list(range(len(classes))):
            raise ValueError("Disease class indices must be unique and contiguous.")
        import tensorflow as tf
        declared_tensorflow_version = metadata.get("tensorflow_version")
        if declared_tensorflow_version and declared_tensorflow_version != tf.__version__:
            raise ValueError("Disease model TensorFlow version does not match the runtime.")
        disease_model = tf.keras.models.load_model(model_path, compile=False)
        output_shape = disease_model.output_shape
        if isinstance(output_shape, list) or output_shape[-1] != len(classes):
            raise ValueError("Disease model output does not match the class mapping.")
        declared_input_size = metadata.get("input_size")
        if declared_input_size is not None and (
            not isinstance(declared_input_size, list)
            or len(declared_input_size) != 2
            or list(disease_model.input_shape[1:3]) != declared_input_size
        ):
            raise ValueError("Disease model input size does not match its metadata.")
        preprocessing = metadata.get("preprocessing", "rescale_0_1")
        if preprocessing not in {"mobilenet_v2", "rescale_0_1"}:
            raise ValueError("Disease model preprocessing is unsupported.")
        models["disease_model"] = disease_model
        models["disease_classes"] = classes
        models["disease_preprocessing"] = preprocessing
        status["disease_detection"] = {
            "available": True, "error": None,
            "version": metadata.get("model_version", "legacy"),
            "preprocessing": models["disease_preprocessing"],
        }
    except Exception as exc:
        models["disease_model"] = None
        models["disease_classes"] = {}
        models["disease_preprocessing"] = "rescale_0_1"
        status["disease_detection"] = {"available": False, "error": type(exc).__name__}
        logger.warning("Disease model unavailable: %s", type(exc).__name__)
    return models, status

def payload_object(data: Any, required: list[str]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    missing = [key for key in required if key not in data or data[key] is None]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))
    return data

def number(data: dict[str, Any], field: str) -> float:
    if isinstance(data.get(field), bool):
        raise ValueError(f"Field {field} must be a number, not a boolean.")
    try:
        result = float(data[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"'{field}' must be a valid number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"'{field}' must be a finite number.")
    return result

def bounded_number(data: dict[str, Any], field: str, minimum: float, maximum: float) -> float:
    """Parse a finite numeric input and reject values outside plausible agronomic bounds."""
    value = number(data, field)
    if not minimum <= value <= maximum:
        raise ValueError(f"Field {field} must be between {minimum:g} and {maximum:g}.")
    return value


def http_error(status: int, message: str, code: str):
    return HTTPException(status_code=status, detail={"error": message, "code": code})

async def record_prediction(request: Request, kind: str, inputs: dict[str, Any], result: dict[str, Any]):
    collection = request.app.state.prediction_collection
    if collection is None:
        return
    try:
        await collection.insert_one({
            "type": kind,
            "inputs": inputs,
            "result": dict(result),
            "created_at": datetime.now(timezone.utc),
        })
    except Exception:
        # Database availability must not alter a successful ML inference.
        logger.exception("Could not persist %s prediction history", kind)

async def attach_ai_explanation(
    result: dict[str, Any],
    prediction_type: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Add an optional Groq explanation without making prediction depend on Groq."""
    try:
        result["ai_explanation"] = await generate_prediction_explanation(
            prediction_type, result, inputs
        )
        result["explanation_status"] = "generated"
    except (GroqConfigurationError, GroqServiceError) as exc:
        logger.warning("AI explanation unavailable for %s: %s", prediction_type, str(exc))
        result["ai_explanation"] = None
        result["explanation_status"] = "unavailable"
    except Exception:
        logger.exception("Unexpected AI explanation failure for %s", prediction_type)
        result["ai_explanation"] = None
        result["explanation_status"] = "unavailable"
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models, app.state.model_status = await asyncio.to_thread(load_model_registry)
    app.state.mongo_client = None
    app.state.prediction_collection = None
    app.state.database_status = {"connected": False, "error": "MONGODB_URI_NOT_CONFIGURED"}
    uri = os.getenv("MONGODB_URI", "").strip()
    if uri and "<username>" not in uri and "<cluster-url>" not in uri:
        client = None
        try:
            client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=int(os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "5000")))
            await client.admin.command("ping")
            database = client[os.getenv("MONGODB_DATABASE", "smart_farm_ai")]
            collection = database[os.getenv("MONGODB_PREDICTIONS_COLLECTION", "prediction_history")]
            app.state.mongo_client = client
            await collection.create_index("created_at")
            app.state.prediction_collection = collection
            app.state.database_status = {"connected": True, "error": None}
        except Exception as exc:
            if client is not None:
                client.close()
            app.state.database_status = {"connected": False, "error": type(exc).__name__}
            logger.warning("MongoDB connection unavailable: %s", type(exc).__name__)
    yield
    if app.state.mongo_client is not None:
        app.state.mongo_client.close()

app = FastAPI(
    title=os.getenv("APP_NAME", "Smart Farm AI"),
    description="Agricultural prediction and crop information API.",
    version="2.0.0",
    lifespan=lifespan,
)

# Keep configured origins and always allow the deployed Vercel production frontend.
# CORS_ORIGINS on Render can add more domains without accidentally removing this one.
configured_origins = [
    value.strip()
    for value in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if value.strip()
]
origins = list(dict.fromkeys([*configured_origins, "https://smartfarme.vercel.app"]))
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(HTTPException)
async def api_error_handler(request: Request, exc: HTTPException):
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail, headers=exc.headers)
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail), "code": "HTTP_ERROR"}, headers=exc.headers)

@app.get("/api/health")
async def health(request: Request):
    status = request.app.state.model_status
    needed = ("fertilizer", "crop_recommendation", "soil_encoder", "crop_encoder", "recommendation_encoder", "tabular_metadata", "disease_detection")
    ready = all(status.get(key, {}).get("available", False) for key in needed)
    groq_key_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
    try:
        groq_timeout = float(os.getenv("GROQ_TIMEOUT_SECONDS", "25"))
        groq_timeout_valid = 2 <= groq_timeout <= 90
    except ValueError:
        groq_timeout_valid = False
    assistant_status = {
        "configured": groq_key_configured and groq_timeout_valid,
        "api_key_configured": groq_key_configured,
        "timeout_valid": groq_timeout_valid,
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        "prediction_explanations": True,
        "deployment_commit": os.getenv("RENDER_GIT_COMMIT", "unknown"),
    }
    return {
        "status": "ready" if ready else "degraded",
        "models": status,
        "database": request.app.state.database_status,
        "assistant": assistant_status,
    }

@app.post("/api/predict/fertilizer")
async def fertilizer(request: Request):
    models = request.app.state.models
    model, soil, crop = models.get("fertilizer"), models.get("soil_encoder"), models.get("crop_encoder")
    if model is None or soil is None or crop is None:
        raise http_error(503, "Fertilizer recommendation model is not available.", "MODEL_UNAVAILABLE")
    try:
        data = payload_object(await request.json(), ["temperature","humidity","moisture","soil_type","crop_type","nitrogen","potassium","phosphorous"])
        fields = ["temperature", "humidity", "moisture", "soil_type", "crop_type", "nitrogen", "potassium", "phosphorous"]
        features = [[
            bounded_number(data, "temperature", -10, 60),
            bounded_number(data, "humidity", 0, 100),
            bounded_number(data, "moisture", 0, 100),
            soil.transform([str(data["soil_type"]).strip()])[0],
            crop.transform([str(data["crop_type"]).strip()])[0],
            bounded_number(data, "nitrogen", 0, 300),
            bounded_number(data, "potassium", 0, 300),
            bounded_number(data, "phosphorous", 0, 300),
        ]]
    except (ValueError, TypeError) as exc:
        raise http_error(400, str(exc), "INVALID_INPUT")
    try:
        result = {"prediction": str((await run_in_threadpool(model.predict, features))[0])}
        await record_prediction(request, "fertilizer", {field: data[field] for field in fields}, result)
        await attach_ai_explanation(result, "fertilizer", {field: data[field] for field in fields})
        return result
    except Exception:
        logger.exception("Fertilizer prediction failed")
        raise http_error(500, "Fertilizer prediction failed.", "PREDICTION_FAILED")

@app.post("/api/predict/recommend-crop")
async def recommend_crop(request: Request):
    models = request.app.state.models
    model, encoder = models.get("crop_recommendation"), models.get("recommendation_encoder")
    if model is None or encoder is None:
        raise http_error(503, "Crop recommendation model is not available.", "MODEL_UNAVAILABLE")
    try:
        # These seven inputs match Crop_recommendation.csv exactly.
        # Feature order is shared with train_models.py and tabular_model_metadata.json.
        fields = ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]
        data = payload_object(await request.json(), fields)
        bounds = {
            "N": (0, 300), "P": (0, 300), "K": (0, 300),
            "ph": (0, 14), "temperature": (-10, 60),
            "humidity": (0, 100), "rainfall": (0, 10000),
        }
        features = [[bounded_number(data, field, *bounds[field]) for field in fields]]
    except (ValueError, TypeError) as exc:
        raise http_error(400, str(exc), "INVALID_INPUT")
    try:
        index = (await run_in_threadpool(model.predict, features))[0]
        result = {"prediction": str(encoder.inverse_transform([index])[0])}
        await record_prediction(request, "recommend-crop", {field: data[field] for field in fields}, result)
        await attach_ai_explanation(result, "crop", {field: data[field] for field in fields})
        return result
    except Exception:
        logger.exception("Crop recommendation failed")
        raise http_error(500, "Crop recommendation failed.", "PREDICTION_FAILED")

@app.post("/api/predict/disease")
async def disease(request: Request, image: UploadFile | None = File(default=None)):
    models = request.app.state.models
    model = models.get("disease_model")
    if model is None:
        raise http_error(503, "Plant disease detection is unavailable because its trained model could not be loaded.", "MODEL_UNAVAILABLE")
    try:
        confidence = float(os.getenv("DISEASE_MIN_CONFIDENCE", "0.50"))
        if not 0 <= confidence <= 1:
            raise ValueError("DISEASE_MIN_CONFIDENCE must be between 0 and 1.")
        try:
            max_upload_mb = float(os.getenv("MAX_UPLOAD_SIZE_MB", "8"))
        except ValueError as exc:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be a positive number.") from exc
        if not math.isfinite(max_upload_mb) or max_upload_mb <= 0:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be a positive number.")
        max_upload_bytes = int(max_upload_mb * 1024 * 1024)
        if image is not None and image.size is not None and image.size > max_upload_bytes:
            raise http_error(
                413,
                f"Image is too large. Maximum upload size is {max_upload_mb:g} MB.",
                "IMAGE_TOO_LARGE",
            )
        # The service expects a synchronous file-like object with a filename.
        uploaded = type("UploadedLeaf", (), {"filename": image.filename, "read": image.file.read})() if image else None
        result = await run_in_threadpool(predict_leaf_disease, uploaded, model, models.get("disease_classes", {}), models.get("disease_info", {}), models.get("disease_preprocessing", "rescale_0_1"), confidence, max_upload_bytes)
        # Do not persist uploaded image bytes, filename, or URL.
        await record_prediction(request, "disease", {"image_submitted": True}, result)
        await attach_ai_explanation(result, "disease", {"image_submitted": True})
        return result
    except ImageValidationError as exc:
        raise http_error(400, str(exc), "INVALID_IMAGE")
    except DiseaseModelUnavailable as exc:
        logger.exception("Disease inference unavailable")
        raise http_error(503, str(exc), "MODEL_UNAVAILABLE")
    except ValueError as exc:
        raise http_error(500, str(exc), "CONFIGURATION_ERROR")
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected disease prediction failure")
        raise http_error(500, "The image could not be analyzed. Please try another clear leaf image.", "PREDICTION_FAILED")
    finally:
        if image is not None:
            await image.close()

@app.get("/api/history")
async def history(request: Request, limit: int = 50):
    expected_key = os.getenv("HISTORY_API_KEY", "").strip()
    provided_key = request.headers.get("X-History-Key", "")
    if not expected_key or not hmac.compare_digest(provided_key, expected_key):
        raise http_error(401, "A valid history access key is required.", "UNAUTHORIZED")
    collection = request.app.state.prediction_collection
    if collection is None:
        raise http_error(503, "Prediction history is unavailable because MongoDB is not connected.", "DATABASE_UNAVAILABLE")
    limit = max(1, min(limit, 100))
    try:
        items = await collection.find({}, {"_id": 0}).sort("created_at", -1).limit(limit).to_list(length=limit)
    except Exception:
        logger.exception("Could not read prediction history from MongoDB")
        raise http_error(503, "Prediction history is temporarily unavailable.", "DATABASE_UNAVAILABLE")
    for item in items:
        if isinstance(item.get("created_at"), datetime):
            item["created_at"] = item["created_at"].isoformat()
    return {"items": items, "count": len(items)}

@app.post("/api/chat")
async def chat(request: Request):
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        message = data.get("message", "")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message is required.")
        message = message.strip()
        if len(message) > 2000:
            raise ValueError("Message must be 2,000 characters or fewer.")
    except (ValueError, AttributeError) as exc:
        raise http_error(400, str(exc), "INVALID_INPUT")

    try:
        answer = await generate_groq_response(message)
        return {"response": answer}
    except GroqConfigurationError:
        logger.error("Groq assistant is not configured; check backend environment variables.")
        raise http_error(503, "The AI assistant is not configured yet.", "AI_NOT_CONFIGURED")
    except GroqServiceError as exc:
        logger.warning("Groq assistant request failed: %s", str(exc))
        raise http_error(502, str(exc), "AI_SERVICE_UNAVAILABLE")

@app.get("/api/climate-data")
async def climate_data():
    try:
        cols = ["Year","Average_Temperature_C","Total_Precipitation_mm","CO2_Emissions_MT"]
        if CLIMATE_DATA_PATH.is_file():
            frame = await run_in_threadpool(pd.read_csv, CLIMATE_DATA_PATH)
            missing = [c for c in cols if c not in frame.columns]
            if missing:
                raise ValueError("Climate dataset is missing columns: " + ", ".join(missing))
            grouped = frame.groupby("Year")[cols[1:]].mean().reset_index()
            return grouped.replace({np.nan: None}).to_dict(orient="records")

        summary_path = BACKEND_DIR / "climate_summary.json"
        if not summary_path.is_file():
            raise http_error(503, "Climate dataset is not configured.", "DATASET_UNAVAILABLE")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, list) or any(
            not isinstance(row, dict) or any(column not in row for column in cols)
            for row in summary
        ):
            raise ValueError("Climate summary has an invalid schema.")
        return summary
    except HTTPException:
        raise
    except Exception:
        logger.exception("Climate dataset could not be processed")
        raise http_error(500, "Climate data could not be processed.", "DATASET_INVALID")

@app.get("/api/guide")
async def crop_guide(crop: str = ""):
    query = " ".join(crop.lower().replace("_", " ").replace("-", " ").split())
    if not query:
        raise http_error(400, "No crop specified", "INVALID_INPUT")
    try:
        content = json.loads((BACKEND_DIR / "crop_data.json").read_text(encoding="utf-8"))
    except Exception:
        raise http_error(503, "Crop guide data is unavailable.", "DATASET_UNAVAILABLE")

    # Common Ethiopian and English name variations.
    aliases = {
        "tef": "teff",
        "niger seed": "noug",
        "nug": "noug",
        "dagusa": "finger millet",
        "baqela": "faba bean",
        "broad bean": "faba bean",
        "false banana": "enset",
        "enset": "enset",
        "garbanzo": "chickpea",
        "chick pea": "chickpea",
        "common bean": "haricot bean",
    }
    query = aliases.get(query, query)
    if query in content:
        return content[query]
    for key, value in content.items():
        if query in key or key in query:
            return value
        if query in value.get("aliases", []):
            return value
    raise http_error(404, "Crop not found in database. Try an Ethiopian crop name such as teff, maize, sorghum, enset, coffee, chickpea, or faba bean.", "NOT_FOUND")

@app.get("/api/images/list")
async def list_images():
    if not IMAGE_DIR.is_dir():
        return {"images": [], "error": "Images directory not found"}
    extensions = {".jpg",".jpeg",".png",".gif",".webp"}
    return {"images":[{"name":p.name,"url":f"/api/images/{p.name}"} for p in sorted(IMAGE_DIR.iterdir()) if p.is_file() and p.suffix.lower() in extensions]}

@app.get("/api/images/{filename}")
async def serve_image(filename: str):
    if Path(filename).name != filename or filename in {".",".."} or "/" in filename or "\\" in filename:
        raise http_error(400, "Invalid filename", "INVALID_FILENAME")
    target = IMAGE_DIR / filename
    if not target.is_file():
        raise http_error(404, f"Image not found: {filename}", "NOT_FOUND")
    return FileResponse(target)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=os.getenv("API_HOST","127.0.0.1"), port=int(os.getenv("API_PORT","8000")), reload=os.getenv("DEBUG","false").lower() in {"1","true","yes"})
