"""Validated HTTP endpoints for tabular ML predictions."""
import logging
import math

from flask import Blueprint, current_app, jsonify, request

tabular_bp = Blueprint("tabular", __name__)


def _payload(required_fields):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    missing = [field for field in required_fields if field not in data or data[field] is None]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))
    return data


def _number(data, field):
    try:
        value = float(data[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field}' must be a valid number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"'{field}' must be a finite number.")
    return value


def _bad_request(error):
    return jsonify({"error": str(error), "code": "INVALID_INPUT"}), 400


@tabular_bp.route("/api/predict/fertilizer", methods=["POST"])
def predict_fertilizer():
    model = current_app.config.get("FERTILIZER_MODEL")
    soil_encoder = current_app.config.get("SOIL_ENCODER")
    crop_encoder = current_app.config.get("CROP_ENCODER")
    if model is None or soil_encoder is None or crop_encoder is None:
        return jsonify({"error": "Fertilizer recommendation model is not available.", "code": "MODEL_UNAVAILABLE"}), 503

    try:
        fields = [
            "temperature", "humidity", "moisture", "soil_type", "crop_type",
            "nitrogen", "potassium", "phosphorous",
        ]
        data = _payload(fields)
        soil_encoded = soil_encoder.transform([str(data["soil_type"])])[0]
        crop_encoded = crop_encoder.transform([str(data["crop_type"])])[0]
        features = [[
            _number(data, "temperature"),
            _number(data, "humidity"),
            _number(data, "moisture"),
            soil_encoded,
            crop_encoded,
            _number(data, "nitrogen"),
            _number(data, "potassium"),
            _number(data, "phosphorous"),
        ]]
    except (KeyError, TypeError, ValueError) as exc:
        return _bad_request(exc)

    try:
        prediction = model.predict(features)[0]
        return jsonify({"prediction": str(prediction)})
    except Exception:
        logging.exception("Fertilizer model prediction failed")
        return jsonify({"error": "Fertilizer prediction failed.", "code": "PREDICTION_FAILED"}), 500


@tabular_bp.route("/api/predict/yield", methods=["POST"])
def predict_yield():
    model = current_app.config.get("YIELD_MODEL")
    if model is None:
        return jsonify({"error": "Yield prediction model is not available.", "code": "MODEL_UNAVAILABLE"}), 503

    try:
        fields = ["rainfall", "soil_quality", "farm_size", "sunlight", "fertilizer_amount"]
        data = _payload(fields)
        features = [[
            _number(data, "rainfall"),
            _number(data, "soil_quality"),
            _number(data, "farm_size"),
            _number(data, "sunlight"),
            _number(data, "fertilizer_amount"),
        ]]
    except (KeyError, TypeError, ValueError) as exc:
        return _bad_request(exc)

    try:
        prediction = float(model.predict(features)[0])
        if not math.isfinite(prediction):
            raise ValueError("Model returned a non-finite yield prediction.")
        return jsonify({"prediction": round(prediction, 2)})
    except Exception:
        logging.exception("Yield model prediction failed")
        return jsonify({"error": "Yield prediction failed.", "code": "PREDICTION_FAILED"}), 500


@tabular_bp.route("/api/predict/recommend-crop", methods=["POST"])
def predict_crop_recommendation():
    model = current_app.config.get("CROP_RECOMMENDATION_MODEL")
    encoder = current_app.config.get("RECOMMENDATION_ENCODER")
    if model is None or encoder is None:
        return jsonify({"error": "Crop recommendation model is not available.", "code": "MODEL_UNAVAILABLE"}), 503

    try:
        fields = ["N", "P", "K", "ph", "moisture", "temperature", "humidity", "rainfall"]
        data = _payload(fields)
        features = [[
            _number(data, "N"),
            _number(data, "P"),
            _number(data, "K"),
            _number(data, "ph"),
            _number(data, "moisture"),
            _number(data, "temperature"),
            _number(data, "humidity"),
            _number(data, "rainfall"),
        ]]
    except (KeyError, TypeError, ValueError) as exc:
        return _bad_request(exc)

    try:
        predicted_index = model.predict(features)[0]
        prediction = encoder.inverse_transform([predicted_index])[0]
        return jsonify({"prediction": str(prediction)})
    except Exception:
        logging.exception("Crop recommendation prediction failed")
        return jsonify({"error": "Crop recommendation failed.", "code": "PREDICTION_FAILED"}), 500
