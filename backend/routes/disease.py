"""HTTP endpoints for plant disease inference."""
import logging
import os

from flask import Blueprint, current_app, jsonify, request

from services.disease_service import (
    DiseaseModelUnavailable,
    ImageValidationError,
    predict_leaf_disease,
)

disease_bp = Blueprint("disease", __name__)


@disease_bp.route("/api/predict/disease", methods=["POST"])
def predict_disease():
    model = current_app.config.get("DISEASE_MODEL")
    if model is None:
        return jsonify({
            "error": "Plant disease detection is unavailable because its trained model could not be loaded.",
            "code": "MODEL_UNAVAILABLE",
        }), 503

    try:
        minimum_confidence = float(os.getenv("DISEASE_MIN_CONFIDENCE", "0.50"))
        if not 0.0 <= minimum_confidence <= 1.0:
            return jsonify({"error": "DISEASE_MIN_CONFIDENCE must be between 0 and 1."}), 500

        result = predict_leaf_disease(
            request.files.get("image"),
            model,
            current_app.config.get("DISEASE_CLASSES", {}),
            current_app.config.get("DISEASE_INFO", {}),
            preprocessing=current_app.config.get("DISEASE_PREPROCESSING", "rescale_0_1"),
            minimum_confidence=minimum_confidence,
        )
        return jsonify(result)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except DiseaseModelUnavailable as exc:
        logging.exception("Disease model inference is unavailable")
        return jsonify({"error": str(exc), "code": "MODEL_UNAVAILABLE"}), 503
    except Exception:
        logging.exception("Unexpected disease prediction failure")
        return jsonify({
            "error": "The image could not be analyzed. Please try another clear leaf image.",
            "code": "PREDICTION_FAILED",
        }), 500
