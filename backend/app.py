from flask import Flask, request, jsonify, render_template, send_from_directory 
import pandas as pd
import pickle
import os
import json
from flask_cors import CORS
from pathlib import Path
import logging
from services.disease_service import DiseaseModelUnavailable, ImageValidationError, predict_leaf_disease 
        
app = Flask(__name__, static_folder="../frontend/static", template_folder="../frontend")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
CORS(app)   
# Resolve paths from this file, not the shell's current working directory.
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
BASE_DIR = str(BACKEND_DIR)
MODEL_DIR = Path(os.getenv("SMARTFARM_MODEL_DIR", str(BACKEND_DIR))).resolve()
IMAGE_DIR = PROJECT_ROOT / "frontend" / "Images"
CLIMATE_DATA_PATH = Path(os.getenv(
    "SMARTFARM_CLIMATE_DATA",
    str(BACKEND_DIR / "data" / "climate" / "climate_change_impact_on_agriculture_2024.csv")
)).resolve()
DATA_DIR = str(BACKEND_DIR / "data")

# Load Models (Lazy loading or global)
fertilizer_model = None
yield_model = None
crop_rec_model = None
le_rec_crop = None
disease_info = {}
disease_model_keras = None 
class_indices = {}  
MODEL_STATUS = {}
disease_preprocessing = "rescale_0_1"


def load_models():
    """Load model artifacts independently so one missing file doesn't disable all tools."""
    global fertilizer_model, yield_model, crop_rec_model
    global le_soil, le_crop, le_rec_crop, disease_info
    global disease_model_keras, class_indices, disease_preprocessing

    artifacts = {
        "fertilizer": ("fertilizer_model.pkl", "fertilizer_model"),
        "yield": ("yield_model.pkl", "yield_model"),
        "crop_recommendation": ("crop_recommendation_model.pkl", "crop_rec_model"),
        "soil_encoder": ("le_soil.pkl", "le_soil"),
        "crop_encoder": ("le_crop.pkl", "le_crop"),
        "recommendation_encoder": ("le_rec_crop.pkl", "le_rec_crop"),
    }
    namespace = globals()
    for status_key, (filename, variable_name) in artifacts.items():
        try:
            with (MODEL_DIR / filename).open("rb") as artifact:
                namespace[variable_name] = pickle.load(artifact)
            MODEL_STATUS[status_key] = {"available": True, "error": None}
        except Exception as exc:
            namespace[variable_name] = None
            MODEL_STATUS[status_key] = {"available": False, "error": type(exc).__name__}
            logging.exception("Could not load model artifact %s", filename)

    try:
        with (MODEL_DIR / "disease_info.json").open("r", encoding="utf-8") as file:
            disease_info = json.load(file)
        MODEL_STATUS["disease_info"] = {"available": True, "error": None}
    except Exception as exc:
        disease_info = {}
        MODEL_STATUS["disease_info"] = {"available": False, "error": type(exc).__name__}
        logging.exception("Could not load disease information")

    disease_model_keras = None
    class_indices = {}
    try:
        model_path = MODEL_DIR / "disease_model.keras"
        if not model_path.is_file():
            model_path = MODEL_DIR / "disease_model.h5"
        mapping_path = MODEL_DIR / "class_indices.json"
        if not model_path.is_file():
            raise FileNotFoundError("Missing disease_model.h5")
        with mapping_path.open("r", encoding="utf-8") as file:
            class_indices = {str(name): int(index) for name, index in json.load(file).items()}
        if not class_indices:
            raise ValueError("Disease class mapping is empty.")
        metadata_path = MODEL_DIR / "disease_model_metadata.json"
        if metadata_path.is_file():
            with metadata_path.open("r", encoding="utf-8") as file:
                disease_preprocessing = json.load(file).get("preprocessing", "rescale_0_1")
        import tensorflow as tf
        disease_model_keras = tf.keras.models.load_model(model_path, compile=False)
        output_shape = disease_model_keras.output_shape
        if isinstance(output_shape, list) or output_shape[-1] != len(class_indices):
            raise ValueError("Disease model output does not match the configured class mapping.")
        MODEL_STATUS["disease_detection"] = {"available": True, "error": None}
    except Exception as exc:
        disease_model_keras = None
        MODEL_STATUS["disease_detection"] = {"available": False, "error": type(exc).__name__}
        logging.exception("Could not load plant disease model")


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ready" if any(item.get("available") for item in MODEL_STATUS.values()) else "degraded",
        "models": MODEL_STATUS,
    })

load_models()


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({
        "error": "Request is too large. Maximum upload size is 8 MB.",
        "code": "FILE_TOO_LARGE",
    }), 413
  
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/fertilizer.html')
def fertilizer_page():
    return render_template('fertilizer.html')

@app.route('/yield.html')
def yield_page():
    return render_template('yield.html')

@app.route('/disease.html')
def disease_page():
    return render_template('disease.html')

@app.route('/climate.html')
def climate_page():
    return render_template('climate.html')

@app.route('/recommend.html')
def recommend_page():
    return render_template('crop_recommendation.html')

@app.route('/api/predict/fertilizer', methods=['POST'])
def predict_fertilizer():
    if fertilizer_model is None or le_soil is None or le_crop is None:
        return jsonify({"error": "Fertilizer recommendation model is not available.", "code": "MODEL_UNAVAILABLE"}), 503
    try:  
        data = request.json
        # Input: Temparature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous
        
        # Encode inputs
        soil_enc = le_soil.transform([data['soil_type']])[0]
        crop_enc = le_crop.transform([data['crop_type']])[0]
        
        features = [[
            float(data['temperature']),
            float(data['humidity']),
            float(data['moisture']),
            soil_enc,
            crop_enc,
            float(data['nitrogen']),
            float(data['potassium']),
            float(data['phosphorous']) 
        ]]
        
        prediction = fertilizer_model.predict(features)[0]
        return jsonify({'prediction': prediction})
    except Exception as e:
        # print error to console for debugging
        print(e)
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict/yield', methods=['POST'])
def predict_yield():
    if yield_model is None:
        return jsonify({"error": "Yield prediction model is not available.", "code": "MODEL_UNAVAILABLE"}), 503
    try:
        data = request.json
        # Input: rainfall_mm, soil_quality_index, farm_size_hectares, sunlight_hours, fertilizer_kg
        features = [[
            float(data['rainfall']),
            float(data['soil_quality']),
            float(data['farm_size']),
            float(data['sunlight']),
            float(data['fertilizer_amount'])
        ]]
        
        prediction = yield_model.predict(features)[0]
        return jsonify({'prediction': round(prediction, 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict/recommend-crop', methods=['POST'])
def predict_crop_recommendation():
    if crop_rec_model is None or le_rec_crop is None:
        return jsonify({"error": "Crop recommendation model is not available.", "code": "MODEL_UNAVAILABLE"}), 503
    try:
        data = request.json
        # Columns: N, P, K, Soil_pH, Soil_Moisture, Temperature, Humidity, Rainfall
        features = [[
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['ph']),
            float(data['moisture']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['rainfall'])
        ]]
        
        pred_idx = crop_rec_model.predict(features)[0]
        prediction = le_rec_crop.inverse_transform([pred_idx])[0]
        return jsonify({'prediction': prediction})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict/disease', methods=['POST'])
def predict_disease():
    if disease_model_keras is None:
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
            disease_model_keras,
            class_indices,
            disease_info,
            preprocessing=disease_preprocessing,
            minimum_confidence=minimum_confidence,
        )
        return jsonify(result)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except DiseaseModelUnavailable as exc:
        logging.exception("Disease model is unavailable")
        return jsonify({"error": str(exc), "code": "MODEL_UNAVAILABLE"}), 503
    except Exception:
        logging.exception("Unexpected disease prediction failure")
        return jsonify({
            "error": "The image could not be analyzed. Please try another clear leaf image.",
            "code": "PREDICTION_FAILED",
        }), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        message = data.get('message', '').lower()
        
        response = ""
        
        # Simple Keyword Matching Logic
        if 'hello' in message or 'hi' in message or 'hey' in message:
            response = "Hello! I am your Smart Farm Assistant. How can I help you today?"
        elif 'fertilizer' in message:
            response = "For fertilizer recommendations, I need to know your soil nutrients (N, P, K). You can use our <a href='/fertilizer.html'>Fertilizer Tool</a>."
        elif 'yield' in message:
            response = "I can predict crop yield based on rainfall and soil quality. Check out the <a href='/yield.html'>Yield Prediction Tool</a>."
        elif 'disease' in message or 'sick' in message:
            response = "If your plants look sick, upload a photo in our <a href='/disease.html'>Disease Analysis Tool</a> to identify the issue."
        elif 'climate' in message or 'weather' in message:
            response = "Climate trends are vital! View historical data on our <a href='/climate.html'>Climate Dashboard</a>."
        elif 'soil' in message:
            response = "Soil health is key. Nitrogen, Phosphorus, and Potassium are the main nutrients we analyze."
        elif 'how' in message or "what" in message and 'smart farm' in message:
            response = "That is a great question! This website was developed for African farmers to increase crop productivity " \
            "by providing comprehensive advice throughout the entire crop production cycle. For instance, farmers " \
            "can receive crop recommendations based on suitable soil and climate conditions before planting. After " \
            "planting, they can access fertilizer recommendations and perform disease tests to identify and prevent " \
            "crop diseases before they cause significant damage."
        
        else:
            response = "I'm still learning! Ask me about fertilizers, crop yield, plant diseases, or climate trends."
            
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/climate-data', methods=['GET'])
def get_climate_data():
    try:
        if not CLIMATE_DATA_PATH.is_file():
            return jsonify({"error": "Climate dataset is not configured.", "code": "DATASET_UNAVAILABLE"}), 503
        df = pd.read_csv(CLIMATE_DATA_PATH)
        # Aggregate data by Year for simple visualization
        # Columns: Year, Average_Temperature_C, Total_Precipitation_mm, CO2_Emissions_MT
        df_agg = df.groupby('Year')[['Average_Temperature_C', 'Total_Precipitation_mm', 'CO2_Emissions_MT']].mean().reset_index()
        return jsonify(df_agg.to_dict(orient='records'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/images/list', methods=['GET'])
def list_images():
    """List all available images from the Images folder"""
    try:
        if not os.path.exists(IMAGE_DIR):
            return jsonify({'images': [], 'error': 'Images directory not found'})
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.webp']
        images = []
        for filename in os.listdir(IMAGE_DIR):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                images.append({
                    'name': filename,
                    'url': f'/api/images/{filename}'
                })
        return jsonify({'images': images})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/images/<filename>')
def serve_image(filename):
    """Serve images from the Images folder"""
    try:
        # Security: prevent directory traversal
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'error': 'Invalid filename'}), 400
        
        file_path = os.path.join(IMAGE_DIR, filename)
        if not os.path.exists(file_path):
            return jsonify({'error': f'Image not found: {filename}'}), 404
        
        return send_from_directory(IMAGE_DIR, filename)
    except Exception as e:
        print(f"Error serving image {filename}: {e}")
        return jsonify({'error': str(e)}), 404

# Load Crop Data
import json
crop_data = {}
try:
    with open(os.path.join(os.path.dirname(__file__), "crop_data.json"), "r") as f:
        crop_data = json.load(f)
    print("Crop data loaded successfully.")
except Exception as e:
    print(f"Error loading crop data: {e}")

@app.route('/api/guide', methods=['GET'])
def get_crop_guide():
    try:
        query = request.args.get('crop', '').lower().strip()
        if not query:
            return jsonify({'error': 'No crop specified'}), 400
        
        # Exact match or fuzzy search could be implemented here
        # For now, let's try direct key access or partial match
        
        if query in crop_data:
            return jsonify(crop_data[query])
        
        # Try to find a close match
        for key in crop_data:
            if query in key or key in query:
                return jsonify(crop_data[key])
                
        return jsonify({'error': 'Crop not found in database'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"},
    )
