# SmartFarm AI

SmartFarm is an agricultural decision-support prototype that combines tabular machine learning and image classification. It is designed to explore how data-driven tools can support crop selection, fertilizer planning, yield estimation, and initial plant-health screening.

The project is a prototype, not a substitute for agronomists or agricultural extension services. Predictions depend on the quality and representativeness of the training data.

## Core capabilities

| Capability | Model / method | Inputs | Output |
|---|---|---|---|
| Crop recommendation | Random Forest classifier | N, P, K, soil pH/moisture, temperature, humidity, rainfall | Suggested crop class |
| Fertilizer recommendation | Random Forest classifier | Soil type, crop type, NPK, temperature, humidity, moisture | Fertilizer class |
| Yield estimation | Random Forest regressor | Rainfall, soil quality, farm size, sunlight, fertilizer amount | Estimated yield |
| Plant disease screening | MobileNetV2 transfer-learning classifier | Leaf image | Predicted class and confidence |
| Crop guide | Curated JSON reference data | Crop name | Cultivation information |
| Climate dashboard | Historical CSV aggregation | Local climate dataset | Yearly averages |

The Farm Assistant chat interface currently uses predefined keyword-based responses. It is not an LLM or a trained conversational model.

## Architecture

```text
Smart-Farm-AI-integrated-System/
├── backend/
│   ├── app.py                         # Flask app setup, artifact loading and page routes
│   ├── routes/
│   │   ├── disease.py                 # Plant disease API blueprint
│   │   └── tabular.py                 # Crop, fertilizer and yield prediction APIs
│   ├── services/
│   │   └── disease_service.py         # Image validation and model inference
│   ├── tests/
│   │   ├── test_disease_service.py    # Disease inference unit tests
│   │   ├── test_disease_route.py      # Disease API integration tests
│   │   └── test_tabular_routes.py     # Tabular API tests
│   ├── data/
│   │   └── README.md                  # Dataset layout and evaluation guidance
│   ├── train_models.py                # Tabular model training and evaluation
│   ├── train_disease_model.py          # CNN transfer-learning training
│   ├── requirements.txt
│   ├── .env.example
│   └── model artifacts (*.pkl, *.h5, *.keras, *.json)
├── frontend/
│   ├── index.html
│   ├── crop_recommendation.html
│   ├── fertilizer.html
│   ├── yield.html
│   ├── disease.html
│   ├── climate.html
│   ├── crop_guide.html
│   ├── Images/
│   └── static/
│       ├── css/style.css
│       └── js/main.js
└── README.md
```

## Requirements

- Python 3.10–3.12 recommended
- pip
- TensorFlow-compatible environment for plant disease inference and training

Install dependencies from the repository root:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r backend/requirements.txt

# Optional: load local settings from backend/.env
# Windows PowerShell: Copy-Item backend/.env.example backend/.env
# macOS / Linux: cp backend/.env.example backend/.env
```

## Run locally

From the repository root:

```bash
cd backend
python app.py
```

Open http://127.0.0.1:5000.

The backend resolves model and frontend paths relative to its own file, so it does not depend on the terminal's current directory. Optional environment variables are documented in `backend/.env.example`. The backend and training scripts load `backend/.env` automatically when it exists; never commit real secrets or private local paths.

### Health endpoint

```http
GET /api/health
```

Returns the availability of each loaded model. A missing artifact is reported as unavailable; it does not silently produce a fabricated prediction.

## Disease detection workflow

1. The user uploads a leaf image.
2. The API checks that the file is present, decodable, within the upload limit, and within supported dimensions.
3. The image is converted to RGB and resized to 224 × 224.
4. The configured preprocessing is applied.
5. MobileNetV2 produces class probabilities.
6. The highest-probability class and confidence are returned with reference information.
7. Low-confidence predictions are returned as **Uncertain**, with a recommendation to submit a clearer image and seek expert review.

The API never substitutes a random class when the model is unavailable.

### Model preprocessing compatibility

The currently committed legacy `disease_model.h5` was trained with pixel scaling to [0, 1], so `disease_model_metadata.json` preserves that preprocessing for compatibility.

The updated training pipeline uses `tf.keras.applications.mobilenet_v2.preprocess_input`, which scales pixels to [-1, 1]. It saves a new `disease_model_v2.keras` and updates the metadata. The API loads the exact model and class-mapping filenames recorded together in `disease_model_metadata.json`. The committed metadata points to the legacy `.h5` model until a new training run writes the version 2 artifacts.

Do not change preprocessing for an existing trained model without retraining or confirming how that model was trained.

## Training

Training datasets are not included in this repository. See [backend/data/README.md](backend/data/README.md) for the expected folder layout.

### Train tabular models

Expected files under `backend/data/raw/`:

- `Soil/data_core.csv`
- `Crop Recommendation/crop_remmendation_dataset.csv`
- `Crop Recommendation/crop_yield_data.csv`

Run:

```bash
cd backend
python train_models.py
```

The script saves model artifacts and `tabular_model_metrics.json`. It reports classification accuracy, macro/weighted precision-recall-F1 summaries, confusion matrices, and regression MAE/RMSE/R². These metrics are only meaningful when the underlying dataset and split are representative.

### Train the disease model

Prepare:

```text
backend/data/crop_disease/
├── Train/
│   ├── class_a/
│   └── class_b/
└── Validation/
    ├── class_a/
    └── class_b/
```

Run:

```bash
cd backend
python train_disease_model.py
```

The script uses transfer learning with a frozen ImageNet-pretrained MobileNetV2 backbone, data augmentation on training images, early stopping, learning-rate reduction, and best-checkpoint selection. If a separate `Test/` directory is supplied with the same class folders, it is evaluated once after model selection. It saves:

- `disease_model_v2.keras`
- `class_indices.json`
- `disease_model_metadata.json`
- `disease_validation_report.json`
- `disease_validation_confusion_matrix.csv`
- `disease_test_report.json` and `disease_test_confusion_matrix.csv` when a separate Test split is supplied

The generated metrics describe the validation split. For an honest final performance claim, create a separate untouched test set and evaluate it once after model selection.

### Run tests

From the repository root:

```bash
cd backend
python -m unittest discover -s tests -v
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Model readiness |
| POST | `/api/predict/recommend-crop` | Crop recommendation |
| POST | `/api/predict/fertilizer` | Fertilizer recommendation |
| POST | `/api/predict/yield` | Yield estimation |
| POST | `/api/predict/disease` | Plant disease image screening |
| GET | `/api/guide?crop=rice` | Crop cultivation guide |
| GET | `/api/climate-data` | Historical climate aggregates |

Disease image requests use multipart form data with the field name `image`. The maximum request size is 8 MB.

## Current limitations and responsible use

- Training datasets are external and must be prepared locally; they are not bundled in this repository.
- Existing model artifacts need to be evaluated against a separate test set before reporting accuracy.
- The disease classifier can be wrong, especially on unfamiliar crops, lighting, camera quality, or disease classes not represented in training.
- Confidence is the model's softmax score, not a guarantee of correctness or calibrated probability.
- Crop, fertilizer, and yield outputs are only as reliable as their source datasets and feature units.
- Climate data is loaded from a configured historical CSV. The dashboard should not be described as a live weather service.
- Disease and fertilizer advice is informational. Confirm treatment decisions with qualified local agricultural experts and follow local regulations.

## Interview demonstration suggestion

For a focused AI/ML interview demonstration, lead with plant disease screening:

1. Explain the agricultural problem and the dataset's class structure.
2. Explain transfer learning and why MobileNetV2 is suitable for a lightweight image classifier.
3. Walk through image validation, RGB conversion, resizing, preprocessing, inference, and class mapping.
4. Show one correctly classified sample and one uncertain or incorrect sample.
5. Discuss validation metrics, class imbalance, data leakage risks, generalization, and next improvements.

Use actual evaluation results generated from your own data. Do not quote example metrics or make unsupported accuracy claims.
