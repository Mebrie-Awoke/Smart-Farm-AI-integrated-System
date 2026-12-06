# Smart Farm AI

**Live application:** [https://smartfarme.vercel.app/](https://smartfarme.vercel.app/)

Smart Farm AI is an agricultural decision-support prototype combining tabular machine learning and image classification. It supports crop recommendation, fertilizer recommendation, yield estimation, plant disease screening, crop cultivation guidance, a Groq-powered Farm Assistant, and historical climate visualization.

The project is a prototype, not a substitute for agronomists or agricultural extension services. Predictions depend on the quality and representativeness of the training data.

## Architecture
- **Backend:** FastAPI + Uvicorn
- **Database:** MongoDB Atlas for prediction history
- **Frontend:** React + Vite (web)
- **ML:** scikit-learn models for fertilizer, crop, and yield predictions; a TensorFlow plant-disease classifier with its class mapping and preprocessing metadata.

## Local setup

### Backend
Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
```

Copy `backend/.env.example` to `backend/.env`, then configure the MongoDB Atlas URI, a private history key, and (if using the assistant) a Groq API key. Never commit `.env`.

Training sources are intentionally excluded from Git and deployment. To retrain from a fresh clone, provide local source CSVs and disease `train/` and `valid/` class folders, or point the training scripts at equivalent local copies. The small climate response summary is committed so the climate chart works without deploying the raw CSV. The committed model files are ready for inference, so local datasets are not needed to run the application.

### Train models

Install the requirements above, then run these commands from the repository root:

```bash
python backend/train_models.py
python backend/train_disease_model.py
```

`train_models.py` uses the real CSV schemas in `backend/Datasets/`. It trims the extra whitespace in the fertilizer CSV header, trains crop recommendation with the seven numeric columns actually present (the existing UI's soil-moisture field remains accepted by the API but is not part of that dataset/model), and writes model metadata and held-out metrics. The available yield CSV has no farm-size or fertilizer-quantity columns required by the existing yield form, so the existing five-input yield model is retained rather than retrained on unrelated or invented features. To retrain it, supply a genuine compatible `crop_yield_data.csv` with `rainfall`, `soil_quality`, `farm_size`, `sunlight`, `fertilizer_amount`, and `crop_yield` columns under `SMARTFARM_DATA_DIR`.

The disease trainer reads real images from the supplied `train/` and `valid/` class folders without generating augmented samples. To keep CPU training practical, it deterministically samples up to 200 evenly spaced filenames per class from each split by default; set `DISEASE_MAX_SAMPLES_PER_CLASS=0` to use every image. It writes the model, class mapping, and preprocessing/evaluation metadata to `backend/`. This dataset has 38 classes and replaces the older 42-class mapping. Training uses 96 × 96 inputs, and inference resizes to the model's declared input size. The default is five epochs; set `DISEASE_EPOCHS` or `DISEASE_BATCH_SIZE` to adjust local resource use. You can point to another local copy with `SMARTFARM_DISEASE_DATA_DIR`. Do not upload the image archive to the application or GitHub.

Training writes the artifacts loaded by the API. Run these commands only when you have supplied the required local training data and want to regenerate the committed inference artifacts.

```bash
cd backend
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

FastAPI docs: http://127.0.0.1:8000/docs. Health: http://127.0.0.1:8000/api/health.

### Frontend
```bash
cd frontend
npm install --package-lock=false
```

For local development, create `frontend/.env` from `frontend/.env.example` and set:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000/api
```

Then run:

```bash
npm run dev
```

Open http://localhost:5173. Build production assets with `npm run build`.

## Deployment

### Backend on Render
Use the repository root as the Render service root directory (leave Root Directory blank), so the backend can also access `frontend/Images`.

- **Build command:** `pip install -r backend/requirements.txt`
- **Start command:** `cd backend && uvicorn app:app --host 0.0.0.0 --port $PORT`

Set these environment variables in Render:
- `MONGODB_URI`: MongoDB Atlas connection string
- `MONGODB_DATABASE=smart_farm_ai`
- `HISTORY_API_KEY`: long random secret; keep it server-side
- `GROQ_API_KEY`: optional, required for the Farm Assistant
- `CORS_ORIGINS`: exact Vercel frontend origin, for example `https://smartfarme.vercel.app`
- `MAX_UPLOAD_SIZE_MB=8`

The repository checkout includes only inference artifacts, metadata, application code, and the compact climate summary; keep raw training datasets and credentials out of the service image.

In Atlas Network Access, allow the outbound IP addresses listed for the Render service. Avoid opening database access to every IP unless you deliberately accept that exposure.

### Frontend on Vercel
Set the Vercel project **Root Directory** to `frontend`, framework preset to **Vite**, build command to `npm run build`, and output directory to `dist`.

Add this environment variable in Vercel **for Production and Preview as appropriate**:

```env
VITE_API_BASE_URL=https://YOUR-RENDER-SERVICE.onrender.com/api
```

Replace the example host with the actual public URL of your Render backend. Redeploy after changing this value. Do not put MongoDB credentials, Groq keys, or `HISTORY_API_KEY` in any `VITE_*` variable; Vite variables are exposed to the browser.

The frontend now reports a clear configuration error if this production API URL is missing, instead of silently sending API requests to the Vercel domain.

## Tests

Run backend tests from the backend directory:

```bash
cd backend
python -m compileall -q .
python -m unittest discover -s tests -v
```

Build the frontend:

```bash
cd frontend
npm install --package-lock=false
npm run build
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Model and database readiness |
| POST | `/api/predict/recommend-crop` | Crop recommendation |
| POST | `/api/predict/fertilizer` | Fertilizer recommendation |
| POST | `/api/predict/yield` | Yield estimation |
| POST | `/api/predict/disease` | Leaf image screening (multipart field: `image`) |
| GET | `/api/history` | Recent prediction history (requires `X-History-Key`) |
| GET | `/api/guide?crop=rice` | Crop cultivation guide |
| GET | `/api/climate-data` | Historical climate aggregates |
| GET | `/api/images/list` | Gallery images |
| POST | `/api/chat` | Groq-powered Farm Assistant |

Successful prediction response shapes are retained. Error responses use the `error` and `code` fields.

## MongoDB and image privacy

Prediction history stores prediction type, input values, result, and UTC timestamp. For disease screening it stores only `image_submitted: true` plus the result. Uploaded image bytes, filenames, and image URLs are never stored. The history-read endpoint requires the private `HISTORY_API_KEY` in the `X-History-Key` header; do not expose this key in browser code. If MongoDB is unavailable, inference can still succeed; history is reported as unavailable and write failures are logged.

## Datasets and models

Raw training datasets are ignored by Git and should remain outside deployment images. Keep the existing local `backend/Datasets/` tree for training; use `SMARTFARM_DATA_DIR` and `SMARTFARM_DISEASE_DATA_DIR` to point at equivalent local copies. The climate chart reads `backend/climate_summary.json` by default, generated from the supplied climate CSV, and can still aggregate a configured CSV through `SMARTFARM_CLIMATE_DATA`.

The API checks tabular metadata against model input dimensions and checks disease model output dimensions against the saved class mapping. A missing or incompatible artifact is reported as unavailable by `/api/health`; train the models locally and deploy the resulting inference files and metadata together. The yield model is intentionally retained until a compatible yield-training dataset is available; the supplied 2024 yield dataset does not contain two of the fields required by the existing prediction form.

## Responsible use

Disease predictions are an initial screening, not a confirmed diagnosis. Confidence is a model score, not a guarantee of correctness. Confirm treatment decisions with qualified agricultural experts.
