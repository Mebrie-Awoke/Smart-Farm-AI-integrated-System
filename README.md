# Smart Farm AI

**Live application:** [https://smartfarme.vercel.app/](https://smartfarme.vercel.app/)

Smart Farm AI is an agricultural decision-support prototype combining tabular machine learning and image classification. It supports crop recommendation, fertilizer recommendation, yield estimation, plant disease screening, crop cultivation guidance, a Groq-powered Farm Assistant, and historical climate visualization.

The project is a prototype, not a substitute for agronomists or agricultural extension services. Predictions depend on the quality and representativeness of the training data.

## Architecture
- **Backend:** FastAPI + Uvicorn
- **Database:** MongoDB Atlas for prediction history
- **Frontend:** React + Vite (web)
- **ML:** Existing scikit-learn and TensorFlow model artifacts; no retraining is required for the migration.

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

```bash
cd backend
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

FastAPI docs: http://127.0.0.1:8000/docs. Health: http://127.0.0.1:8000/api/health.

### Frontend
```bash
cd frontend
npm install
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

Run backend tests from the repository root:

```bash
python -m unittest discover -s backend/tests -v
```

Build the frontend:

```bash
cd frontend
npm ci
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

Training datasets are intentionally not committed. Upload the datasets you intend to use under `backend/data/` later, following `backend/data/README.md`. Climate visualization requires the climate CSV at the configured `SMARTFARM_CLIMATE_DATA` path. Dataset-dependent features cannot be considered live until their required files are supplied and verified.

Existing model artifacts and disease preprocessing metadata are retained and loaded independently; a missing artifact disables only its corresponding feature. Do not retrain models just to complete the Flask-to-FastAPI migration.

## Responsible use

Disease predictions are an initial screening, not a confirmed diagnosis. Confidence is a model score, not a guarantee of correctness. Confirm treatment decisions with qualified agricultural experts.
