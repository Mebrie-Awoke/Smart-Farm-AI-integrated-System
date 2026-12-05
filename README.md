# Smart Farm AI

**Live application:** [https://smartfarme.vercel.app/](https://smartfarme.vercel.app/)


Smart Farm AI is an agricultural decision-support prototype combining tabular machine learning and image classification. It supports crop recommendation, fertilizer recommendation, yield estimation, plant disease screening, crop cultivation guidance, and historical climate visualization.

The project is a prototype, not a substitute for agronomists or agricultural extension services. Predictions depend on the quality and representativeness of the training data.

## Architecture
- **Backend:** FastAPI + Uvicorn
- **Database:** MongoDB Atlas for prediction history
- **Frontend:** React + Vite (web)
- **ML:** Existing scikit-learn and TensorFlow model artifacts; no retraining is required for the migration.

## Setup

### Backend
Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
```

Copy `backend/.env.example` to `backend/.env`, set your MongoDB Atlas URI, create a database user, and allow the deployment IP in Atlas Network Access. Never commit `.env`.

```bash
cd backend
python app.py
```

FastAPI docs: http://127.0.0.1:8000/docs. Health: http://127.0.0.1:8000/api/health.

### Deploy the backend on Render

Use the repository root as the Render service root directory (leave the Root Directory field blank), so the backend can also access the existing `frontend/Images` assets.

- **Build command:** `pip install -r backend/requirements.txt`
- **Start command:** `cd backend && uvicorn app:app --host 0.0.0.0 --port $PORT`

Configure these environment variables in Render (never commit their values):

- `MONGODB_URI`: MongoDB Atlas connection string
- `MONGODB_DATABASE=smart_farm_ai`
- `HISTORY_API_KEY`: a long random secret, kept server-side
- `CORS_ORIGINS`: the exact deployed Vercel frontend origin, e.g. `https://your-app.vercel.app`
- `MAX_UPLOAD_SIZE_MB=8`

In Atlas Network Access, allow the outbound IP addresses listed for your Render service. Avoid opening database access to every IP unless you deliberately accept that exposure.

Run backend tests from the repository root:

```bash
python -m unittest discover -s backend/tests -v
```

Set `MAX_UPLOAD_SIZE_MB` in `backend/.env` to control the maximum accepted plant-leaf image size (default: 8 MB). Uploaded leaf images are processed for inference and are not saved to prediction history.

### Frontend
```bash
cd frontend
npm install
# Optional: copy .env.example to .env and set VITE_API_BASE_URL
npm run dev
```
Open http://localhost:5173. Build production assets with `npm run build`.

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
| POST | `/api/chat` | Rule-based Farm Assistant |

The existing prediction paths and successful response shapes are retained. Error responses use the established `error` and `code` fields.

## MongoDB and image privacy
Prediction history stores prediction type, input values, result, and UTC timestamp. For disease screening it stores only `image_submitted: true` plus the result. Uploaded image bytes, filenames, and image URLs are never stored. The optional history-read endpoint requires the private `HISTORY_API_KEY` value in the `X-History-Key` header; do not expose this key in browser code. If MongoDB is unavailable, inference can still succeed; history is reported as unavailable and write failures are logged.

## Datasets and models
Training datasets are not included and can be uploaded later under `backend/data/` following `backend/data/README.md`. Climate and training workflows requiring missing datasets will report clear availability errors. Existing model artifacts and disease preprocessing metadata are retained and loaded independently; a missing artifact disables only its corresponding feature.

## Responsible use
Disease predictions are an initial screening, not a confirmed diagnosis. Confidence is a softmax score, not a guarantee of correctness. Confirm treatment decisions with qualified agricultural experts.
