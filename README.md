# GitHub Role Classifier + Team Formation

Classifies GitHub developers into technical roles (**Backend, Frontend, Mobile, DevOps, DataScientist**) from their public repos and optional CV, then forms optimal project teams from a plain-English project description. A LightGBM model powers classification; a FastAPI backend serves a React frontend.

## Setup

Requires Python 3.10+ and Node 18+.

```bash
# Python deps
pip install -r requirements.txt
pip install -r github_to_classifier/webapp/requirements.txt
pip install lightgbm            # needed to load the v6 model

# Frontend deps
cd frontend && npm install && cd ..
```

### API keys

Copy `.env.example` to `.env` and fill in your keys (never commit `.env`):

```
GITHUB_TOKEN=ghp_...            # raises rate limit from 60 to 5000 req/hr
GITHUB_TOKEN2=ghp_...           # optional 2nd token, rotated automatically
SAIA_API_KEY=...                # enables the LLM "form team from description" flow
```

The config files (`github_to_classifier/config.py`, `collecting_new_database/config.py`) read these from the environment automatically. Without `SAIA_API_KEY` the app still runs — the LLM team-formation tab just disables itself.

## Run

Two processes, side by side:

```bash
# Terminal 1 — backend (from github_to_classifier/)
cd github_to_classifier
uvicorn webapp.app:app --reload --port 8000

# Terminal 2 — frontend (from frontend/)
cd frontend
npm run dev
```

Open **http://localhost:5173**. Vite proxies `/api/*` to the backend on port 8000, so there's no CORS to configure.

## Training a model

The model is trained from developer feature files in `output_features/`, collected by the scripts in `collecting_new_database/` (these need `GITHUB_TOKEN` set).

```bash
# 1. Build the training CSV from the collected feature files
python collecting_new_database/build_training_dataset.py \
    --features-dir output_features --output training_data.csv

# 2. Train and save the model
python collecting_new_database/train_model.py \
    --data training_data.csv --output models/technical_roles_model_v6.pkl
```

The classifier auto-loads `models/technical_roles_model_v6.pkl` first, falling back to earlier versions if absent. Point the backend at a new model by updating `MODEL_PATH` in `github_to_classifier/config.py`.

## Results

Model v6 (LightGBM), evaluated on held-out ground truth:

| Metric | Score |
|--------|-------|
| Macro F1 | 0.944 |
| Real-world test (46 diverse developers) | 42/46 = 91.3% |

Multi-label — a developer can hold several roles at once. Domain scores (from repo topics/descriptions/READMEs) bias team formation toward people with relevant prior experience.
