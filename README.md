# NYC Airbnb Room Type Predictor

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Render](https://img.shields.io/badge/Deploy-Render-46E3B7?logo=render&logoColor=000)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

An end-to-end machine learning web application that predicts whether a New York City Airbnb listing is an **Entire home/apt**, **Private room**, or **Shared room**—complete with confidence probabilities, an interactive floor-plan UI, a validated **FastAPI** backend, and one-click deployment on **Render**.

---

## Architecture

```mermaid
flowchart LR
    U[User Browser] --> UI[Interactive Floor-Plan UI]
    UI -->|GET /options| API[FastAPI Backend]
    UI -->|POST /predict| API
    API --> V[Pydantic Validation]
    V --> P[ColumnTransformer + RandomForest]
    P -->|Class + Probabilities| UI
    CSV[(nyc_airbnb_clean.csv.gz)] --> TR[train.py]
    TR -->|Generates on build| PKL[(model_pipeline.pkl)]
    PKL --> P
```

> **Reproducible Builds:** Instead of committing a 25+ MB `.pkl` binary (which can fail across Python/`scikit-learn` versions), `train.py` trains `model_pipeline.pkl` directly from the compressed 9-column dataset (`nyc_airbnb_clean.csv.gz`, ~427 KB) in ~8 seconds during Render's build step. `main.py` also auto-trains it on startup if missing.

---

## Model Performance

Trained on the [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (`AB_NYC_2019.csv`) using a stratified **67 / 33 train-test split** (`random_state=42`):

- **Algorithm:** `RandomForestClassifier` (`n_estimators=150`, `min_samples_split=5`, `max_depth=None`, `class_weight="balanced"`)
- **Preprocessing (`ColumnTransformer`):**
  - Numeric (`price`, `minimum_nights`, `number_of_reviews`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`): `SimpleImputer(median)` → `PowerTransformer(yeo-johnson)` → `StandardScaler`
  - Categorical (`neighbourhood_group`, `neighbourhood`): `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`
  - Outliers: `price` and `minimum_nights` clipped at their 99th percentile; missing `reviews_per_month` filled with `0`.
- **Notebook Evaluation (`16,136` test listings):**
  - **Test Accuracy:** `85.0%`
  - **Macro F1:** `0.73` (`Weighted F1`: `0.85`)

| Room Type | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Entire home/apt | `0.87` | `0.87` | `0.87` | `8,385` |
| Private room | `0.83` | `0.85` | `0.84` | `7,368` |
| Shared room | `0.56` | `0.42` | `0.48` | `383` |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive floor-plan web UI (`index.html`) |
| `GET` | `/options` | Returns valid boroughs and neighbourhoods from the fitted encoder |
| `POST` | `/predict` | Validates listing features and returns predicted room type & probabilities |
| `GET` | `/health` | Health check endpoint returning `{"status": "ok"}` |
| `GET` | `/docs` | Interactive Swagger UI / OpenAPI documentation |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Harlem",
    "price": 150,
    "minimum_nights": 2,
    "number_of_reviews": 20,
    "reviews_per_month": 1.0,
    "calculated_host_listings_count": 1,
    "availability_365": 180
  }'
```

---

## Project Structure

```text
├── main.py                    # FastAPI app & prediction service
├── train.py                   # Reproducible preprocessing + model training script
├── index.html                 # Single-page floor-plan prediction UI
├── project.ipynb              # EDA, model comparison & RandomizedSearchCV notebook
├── nyc_airbnb_clean.csv.gz    # Compact 9-column gzipped dataset (~427 KB)
├── requirements.txt           # Python dependencies
├── render.yaml                # Render Blueprint deployment config
├── LICENSE                    # MIT License
└── .gitignore                 # Ignores cache & generated model artifact
```

---

## Run Locally

```bash
git clone https://github.com/Sajawalsher/nyc-airbnb-room-type-predictor.git
cd nyc-airbnb-room-type-predictor
pip install -r requirements.txt
python train.py
python main.py
```

Open `http://127.0.0.1:8000` in your browser, or `http://127.0.0.1:8000/docs` for Swagger API docs.

---

## Deploy on Render (Free Tier)

1. Go to [render.com](https://render.com) → **New +** → **Web Service** (or **Blueprint** to auto-detect `render.yaml`).
2. Connect **`Sajawalsher/nyc-airbnb-room-type-predictor`**.
3. Configure:
   - **Runtime:** `Python 3`
   - **Branch:** `main`
   - **Build Command:** `pip install -r requirements.txt && python train.py`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** `Free`
   - **Health Check Path** *(optional)*: `/health`
4. No environment variables are required. Click **Create Web Service** and open your live URL.

---

## License

Released under the [MIT License](LICENSE).
