"""FastAPI backend for the NYC Airbnb room-type model.

Keep main.py, index.html and model_pipeline.pkl in the same folder, then run:
    python main.py
and open http://127.0.0.1:8000
"""
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model_pipeline.pkl"
if not MODEL_PATH.exists():
    from train import train_and_save

    train_and_save(MODEL_PATH)
model = joblib.load(MODEL_PATH)

# Read the valid places from the fitted encoder, so they always match the model
encoder = (
    model.named_steps["preprocesser"]
    .named_transformers_["categorical"]
    .named_steps["encode"]
)
boroughs, neighbourhoods = (values.tolist() for values in encoder.categories_)

app = FastAPI(title="NYC Room Type Predictor")


class Listing(BaseModel):
    neighbourhood_group: str
    neighbourhood: str
    price: float = Field(ge=0)
    minimum_nights: int = Field(ge=1)
    number_of_reviews: int = Field(ge=0)
    reviews_per_month: float = Field(ge=0)
    calculated_host_listings_count: int = Field(ge=1)
    availability_365: int = Field(ge=0, le=365)


@app.get("/")
def home():
    return FileResponse(BASE / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    return {"boroughs": boroughs, "neighbourhoods": neighbourhoods}


@app.post("/predict")
def predict(listing: Listing):
    if listing.neighbourhood_group not in boroughs:
        raise HTTPException(422, "Pick a borough from the list.")
    if listing.neighbourhood not in neighbourhoods:
        raise HTTPException(422, "Pick a neighbourhood from the suggestions.")

    # latitude and longitude were in the training table, but the preprocessor drops them
    row = pd.DataFrame([{**listing.model_dump(), "latitude": 0.0, "longitude": 0.0}])
    probabilities = model.predict_proba(row)[0]
    scores = {str(name): float(p) for name, p in zip(model.classes_, probabilities)}
    return {"prediction": max(scores, key=scores.get), "probabilities": scores}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
