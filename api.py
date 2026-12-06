import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("MODEL_PATH", "/artifacts/model.pkl")
    with open(path, "rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    row = pd.DataFrame([listing.model_dump()])
    price = app.state.model.predict(row)[0]
    return {"price": round(float(price), 2)}