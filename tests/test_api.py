import json
import pickle
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from airbnb_mlops.api import app


def test_predict(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "predict.json"
    listing = json.loads(path.read_text(encoding="utf-8"))

    model = DummyRegressor(strategy="constant", constant=123.456)
    model.fit(pd.DataFrame([listing]), [100])

    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(model, file)

    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"price": 123.46}