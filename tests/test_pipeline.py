import json
import pickle
from pathlib import Path

import pandas as pd
import pytest

from airbnb_mlops.training import build_pipeline


@pytest.fixture
def fitted_pipeline():
    path = Path(__file__).resolve().parents[1] / "predict.json"
    listing = json.loads(path.read_text(encoding="utf-8"))

    train = pd.DataFrame([listing, listing, listing])
    train["accommodates"] = [2, 4, 6]
    prices = [100, 150, 200]

    model, features = build_pipeline()
    train = train[features]
    model.fit(train, prices)

    return model, train


def test_pipeline_predictions(fitted_pipeline):
    model, train = fitted_pipeline
    test = train.iloc[:2].copy()
    test["accommodates"] = [3, 5]

    transformed = model.named_steps["columntransformer"].transform(test)
    predictions = model.predict(test)

    assert transformed.shape == (2, 10)
    assert len(predictions) == 2


def test_pipeline_save_and_load(fitted_pipeline, tmp_path):
    model, train = fitted_pipeline
    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(model, file)

    with path.open("rb") as file:
        restored_model = pickle.load(file)

    assert restored_model.predict(train) == pytest.approx(model.predict(train))