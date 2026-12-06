import os
from contextlib import closing
from io import BytesIO
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import pickle
from sklearn.metrics import mean_absolute_error


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]


def load_data():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

    s3 = boto3.client(
        "s3",
        aws_access_key_id=os.environ["KEY_ID"],
        aws_secret_access_key=os.environ["ACCESS_KEY"],
        region_name=os.environ["DEFAULT_REGION"],
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
    )

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"],
    )

    with closing(response["Body"]) as body:
        return pd.read_csv(BytesIO(body.read()))


def split_data(df):
    data = df.copy()
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"], errors="coerce")
    data["price"] = pd.to_numeric(data["price"], errors="coerce")

    data = data.dropna(subset=["snapshot_date", "price"])
    data = data.loc[data["price"] > 0]

    months = data["snapshot_date"].dt.to_period("M")
    if months.nunique() < 2:
        raise ValueError("Для разбиения нужны данные минимум за два месяца.")

    test_month = months.max()
    train_df = data.loc[months < test_month].copy()
    test_df = data.loc[months == test_month].copy()

    return train_df, test_df


def build_pipeline():
    numeric_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )

    preprocess = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = make_pipeline(preprocess, Ridge(solver="lsqr"))
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    return model, features



def main():
    train_df, test_df = split_data(load_data())
    model, features = build_pipeline()
    model.fit(train_df[features], train_df["price"])

    predictions = model.predict(test_df[features])
    mae = mean_absolute_error(test_df["price"], predictions)
    print(f"MAE: {mae:.2f}")

    path = Path(os.environ.get("MODEL_PATH", "model.pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as file:
        pickle.dump(model, file)

    print(f"Модель сохранена: {path}")


if __name__ == "__main__":
    main()