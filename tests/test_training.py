from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from airbnb_mlops import training


def test_load_data(monkeypatch):
    s3 = Mock()
    s3.get_object.return_value = {
        "Body": BytesIO(b"snapshot_date,price\n2026-08-01,100\n")
    }
    monkeypatch.setattr(training.boto3, "client", Mock(return_value=s3))
    monkeypatch.setattr(training, "load_dotenv", Mock())

    settings = {
        "KEY_ID": "test-key",
        "ACCESS_KEY": "test-secret",
        "DEFAULT_REGION": "us-east-1",
        "S3_ENDPOINT_URL": "https://s3.example.com",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "listings.csv",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    data = training.load_data()

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    assert data["price"].tolist() == [100]


def test_split_data():
    data = pd.DataFrame({
        "snapshot_date": ["2026-08-01", "2026-09-01", "2026-09-02"],
        "price": [100, 150, 0],
    })

    train, test = training.split_data(data)

    assert train["price"].tolist() == [100]
    assert test["price"].tolist() == [150]