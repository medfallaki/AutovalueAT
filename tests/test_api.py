
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from autovalueat import predict
from autovalueat.api import app
from autovalueat.config import REFERENCE_YEAR

client = TestClient(app)


VALID_CAR = {
    "make": "BMW",
    "model": "320d",
    "first_registration_year": 2018,
    "mileage_km": 120000,
    "power_hp": 190,
    "fuel_type": "diesel",
    "transmission": "automatic",
    "seller_type": "dealer",
    "seller_city": "Graz"
}


@pytest.fixture
def mock_model(monkeypatch):
    monkeypatch.setattr(
        "autovalueat.api.predict_price",
        lambda **kwargs: 15000.0
    )


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to AutoValueAT"
    }


def test_predict(mock_model):
    response = client.post("/predict", json=VALID_CAR)

    assert response.status_code == 200
    assert response.json() == {
        "predicted_price": 15000.0,
        "currency": "EUR"
    }


def test_negative_mileage(mock_model):
    car = VALID_CAR.copy()
    car["mileage_km"] = -500

    response = client.post("/predict", json=car)

    assert response.status_code == 422


def test_invalid_year(mock_model):
    car = VALID_CAR.copy()
    car["first_registration_year"] = REFERENCE_YEAR + 1

    response = client.post("/predict", json=car)

    assert response.status_code == 422


def test_missing_make(mock_model):
    car = VALID_CAR.copy()
    car.pop("make")

    response = client.post("/predict", json=car)

    assert response.status_code == 422


def test_missing_power(mock_model):
    car = VALID_CAR.copy()
    car.pop("power_hp")

    response = client.post("/predict", json=car)

    assert response.status_code == 200


def test_model_unavailable(monkeypatch):

    def unavailable_model(**kwargs):
        raise FileNotFoundError("Model not found")

    monkeypatch.setattr(
        "autovalueat.api.predict_price",
        unavailable_model
    )

    response = client.post("/predict", json=VALID_CAR)

    assert response.status_code == 503


def test_unknown_endpoint():
    response = client.get("/unknown")

    assert response.status_code == 404


@pytest.mark.parametrize(
    ("gearbox", "canonical"),
    [
        (" Automatic ", "automatik"),
        ("MANUAL", "schaltgetriebe"),
        ("Semi-automatic", "halbautomatik"),
        ("Automatik", "automatik"),
    ],
)
def test_prediction_inputs(monkeypatch, gearbox, canonical):
    pipeline = Mock()
    pipeline.predict.return_value = [20123.456]
    monkeypatch.setattr(predict, "load_model", lambda: pipeline)
    car = dict(VALID_CAR, make=" BMW ", model=" 320D ", transmission=gearbox)
    response = client.post("/predict", json=car)

    assert response.status_code == 200
    assert response.json() == {"predicted_price": 20123.46, "currency": "EUR"}
    row = pipeline.predict.call_args.args[0].iloc[0]
    assert row.to_dict() == {
        "car_age": REFERENCE_YEAR - 2018,
        "mileage_km": 120000,
        "power_hp": 190,
        "make": "bmw",
        "model": "320d",
        "fuel_type": "diesel",
        "transmission": canonical,
        "seller_type": "dealer",
        "seller_city": "graz",
    }


def test_country_selection_is_rejected(mock_model):
    response = client.post("/predict", json=dict(VALID_CAR, seller_country="DE"))
    assert response.status_code == 422
