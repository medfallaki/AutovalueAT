from fastapi.testclient import TestClient

from autovalueat.web import app


def test_form_and_api_share_one_port(monkeypatch):
    monkeypatch.setattr("autovalueat.api.predict_price", lambda **kwargs: 15000.0)
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert client.get("/_stcore/health").text == "ok"
        assert "/predict" in client.get("/openapi.json").json()["paths"]
        response = client.post("/predict", json={
            "make": "Nissan",
            "model": "Qashqai",
            "first_registration_year": 2018,
            "mileage_km": 120000,
        })
        assert response.json() == {"predicted_price": 15000.0, "currency": "EUR"}
