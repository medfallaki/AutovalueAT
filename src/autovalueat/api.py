
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from autovalueat.config import REFERENCE_YEAR
from autovalueat.predict import predict_price


app = FastAPI(
    title="AutoValueAT API",
    description="Used Car Price Prediction for Austria",
    version="1.0.0"
)


class CarInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    make: str = Field(min_length=1)
    model: str = Field(min_length=1)

    first_registration_year: int = Field(
        ge=1900,
        le=REFERENCE_YEAR
    )

    mileage_km: float = Field(ge=0)
    power_hp: float | None = Field(default=None, gt=0)

    fuel_type: str | None = None
    transmission: str | None = None
    seller_type: str | None = None
    seller_city: str | None = None


@app.get("/")
def home():
    return {"message": "Welcome to AutoValueAT"}


@app.post("/predict")
def predict(car: CarInput):

    try:
        price = predict_price(**car.model_dump())

        return {
            "predicted_price": price,
            "currency": "EUR"
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Trained model is not available."
        )

    except ValueError:
        raise HTTPException(
            status_code=500,
            detail="Unable to generate a valid prediction."
        )
