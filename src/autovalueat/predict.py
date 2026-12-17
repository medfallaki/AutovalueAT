
import argparse
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from autovalueat.config import MODELS_DIR, REFERENCE_YEAR

MODEL_PATH = MODELS_DIR / "model.joblib"

NUM_COLS = ["car_age", "mileage_km", "power_hp"]
CAT_COLS = [
    "make", "model", "fuel_type", "transmission", "seller_type", "seller_city"
]
TRANSMISSION_ALIASES = {
    "automatic": "automatik",
    "manual": "schaltgetriebe",
    "semi-automatic": "halbautomatik",
}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run autovalueat.train first."
        )
    return joblib.load(MODEL_PATH)


def validate_input(first_registration_year, mileage_km, power_hp=None):
    """Validate numeric inputs before feature engineering."""
    if (not np.isfinite(first_registration_year)
            or first_registration_year % 1 != 0
            or not 1900 <= first_registration_year <= REFERENCE_YEAR):
        raise ValueError(f"Registration year must be an integer from 1900 to {REFERENCE_YEAR}.")

    if not np.isfinite(mileage_km) or mileage_km < 0:
        raise ValueError("Mileage must be finite and non-negative.")

    if power_hp is not None and (not np.isfinite(power_hp) or power_hp <= 0):
        raise ValueError("Power must be finite and positive, or None if unknown.")


def normalize_category(value):
    """Match the categorical cleaning in transform.py."""
    if value is None or pd.isna(value):
        return np.nan
    value = str(value).strip().lower()
    return value if value else np.nan


def prepare_input(make, model, first_registration_year, mileage_km,
                  power_hp=None, fuel_type=None, transmission=None,
                  seller_type=None, seller_city=None):
    """Build a one-row DataFrame with the same features as train.py."""
    validate_input(first_registration_year, mileage_km, power_hp)

    car = {
        "car_age": REFERENCE_YEAR - int(first_registration_year),
        "mileage_km": float(mileage_km),
        "power_hp": np.nan if power_hp is None else float(power_hp),
        "make": make,
        "model": model,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "seller_type": seller_type,
        "seller_city": seller_city,
    }
    for col in CAT_COLS:
        car[col] = normalize_category(car[col])
    car["transmission"] = TRANSMISSION_ALIASES.get(car["transmission"], car["transmission"])

    return pd.DataFrame([car], columns=NUM_COLS + CAT_COLS).astype(
        {col: object for col in CAT_COLS}
    )


def predict_price(make, model, first_registration_year, mileage_km,
                  power_hp=None, fuel_type=None, transmission=None,
                  seller_type=None, seller_city=None):
    """Return the predicted price in euros as a Python float."""
    X = prepare_input(
        make=make, model=model,
        first_registration_year=first_registration_year,
        mileage_km=mileage_km, power_hp=power_hp,
        fuel_type=fuel_type, transmission=transmission,
        seller_type=seller_type, seller_city=seller_city,
    )
    pipeline = load_model()
    prediction = float(pipeline.predict(X)[0])
    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("The model returned an invalid price for this input.")
    return round(prediction, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--year", dest="first_registration_year", type=int, required=True)
    parser.add_argument("--mileage", dest="mileage_km", type=float, required=True)
    parser.add_argument("--power", dest="power_hp", type=float)
    parser.add_argument("--fuel", dest="fuel_type")
    parser.add_argument("--transmission")
    parser.add_argument("--seller-type")
    parser.add_argument("--seller-city")
    args = parser.parse_args()

    try:
        price = predict_price(**vars(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Estimated car price: EUR {price:,.2f}")


if __name__ == "__main__":
    main()
