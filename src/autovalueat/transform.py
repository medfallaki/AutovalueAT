import numpy as np
import pandas as pd

from autovalueat.config import (
    COUNTRY,
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    REFERENCE_YEAR
)

NUM_COLS = [
    "price_eur", "mileage_km",
    "first_registration_year", "power_hp"
]

CAT_COLS = [
    "make", "model", "fuel_type", "transmission",
    "seller_type", "seller_city", "seller_country"
]


def clean_data(raw):

    # 1. Keep Austrian listings
    country = raw["seller_country"].str.strip().str.upper()
    df = raw.loc[country.eq(COUNTRY)].copy()

    # 2. Remove duplicates
    df = df.drop_duplicates()

    # 3. Select relevant features
    df = df[["id", "source_portal"] + NUM_COLS + CAT_COLS].copy()

    # 4. Convert numerical variables
    df[NUM_COLS] = df[NUM_COLS].apply(
        pd.to_numeric, errors="coerce"
    )

    df[NUM_COLS] = df[NUM_COLS].replace(
        [np.inf, -np.inf], np.nan
    )

    # 5. Remove invalid observations
    year = df["first_registration_year"]

    valid = (
        (df["price_eur"] > 0)
        & (df["mileage_km"] >= 0)
        & year.between(1900, REFERENCE_YEAR)
        & (year % 1 == 0)
    )

    df = df.loc[valid].copy()

    # 6. Normalize categorical variables
    for col in CAT_COLS:
        df[col] = (
            df[col].astype("string")
            .str.strip()
            .str.lower()
            .replace("", pd.NA)
        )

    # 7. Handle invalid horsepower
    df["power_hp"] = df["power_hp"].where(
        df["power_hp"] > 0
    )

    # 8. Feature engineering
    df["car_age"] = (
        REFERENCE_YEAR - df["first_registration_year"]
    )

    df["mileage_per_year"] = (
        df["mileage_km"] /
        df["car_age"].replace(0, np.nan)
    )

    df["log_mileage"] = np.log1p(df["mileage_km"])

    # 9. Remove redundant registration year
    df = df.drop(columns=["first_registration_year"])

    return df.reset_index(drop=True)


def transform():

    raw = pd.read_parquet(RAW_DATA_PATH)

    df = clean_data(raw)

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_parquet(PROCESSED_DATA_PATH, index=False)

    print(f"Processed shape: {df.shape}")
    print(f"Saved to: {PROCESSED_DATA_PATH}")

    return df


if __name__ == "__main__":
    transform()
