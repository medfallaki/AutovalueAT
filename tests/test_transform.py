import pandas as pd

from autovalueat.train import prepare_data
from autovalueat.transform import clean_data


def test_only_austrian_listings_reach_training():
    listing = {
        "source_portal": "example",
        "make": "BMW",
        "model": "320d",
        "price_eur": 15000,
        "mileage_km": 120000,
        "first_registration_year": 2018,
        "power_hp": 190,
        "fuel_type": "Diesel",
        "transmission": "Automatik",
        "seller_type": "Dealer",
        "seller_city": "Graz",
    }
    raw = pd.DataFrame([
        dict(listing, id=1, seller_country=" AT "),
        dict(listing, id=2, seller_country="at"),
        dict(listing, id=3, seller_country="DE"),
        dict(listing, id=4, seller_country=None),
    ])

    cleaned = clean_data(raw)
    assert cleaned["id"].tolist() == [1, 2]
    features, _ = prepare_data(cleaned)
    assert "seller_country" not in features
    assert features["transmission"].tolist() == ["automatik", "automatik"]
