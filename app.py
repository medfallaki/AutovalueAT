import os

import requests
import streamlit as st

from autovalueat.config import REFERENCE_YEAR

PORT = os.getenv("PORT", "8000")
API_URL = os.getenv("API_URL", f"http://127.0.0.1:{PORT}").rstrip("/")

FUELS = {
    "Petrol": "benzin",
    "Diesel": "diesel",
    "Electric": "elektro",
    "Petrol hybrid": "elektro/benzin",
    "Diesel hybrid": "elektro/diesel",
    "LPG": "autogas (lpg)",
    "CNG": "erdgas (cng)",
}
TRANSMISSIONS = {
    "Automatic": "automatik",
    "Manual": "schaltgetriebe",
    "Semi-automatic": "halbautomatik",
}
SELLERS = {"Dealer": "dealer", "Private seller": "privateseller"}

st.set_page_config(page_title="AutoValueAT", page_icon="🚗")
st.title("🚗 AutoValueAT")
st.write("Estimate the value of a used car in Austria.")

with st.form("car_form"):
    brand = st.text_input("Brand", placeholder="Nissan")
    model = st.text_input("Model", placeholder="Qashqai")
    age = st.number_input(
        "Car age (years)", min_value=0,
        max_value=REFERENCE_YEAR - 1900, value=8, step=1
    )
    mileage = st.number_input(
        "Mileage (km)", min_value=0, value=120000, step=1000
    )
    with st.expander("Vehicle and seller details (optional)"):
        power = st.number_input(
            "Power (hp)", min_value=1, value=None, step=1, placeholder="e.g. 131"
        )
        fuel = st.selectbox("Fuel type", list(FUELS), index=None, placeholder="Unknown")
        transmission = st.selectbox(
            "Transmission", list(TRANSMISSIONS), index=None, placeholder="Unknown"
        )
        seller = st.selectbox(
            "Seller type", list(SELLERS), index=None, placeholder="Unknown"
        )
        city = st.text_input("Seller city", placeholder="e.g. Graz")
    submitted = st.form_submit_button("Predict price")

if submitted:
    if not brand.strip() or not model.strip():
        st.warning("Please enter the brand and model.")
    else:
        payload = {
            "make": brand.strip(),
            "model": model.strip(),
            "first_registration_year": REFERENCE_YEAR - int(age),
            "mileage_km": float(mileage),
        }
        details = {
            "power_hp": power,
            "fuel_type": FUELS.get(fuel),
            "transmission": TRANSMISSIONS.get(transmission),
            "seller_type": SELLERS.get(seller),
            "seller_city": city.strip() or None,
        }
        payload.update({key: value for key, value in details.items() if value is not None})
        try:
            with st.spinner("Estimating car price..."):
                response = requests.post(
                    f"{API_URL}/predict", json=payload, timeout=30
                )
                response.raise_for_status()
                price = float(response.json()["predicted_price"])
            st.metric("Estimated price", f"€{price:,.2f}")
            st.caption("Estimated asking price for a listing in Austria.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to FastAPI. Make sure the server is running.")
        except requests.exceptions.Timeout:
            st.error("The prediction request timed out. Please try again.")
        except requests.exceptions.HTTPError as error:
            st.error(f"Prediction failed (HTTP {error.response.status_code}).")
        except (requests.exceptions.RequestException, KeyError, ValueError, TypeError):
            st.error("Could not retrieve a valid prediction from the API.")
