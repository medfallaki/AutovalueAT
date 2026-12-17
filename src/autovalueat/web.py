"""Serve the price form and prediction API together on one public port."""
import streamlit as st

from autovalueat.api import create_api
from autovalueat.config import ROOT_DIR

dashboard = st.App(str(ROOT_DIR / "app.py"))
app = create_api(lifespan=dashboard.lifespan())
# Streamlit handles all remaining routes, including its WebSocket and static files.
app.mount("/", dashboard)
