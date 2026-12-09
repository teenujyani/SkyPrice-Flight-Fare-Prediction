"""SkyPrice - Streamlit entry point.  Run with:  streamlit run app/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable (for `src`) however the app is launched.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from components import about_page, dataset_page, model_page, prediction_page, theme  # noqa: E402
from src.predict import ModelNotFoundError, environment_warning, load_metadata, load_model  # noqa: E402

st.set_page_config(page_title="SkyPrice – Smarter Flight Fare Estimation", page_icon="✈️", layout="wide")
theme.inject_css()


@st.cache_resource(show_spinner="Loading trained model…")
def get_model():
    return load_model()


@st.cache_data
def get_metadata() -> dict:
    return load_metadata()


try:
    model, metadata = get_model(), get_metadata()
except ModelNotFoundError as error:
    st.error(f"**No trained model found.** {error}")
    st.code("python -m src.train", language="bash")
    st.stop()

PAGES = ["Predict fare", "Model insights", "Dataset insights", "About"]
with st.sidebar:
    st.markdown("### ✈️ SkyPrice")
    st.caption("Smarter Flight Fare Estimation")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Estimates are based on historical 2019 data, not live airline prices.")

warning = environment_warning(metadata)
if warning:
    st.warning(warning)

if page == "Predict fare":
    prediction_page.render(model, metadata)
elif page == "Model insights":
    model_page.render(metadata)
elif page == "Dataset insights":
    dataset_page.render()
else:
    about_page.render(metadata)
