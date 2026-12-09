"""About page."""
from __future__ import annotations

import streamlit as st

from . import theme


def render(metadata: dict) -> None:
    theme.hero("About SkyPrice", "An end-to-end machine-learning project for flight fare estimation")
    versions = metadata.get("versions", {})
    st.markdown(f"""
**What it does.** SkyPrice estimates the fare of an Indian domestic flight from airline, cabin, cities, date,
times, duration, stops and fare notes. The estimate comes from a **{metadata['model_name']}** model trained on
{metadata['cleaning_log']['rows_out']:,} historical flights from the public Kaggle *Flight Fare Prediction* dataset.

**How it was built.** Data audit and cleaning → exploratory analysis → feature engineering → comparison of nine
regression models with cross-validation → randomised hyper-parameter search → one-time evaluation on a held-out
test set → explainability. All preprocessing lives inside a single scikit-learn pipeline fitted on training data
only, so the app applies exactly the transformations used in training.

**Important limitations**
- The data are **historical fares from March–June 2019**. SkyPrice does *not* access live airline prices and
  cannot predict today's or any future ticket price; treat its output as a pattern-based estimate.
- Only the airlines, city pairs and stop counts present in the data can be selected; the app never extrapolates beyond them.
- Rare options (e.g. Business class, ~7 flights) rest on very little data and are therefore rough.
- Layover cities are not an input, although they would improve accuracy.

*Trained with scikit-learn {versions.get('scikit-learn', '?')}, pandas {versions.get('pandas', '?')}, Python {versions.get('python', '?')}
(trained {metadata.get('trained_at_utc', '?')}).*
""")
