"""Look and feel: CSS, hero banner and small HTML helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config

CSS = """
<style>
.block-container { padding-top: 1.6rem; max-width: 1180px; }
.sp-hero {
    background: linear-gradient(120deg, #0B1F3A 0%, #1F4FA8 60%, #1F6FEB 100%);
    border-radius: 18px; padding: 1.6rem 2rem; color: #FFFFFF; margin-bottom: 1.2rem;
}
.sp-hero h1 { color: #FFFFFF; margin: 0; font-size: 2.1rem; letter-spacing: -0.5px; }
.sp-hero p { color: #D6E4FF; margin: .35rem 0 0 0; font-size: 1.05rem; }
.sp-card {
    background: #FFFFFF; border: 1px solid #E2E8F5; border-radius: 16px; padding: 1.1rem 1.3rem;
    box-shadow: 0 2px 10px rgba(11, 31, 58, 0.05); margin-bottom: 1rem;
}
.sp-result {
    background: linear-gradient(135deg, #FFFFFF 0%, #EAF2FF 100%); border: 1px solid #BFD6FF;
    border-radius: 18px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
}
.sp-result-label { color: #4A5B78; font-size: .9rem; text-transform: uppercase; letter-spacing: .08em; }
.sp-result-value { color: #0B1F3A; font-size: 3rem; font-weight: 750; line-height: 1.15; }
.sp-result-note { color: #4A5B78; font-size: .92rem; margin-top: .3rem; }
.sp-pill {
    display: inline-block; background: #E8F1FF; color: #1F4FA8; border-radius: 999px;
    padding: .15rem .7rem; font-size: .8rem; margin-right: .35rem;
}
.sp-placeholder { color: #4A5B78; text-align: center; padding: 2.4rem 1rem; }
.sp-muted { color: #4A5B78; font-size: .9rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="sp-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(html: str) -> None:
    st.markdown(f'<div class="sp-card">{html}</div>', unsafe_allow_html=True)


def inr(value: float) -> str:
    return f"₹{value:,.0f}"


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def show_plot(name: str, caption: str | None = None) -> None:
    """Display a saved plot, or a clear notice if it has not been generated yet."""
    path = config.PLOTS_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Plot `{name}` not found. Generate it with `python -m src.train` / `python -m src.eda`.")
