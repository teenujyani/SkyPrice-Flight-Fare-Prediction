"""Dataset Insights page: data-quality summary and EDA plots with their findings."""
from __future__ import annotations

import streamlit as st

from src import config

from . import theme


def render() -> None:
    theme.hero("Dataset insights", "What the historical data looks like and what was cleaned")

    quality = theme.load_json(config.REPORTS_DIR / "data_quality_report.json")
    if quality is None:
        st.warning("Data-quality report not found. Run `python -m src.data_loader`.")
    else:
        audit, cleaning = quality["audit"], quality["cleaning"]
        cols = st.columns(4)
        cols[0].metric("Raw rows", f"{audit['n_rows']:,}")
        cols[1].metric("Rows after cleaning", f"{cleaning['rows_out']:,}")
        cols[2].metric("Exact duplicates removed", cleaning["dropped_exact_duplicates"])
        cols[3].metric("Airlines / routes", f"{audit['unique_counts']['Airline']} / {audit['unique_counts']['Route']}")
        dates = audit["journey_date_range"]
        st.caption(f"Journey dates: {dates['min']} → {dates['max']} ({dates['n_distinct_dates']} distinct dates). "
                   f"Price range: {theme.inr(audit['price']['min'])} – {theme.inr(audit['price']['max'])}.")
        with st.expander("Data-quality details"):
            st.json({"cleaning": cleaning, "missing_values": audit["missing_values"],
                     "unparsable_values": audit["unparsable_values"], "notes": audit["notes"]})

    findings = theme.load_json(config.REPORTS_DIR / "eda_findings.json")
    if findings is None:
        st.warning("EDA findings not found. Run `python -m src.eda`.")
        return
    for item in findings:
        st.markdown(f"#### {item['title']}")
        theme.show_plot(item["file"])
        st.markdown(item["insight"])
        st.divider()
