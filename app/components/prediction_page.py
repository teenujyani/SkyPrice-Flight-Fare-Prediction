"""Home page: flight form -> fare estimate -> plain-language explanation."""
from __future__ import annotations

from datetime import date, time

import pandas as pd
import streamlit as st

from src import config
from src.explain import summarize_effects
from src.predict import (
    FlightInput,
    InputValidationError,
    arrival_from_departure,
    explain_flight,
    predict_fare,
)

from . import theme

LOW_SUPPORT = 30   # fewer matching training flights than this => show a caution


def city_label(city: str) -> str:
    return config.CITY_DISPLAY_NAMES.get(city, city)


def stops_label(count: int) -> str:
    return "Non-stop" if count == 0 else f"{count} stop" + ("s" if count > 1 else "")


def render(model, metadata: dict) -> None:
    ui = metadata["ui"]
    theme.hero("✈️ SkyPrice", "Smarter Flight Fare Estimation")

    form_col, result_col = st.columns([1.1, 1])
    with form_col:
        flight, cautions = _flight_form(ui)
        estimate = st.button("Estimate fare", type="primary")

    if estimate:
        _run_prediction(flight, model, metadata)

    with result_col:
        for message in cautions:
            st.warning(message)
        _show_result(metadata)


# ----------------------------------------------------------------------------
def _flight_form(ui: dict) -> tuple[FlightInput, list[str]]:
    cautions: list[str] = []
    st.subheader("Flight details")

    airline = st.selectbox("Airline", list(ui["airlines"]), key="airline")
    cabins = ui["cabins_by_airline"][airline]
    cabin = st.selectbox("Cabin class", list(cabins), key=f"cabin_{airline}",
                         format_func=lambda c: c if cabins[c] >= LOW_SUPPORT else f"{c} (only {cabins[c]} flights in data)")
    if cabins[cabin] < LOW_SUPPORT:
        cautions.append(f"{airline} {cabin} has only {cabins[cabin]} flights in the training data, so this estimate is rough.")

    left, right = st.columns(2)
    source = left.selectbox("From", list(ui["routes"]), format_func=city_label, key="source")
    destination = right.selectbox("To", list(ui["routes"][source]), format_func=city_label, key=f"destination_{source}")
    if source == "Banglore":
        st.caption("The dataset lists 'Delhi' and 'New Delhi' as separate destinations with different fare patterns.")
    route = ui["routes"][source][destination]

    stop_options = sorted(int(s) for s in route["stops"])
    stops = st.selectbox("Number of stops", stop_options, format_func=stops_label, key=f"stops_{source}_{destination}")
    if route["stops"][str(stops)] < LOW_SUPPORT:
        cautions.append(f"Only {route['stops'][str(stops)]} flights with this route and stop count exist in the training data.")

    window_low = date.fromisoformat(ui["date_window"]["min"])
    window_high = date.fromisoformat(ui["date_window"]["max"])
    journey_date = st.date_input("Journey date", value=window_low + (window_high - window_low) / 2,
                                 min_value=window_low, max_value=window_high, key="journey_date")
    st.caption(f"The training data covers {window_low:%d %b} – {window_high:%d %b %Y}, so only this window can be estimated.")
    if journey_date.isoformat() not in ui["known_dates"]:
        cautions.append("No flights on this exact date exist in the training data; the estimate interpolates from nearby dates.")

    departure = st.time_input("Departure time", value=time(9, 0), step=300, key="departure_time")

    default_minutes = int(route["median_duration_by_stops"][str(stops)])
    hours_col, minutes_col = st.columns(2)
    duration_key = f"{source}_{destination}_{stops}"      # new route/stops => new typical default
    hours = hours_col.number_input("Duration – hours", 0, 60, value=default_minutes // 60, key=f"hours_{duration_key}")
    minutes = minutes_col.number_input("Duration – minutes", 0, 59, value=default_minutes % 60, step=5, key=f"minutes_{duration_key}")
    duration_minutes = int(hours) * 60 + int(minutes)

    auto_arrival = st.checkbox("Calculate arrival time from departure + duration", value=True, key="auto_arrival")
    expected_arrival = arrival_from_departure(departure, duration_minutes)
    if auto_arrival:
        days_later = (departure.hour * 60 + departure.minute + duration_minutes) // 1440
        st.caption(f"Arrival: **{expected_arrival:%H:%M}**" + (f" (+{days_later} day)" if days_later else ""))
        arrival = None
    else:
        arrival = st.time_input("Arrival time", value=expected_arrival, step=300, key=f"arrival_{duration_key}")

    additional_info = st.selectbox("Additional information", ui["additional_info_options"], key="additional_info")

    flight = FlightInput(airline=airline, source=source, destination=destination, journey_date=journey_date,
                         departure_time=departure, duration_minutes=duration_minutes, total_stops=int(stops),
                         cabin_class=cabin, additional_info=additional_info, arrival_time=arrival)
    return flight, cautions


def _run_prediction(flight: FlightInput, model, metadata: dict) -> None:
    try:
        fare = predict_fare(flight, model=model, metadata=metadata)
    except InputValidationError as error:
        st.session_state["result"] = {"errors": error.errors}
        return
    except Exception as error:  # noqa: BLE001 - show any unexpected failure instead of crashing the app
        st.session_state["result"] = {"errors": [f"Unexpected error while predicting: {error}"]}
        return
    with st.spinner("Working out what drives this estimate…"):
        effects = explain_flight(flight, model=model)
    st.session_state["result"] = {"fare": fare, "flight": flight, "effects": effects}


def _show_result(metadata: dict) -> None:
    result = st.session_state.get("result")
    if result is None:
        theme.card('<div class="sp-placeholder">Enter the flight details and press <b>Estimate fare</b>.</div>')
        return
    if "errors" in result:
        st.error("Please fix the following:")
        for message in result["errors"]:
            st.markdown(f"- {message}")
        return

    flight: FlightInput = result["flight"]
    mae = metadata["test_metrics"]["MAE"]
    st.markdown(
        f'<div class="sp-result"><div class="sp-result-label">Estimated fare</div>'
        f'<div class="sp-result-value">{theme.inr(result["fare"])}</div>'
        f'<div class="sp-result-note">On flights the model had not seen, estimates were off by about {theme.inr(mae)} on average (MAE).</div></div>',
        unsafe_allow_html=True,
    )

    summary = pd.DataFrame({
        "Detail": ["Route", "Airline", "Date", "Departure → arrival", "Duration", "Stops", "Additional info"],
        "Value": [
            f"{city_label(flight.source)} → {city_label(flight.destination)}",
            f"{flight.airline} ({flight.cabin_class})",
            f"{flight.journey_date:%a, %d %b %Y}",
            f"{flight.departure_time:%H:%M} → {(flight.arrival_time or arrival_from_departure(flight.departure_time, flight.duration_minutes)):%H:%M}",
            f"{flight.duration_minutes // 60}h {flight.duration_minutes % 60}m",
            stops_label(flight.total_stops),
            flight.additional_info,
        ],
    }).set_index("Detail")
    st.markdown("**Your flight**")
    st.table(summary)

    effects = result["effects"]
    if effects is not None:
        st.markdown("**Why this estimate?**")
        for sentence in summarize_effects(effects):
            st.markdown(f"- {sentence}")
        with st.expander("All input effects (₹, approximate)"):
            st.bar_chart(effects.set_index("input")["effect_inr"])
            st.caption("One-at-a-time effects versus typical dataset flights; inputs interact, so they do not add up exactly.")

    st.info("This is an **estimate based on historical 2019 training data**, not a live airline quote or a guaranteed future ticket price.")
