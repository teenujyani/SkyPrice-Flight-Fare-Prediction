"""Inference: validate user inputs, build a raw record, run the saved pipeline.

Command line::

    python -m src.predict                       # predict one demo flight
    python -m src.predict --file data/raw/Test_set.xlsx   # batch predictions
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.data_loader import load_raw_data
from src.explain import explain_prediction


class ModelNotFoundError(FileNotFoundError):
    """The trained model (or its metadata) has not been created yet."""


class InputValidationError(ValueError):
    """The flight details are invalid; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass(frozen=True)
class FlightInput:
    """What a user can realistically tell us about a flight before booking it."""

    airline: str                      # carrier only, e.g. "Jet Airways"
    source: str                       # dataset spelling, e.g. "Banglore"
    destination: str
    journey_date: date
    departure_time: time
    duration_minutes: int
    total_stops: int
    cabin_class: str = "Economy"      # Economy / Premium economy / Business
    additional_info: str = "No info"
    arrival_time: time | None = None  # optional: derived from departure + duration when omitted


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@lru_cache(maxsize=2)
def load_model(path: str | None = None):
    """Load the saved pipeline once per process (cached)."""
    model_path = Path(path) if path else config.MODEL_PATH
    if not model_path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at {model_path}. Train it first with:  python -m src.train"
        )
    return joblib.load(model_path)


def load_metadata(path: str | Path | None = None) -> dict:
    meta_path = Path(path) if path else config.METADATA_PATH
    if not meta_path.exists():
        raise ModelNotFoundError(f"Model metadata not found at {meta_path}. Train the model first: python -m src.train")
    return json.loads(meta_path.read_text())


def environment_warning(metadata: dict) -> str | None:
    """Warn if scikit-learn differs from the version the model was trained with."""
    import sklearn

    trained = metadata.get("versions", {}).get("scikit-learn")
    if trained and trained != sklearn.__version__:
        return (f"The model was trained with scikit-learn {trained} but {sklearn.__version__} is installed. "
                f"Predictions may be unreliable; retrain with `python -m src.train`.")
    return None


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
def arrival_from_departure(departure: time, duration_minutes: int) -> time:
    total = (departure.hour * 60 + departure.minute + duration_minutes) % 1440
    return time(total // 60, total % 60)


def validate_flight_input(flight: FlightInput, metadata: dict | None = None) -> None:
    """Raise :class:`InputValidationError` listing every problem with the input.

    Choices are checked against what the training data actually contains, so the
    app never silently extrapolates to an airline, city pair or date range the
    model has never seen.
    """
    ui = (metadata or load_metadata())["ui"]
    errors: list[str] = []

    if flight.airline not in ui["airlines"]:
        errors.append(f"Unsupported airline '{flight.airline}'. Choose one of: {sorted(ui['airlines'])}")
    else:
        cabins = ui["cabins_by_airline"].get(flight.airline, {})
        if flight.cabin_class not in cabins:
            errors.append(f"{flight.airline} has no '{flight.cabin_class}' fares in the data. Available: {sorted(cabins)}")

    routes = ui["routes"]
    route = routes.get(flight.source, {}).get(flight.destination)
    if flight.source not in routes:
        errors.append(f"Unsupported source city '{flight.source}'. Choose one of: {sorted(routes)}")
    elif route is None:
        errors.append(f"No flights from {flight.source} to {flight.destination} in the data. "
                      f"Destinations from {flight.source}: {sorted(routes[flight.source])}")

    if not isinstance(flight.total_stops, int) or isinstance(flight.total_stops, bool):
        errors.append("Number of stops must be a whole number.")
    elif route is not None and str(flight.total_stops) not in {str(s) for s in route["stops"]}:
        errors.append(f"No {flight.total_stops}-stop flights on this route in the data. "
                      f"Available stop counts: {sorted(int(s) for s in route['stops'])}")

    if not isinstance(flight.journey_date, date):
        errors.append("Journey date must be a date.")
    else:
        low = date.fromisoformat(ui["date_window"]["min"])
        high = date.fromisoformat(ui["date_window"]["max"])
        if not low <= flight.journey_date <= high:
            errors.append(f"Journey date must be between {low:%d %b %Y} and {high:%d %b %Y}, the period covered by the training data.")

    low_d, high_d = ui["duration_range_minutes"]
    if not isinstance(flight.duration_minutes, int) or isinstance(flight.duration_minutes, bool):
        errors.append("Duration must be a whole number of minutes.")
    elif not low_d <= flight.duration_minutes <= high_d:
        errors.append(f"Duration must be between {low_d} and {high_d} minutes (seen in the training data).")

    if not isinstance(flight.departure_time, time):
        errors.append("Departure time must be a time.")
    elif flight.arrival_time is not None and isinstance(flight.duration_minutes, int):
        expected = arrival_from_departure(flight.departure_time, flight.duration_minutes)
        gap = abs((flight.arrival_time.hour * 60 + flight.arrival_time.minute) - (expected.hour * 60 + expected.minute))
        gap = min(gap, 1440 - gap)
        if gap > config.USER_DURATION_TOLERANCE_MINUTES:
            errors.append(f"Arrival time {flight.arrival_time:%H:%M} does not match departure {flight.departure_time:%H:%M} "
                          f"+ duration {flight.duration_minutes // 60}h {flight.duration_minutes % 60}m (expected about {expected:%H:%M}).")

    if flight.additional_info not in ui["additional_info_options"]:
        errors.append(f"Unknown additional info '{flight.additional_info}'. Choose one of: {ui['additional_info_options']}")

    if errors:
        raise InputValidationError(errors)


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def to_raw_frame(flight: FlightInput) -> pd.DataFrame:
    """Express user inputs in the Kaggle raw format the saved pipeline expects."""
    airline_label = flight.airline if flight.cabin_class == "Economy" else f"{flight.airline} {flight.cabin_class}"
    arrival = flight.arrival_time or arrival_from_departure(flight.departure_time, flight.duration_minutes)
    stops = "non-stop" if flight.total_stops == 0 else f"{flight.total_stops} stop" + ("s" if flight.total_stops > 1 else "")
    hours, minutes = divmod(flight.duration_minutes, 60)
    return pd.DataFrame([{
        "Airline": airline_label,
        "Date_of_Journey": flight.journey_date.strftime("%d/%m/%Y"),
        "Source": flight.source,
        "Destination": flight.destination,
        "Dep_Time": flight.departure_time.strftime("%H:%M"),
        "Arrival_Time": arrival.strftime("%H:%M"),
        "Duration": f"{hours}h {minutes}m",
        "Total_Stops": stops,
        "Additional_Info": flight.additional_info,
    }])[config.RAW_FEATURE_COLUMNS]


def predict_fare(flight: FlightInput, model=None, metadata: dict | None = None) -> float:
    """Validated point estimate of the fare in INR (rounded to the nearest rupee)."""
    metadata = metadata or load_metadata()
    validate_flight_input(flight, metadata)
    model = model or load_model()
    value = float(model.predict(to_raw_frame(flight))[0])
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Model returned an invalid fare ({value}).")
    return float(round(value))


def explain_flight(flight: FlightInput, model=None) -> pd.DataFrame | None:
    """Per-input effects for one flight, or None if the reference sample is missing."""
    if not config.REFERENCE_SAMPLE_PATH.exists():
        return None
    reference = pd.read_csv(config.REFERENCE_SAMPLE_PATH)
    return explain_prediction(model or load_model(), to_raw_frame(flight), reference)


def predict_dataframe(raw: pd.DataFrame, model=None) -> pd.Series:
    """Batch predictions for Kaggle-format rows (e.g. Test_set.xlsx; Price not required)."""
    missing = [c for c in config.RAW_FEATURE_COLUMNS if c not in raw.columns]
    if missing:
        raise InputValidationError([f"Missing required columns: {missing}"])
    model = model or load_model()
    return pd.Series(model.predict(raw[config.RAW_FEATURE_COLUMNS]), index=raw.index, name="Predicted_Price")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict flight fares with the saved SkyPrice model.")
    parser.add_argument("--file", type=Path, help="Kaggle-format .xlsx/.csv to predict (no Price column needed)")
    parser.add_argument("--out", type=Path, default=config.REPORTS_DIR / "predictions.csv")
    args = parser.parse_args()

    if args.file:
        raw = load_raw_data(args.file, require_target=False)
        result = raw.assign(Predicted_Price=predict_dataframe(raw).round(0))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=False)
        print(f"Wrote {len(result)} PREDICTIONS (not ground truth) to {args.out}")
        return

    demo = FlightInput(airline="IndiGo", source="Banglore", destination="New Delhi", journey_date=date(2019, 5, 12),
                       departure_time=time(6, 0), duration_minutes=170, total_stops=0)
    print(f"Demo flight {demo.source} -> {demo.destination} on {demo.journey_date}: ₹{predict_fare(demo):,.0f}")


if __name__ == "__main__":
    main()
