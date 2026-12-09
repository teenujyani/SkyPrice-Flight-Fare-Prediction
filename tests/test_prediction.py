"""Saved-model loading, input validation and prediction output."""
import math
from datetime import date, time

import pandas as pd
import pytest

from src import config
from src.predict import (
    FlightInput,
    InputValidationError,
    ModelNotFoundError,
    arrival_from_departure,
    explain_flight,
    load_metadata,
    load_model,
    predict_dataframe,
    predict_fare,
    to_raw_frame,
)

requires_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run `python -m src.train` first")


def sample_flight(**overrides) -> FlightInput:
    values = dict(airline="Jet Airways", source="Delhi", destination="Cochin", journey_date=date(2019, 5, 12),
                  departure_time=time(9, 30), duration_minutes=630, total_stops=1)
    values.update(overrides)
    return FlightInput(**values)


# ---------------------------------------------------------------- loading
def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python -m src.train"):
        load_model(str(tmp_path / "nope.joblib"))


@requires_model
def test_saved_model_loads_without_training_and_predicts():
    model = load_model()
    assert hasattr(model, "predict")
    assert load_model() is model                                   # cached, not reloaded


@requires_model
def test_metadata_contains_what_the_app_needs():
    meta = load_metadata()
    assert {"model_name", "test_metrics", "ui", "versions"} <= set(meta)
    assert {"airlines", "cabins_by_airline", "routes", "date_window", "duration_range_minutes"} <= set(meta["ui"])
    assert meta["test_metrics"]["MAE"] > 0


# ---------------------------------------------------------------- prediction
@requires_model
def test_prediction_is_a_valid_positive_rupee_amount():
    fare = predict_fare(sample_flight())
    assert isinstance(fare, float) and math.isfinite(fare) and 1_000 < fare < 100_000


@requires_model
def test_prediction_is_deterministic():
    assert predict_fare(sample_flight()) == predict_fare(sample_flight())


@requires_model
def test_every_option_offered_by_the_app_is_predictable():
    ui = load_metadata()["ui"]
    count = 0
    for source, destinations in ui["routes"].items():
        for destination, route in destinations.items():
            for stops, duration in route["median_duration_by_stops"].items():
                flight = sample_flight(source=source, destination=destination, total_stops=int(stops),
                                       duration_minutes=int(duration))
                assert predict_fare(flight) > 0
                count += 1
    for airline, cabins in ui["cabins_by_airline"].items():
        for cabin in cabins:
            assert predict_fare(sample_flight(airline=airline, cabin_class=cabin)) > 0
            count += 1
    assert count > 10


@requires_model
def test_batch_prediction_on_kaggle_format_rows():
    rows = pd.read_csv(config.REFERENCE_SAMPLE_PATH).head(25)
    result = predict_dataframe(rows)
    assert len(result) == 25 and (result > 0).all()
    with pytest.raises(InputValidationError):
        predict_dataframe(rows.drop(columns=["Duration"]))


@requires_model
def test_explanation_covers_every_user_input():
    effects = explain_flight(sample_flight())
    assert effects is not None and len(effects) == 8
    assert {"input", "effect_inr"} <= set(effects.columns)


# ---------------------------------------------------------------- raw record
def test_raw_record_matches_kaggle_format():
    raw = to_raw_frame(sample_flight(airline="Jet Airways", cabin_class="Business", total_stops=0, duration_minutes=170,
                                     departure_time=time(22, 20)))
    row = raw.iloc[0]
    assert row["Airline"] == "Jet Airways Business" and row["Total_Stops"] == "non-stop"
    assert row["Date_of_Journey"] == "12/05/2019" and row["Dep_Time"] == "22:20"
    assert row["Duration"] == "2h 50m" and row["Arrival_Time"] == "01:10"
    assert list(raw.columns) == config.RAW_FEATURE_COLUMNS


def test_arrival_wraps_past_midnight():
    assert arrival_from_departure(time(23, 30), 90) == time(1, 0)


# ---------------------------------------------------------------- invalid input
@requires_model
@pytest.mark.parametrize("overrides, fragment", [
    ({"airline": "Imaginary Air"}, "Unsupported airline"),
    ({"cabin_class": "Business", "airline": "IndiGo"}, "no 'Business' fares"),
    ({"destination": "Banglore"}, "No flights from Delhi"),
    ({"source": "Atlantis"}, "Unsupported source"),
    ({"total_stops": 4}, "stop flights on this route"),
    ({"journey_date": date(2025, 1, 1)}, "Journey date must be between"),
    ({"duration_minutes": 5}, "Duration must be between"),
    ({"duration_minutes": 10_000}, "Duration must be between"),
    ({"additional_info": "Free champagne"}, "Unknown additional info"),
    ({"arrival_time": time(3, 0)}, "does not match departure"),
])
def test_invalid_inputs_are_rejected_with_clear_messages(overrides, fragment):
    with pytest.raises(InputValidationError) as error:
        predict_fare(sample_flight(**overrides))
    assert any(fragment in message for message in error.value.errors)


@requires_model
def test_all_problems_are_reported_together():
    with pytest.raises(InputValidationError) as error:
        predict_fare(sample_flight(airline="Nope", journey_date=date(2030, 1, 1), duration_minutes=1))
    assert len(error.value.errors) >= 3


@requires_model
def test_consistent_user_supplied_arrival_is_accepted():
    flight = sample_flight(duration_minutes=630, departure_time=time(9, 30), arrival_time=time(20, 0))
    assert predict_fare(flight) > 0
