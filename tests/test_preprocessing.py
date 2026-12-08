"""Feature engineering and the preprocessing pipeline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FlightFeatureEngineer,
    clean_additional_info,
    parse_clock,
    parse_duration_minutes,
    parse_total_stops,
    split_airline_and_cabin,
)
from src.preprocessing import build_pipeline
from tests.helpers import make_raw_frame


def test_duration_parsing_handles_all_formats():
    parsed = parse_duration_minutes(pd.Series(["2h 50m", "19h", "5m", "0h 45m", "garbage", None]))
    assert parsed.iloc[:4].tolist() == [170, 1140, 5, 45]
    assert parsed.iloc[4:].isna().all()


def test_clock_parsing_ignores_arrival_date_suffix():
    hour, minute = parse_clock(pd.Series(["22:20", "01:10 22 Mar", "25:99", None]))
    assert hour.iloc[:2].tolist() == [22, 1] and minute.iloc[:2].tolist() == [20, 10]
    assert hour.iloc[2:].isna().all()                          # invalid clock -> NaN, not a crash


def test_stops_parsing_and_missing_value():
    stops = parse_total_stops(pd.Series(["non-stop", "1 stop", "2 stops", "4 stops", None]))
    assert stops.iloc[:4].tolist() == [0, 1, 2, 4]
    assert np.isnan(stops.iloc[4])


def test_airline_and_cabin_are_separated():
    brand, cabin = split_airline_and_cabin(
        pd.Series(["Jet Airways Business", "Vistara Premium economy", "IndiGo", "Jet Airways"]),
        pd.Series(["No info", "No info", "No Info", "Business class"]),
    )
    assert brand.tolist() == ["Jet Airways", "Vistara", "IndiGo", "Jet Airways"]
    assert cabin.tolist() == ["Business", "Premium economy", "Economy", "Business"]


def test_additional_info_normalised_and_rare_notes_grouped():
    cleaned = clean_additional_info(pd.Series(
        ["No info", "No Info", None, "Business class", "In-flight meal not included",
         "No check-in baggage included", "1 Long layover", "Change airports"]))
    assert cleaned.tolist() == ["No info", "No info", "No info", "No info", "In-flight meal not included",
                                "No check-in baggage included", "Other notes", "Other notes"]


def test_engineered_features_for_known_row():
    raw = pd.DataFrame([{
        "Airline": "IndiGo", "Date_of_Journey": "24/03/2019", "Source": "Banglore", "Destination": "New Delhi",
        "Dep_Time": "22:20", "Arrival_Time": "01:10 22 Mar", "Duration": "2h 50m", "Total_Stops": "non-stop",
        "Additional_Info": "No info"}])
    row = FlightFeatureEngineer().fit_transform(raw).iloc[0]
    assert (row["Journey_Day"], row["Journey_Month"], row["Journey_Weekday"]) == (24, 3, 6)   # Sunday
    assert (row["Dep_Hour"], row["Dep_Minute"], row["Arrival_Hour"], row["Arrival_Minute"]) == (22, 20, 1, 10)
    assert row["Duration_Minutes"] == 170 and row["Total_Stops"] == 0
    assert row["Arrival_Day_Offset"] == 1                       # crosses midnight
    assert row["Cabin_Class"] == "Economy"


def test_output_schema_is_stable_and_route_is_excluded_by_default():
    features = FlightFeatureEngineer().fit_transform(make_raw_frame(10))
    assert list(features.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert "Route" not in features.columns


def test_missing_values_do_not_crash_and_become_nan():
    raw = make_raw_frame(5)
    raw.loc[0, "Total_Stops"] = None
    raw.loc[1, "Duration"] = "???"
    raw.loc[2, "Source"] = None
    features = FlightFeatureEngineer().fit_transform(raw)
    assert np.isnan(features.loc[0, "Total_Stops"]) and np.isnan(features.loc[1, "Duration_Minutes"])
    assert features.loc[2, "Source"] is np.nan or pd.isna(features.loc[2, "Source"])


def test_missing_input_column_raises():
    with pytest.raises(ValueError, match="Dep_Time"):
        FlightFeatureEngineer().fit_transform(make_raw_frame(5).drop(columns=["Dep_Time"]))


def test_feature_engineering_is_row_independent():
    """Stateless transformer: a row gets the same features alone or inside a batch (no leakage)."""
    raw = make_raw_frame(30)
    batch = FlightFeatureEngineer().fit_transform(raw)
    single = FlightFeatureEngineer().fit_transform(raw.iloc[[7]])
    pd.testing.assert_frame_equal(batch.iloc[[7]], single, check_dtype=False)


def test_pipeline_fits_predicts_and_survives_unseen_category_and_missing_stops():
    raw = make_raw_frame(120)
    train, test = raw.iloc[:90], raw.iloc[90:].copy()
    test.loc[test.index[0], "Airline"] = "Brand New Airways"      # never seen in training
    test.loc[test.index[1], "Total_Stops"] = None                # missing at inference
    pipe = build_pipeline(DecisionTreeRegressor(random_state=0)).fit(train.drop(columns="Price"), train["Price"])
    preds = pipe.predict(test.drop(columns="Price"))
    assert preds.shape == (30,) and np.isfinite(preds).all()


def test_imputer_statistics_come_from_training_data_only():
    train = make_raw_frame(40)
    train["Total_Stops"] = "1 stop"                               # train median stops = 1
    validation = make_raw_frame(10, seed=3)
    validation["Total_Stops"] = "2 stops"                         # must NOT influence the imputer
    pipe = build_pipeline(DummyRegressor()).fit(train.drop(columns="Price"), train["Price"])
    imputer = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
    stops_index = NUMERIC_FEATURES.index("Total_Stops")
    assert imputer.statistics_[stops_index] == 1
    pipe.predict(validation.drop(columns="Price"))
    assert imputer.statistics_[stops_index] == 1                  # predicting never refits


def test_log_target_pipeline_returns_positive_prices_in_rupee_scale():
    raw = make_raw_frame(100)
    pipe = build_pipeline(DecisionTreeRegressor(random_state=0), log_target=True)
    pipe.fit(raw.drop(columns="Price"), raw["Price"])
    preds = pipe.predict(raw.drop(columns="Price"))
    assert (preds > 100).all() and preds.max() < 100_000          # back-transformed, not log values
