"""Dataset loading, schema validation, auditing and cleaning."""
import pandas as pd
import pytest

from src import config
from src.data_loader import (
    DataValidationError,
    audit_data,
    clean_training_data,
    find_dataset_file,
    load_raw_data,
    validate_schema,
)
from tests.helpers import make_raw_frame


def test_missing_file_raises_helpful_error(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_raw_data(tmp_path / "does_not_exist.xlsx")
    with pytest.raises(DataValidationError, match="Data_Train.xlsx"):
        find_dataset_file(directory=tmp_path)


def test_unsupported_file_type_rejected(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("hello")
    with pytest.raises(DataValidationError, match="Unsupported"):
        load_raw_data(path)


def test_schema_validation_reports_missing_columns():
    frame = make_raw_frame().drop(columns=["Duration"])
    with pytest.raises(DataValidationError, match="Duration"):
        validate_schema(frame)


def test_target_not_required_for_unlabelled_data():
    unlabeled = make_raw_frame(with_price=False)
    validate_schema(unlabeled, require_target=False)       # must not raise
    with pytest.raises(DataValidationError, match="Price"):
        validate_schema(unlabeled, require_target=True)


def test_csv_round_trip(tmp_path):
    frame = make_raw_frame()
    path = tmp_path / "Data_Train.csv"
    frame.to_csv(path, index=False)
    assert len(load_raw_data(path)) == len(frame)


def test_cleaning_removes_duplicates_and_corrupt_rows_but_keeps_missing_stops():
    frame = make_raw_frame(20)
    duplicate = frame.iloc[[0]]
    bad_duration = frame.iloc[[1]].copy()
    bad_duration["Duration"] = "5m"                           # implausible AND inconsistent
    bad_arrival = frame.iloc[[2]].copy()
    bad_arrival["Arrival_Time"] = "03:33"
    bad_arrival["Dep_Time"] = "12:00"
    bad_arrival["Duration"] = "1h 15m"                        # arrival disagrees with duration
    missing_stops = frame.iloc[[3]].copy()
    missing_stops["Total_Stops"] = None
    missing_stops["Price"] = 1234                             # differs, so not a duplicate
    dirty = pd.concat([frame, duplicate, bad_duration, bad_arrival, missing_stops], ignore_index=True)

    clean, log = clean_training_data(dirty)
    assert log["dropped_exact_duplicates"] >= 1
    assert log["dropped_inconsistent_duration"] + log["dropped_implausibly_short_duration"] >= 2
    assert clean["Total_Stops"].isna().sum() == 1             # kept, imputed later inside the pipeline
    assert not clean.duplicated().any()
    assert (clean[config.TARGET] > 0).all()


def test_cleaning_drops_non_positive_prices():
    frame = make_raw_frame(10)
    frame.loc[0, "Price"] = 0
    frame.loc[1, "Price"] = None
    clean, log = clean_training_data(frame)
    assert log["dropped_missing_or_non_positive_price"] == 2
    assert len(clean) == 8


def test_audit_counts_missing_values_and_duplicates():
    frame = make_raw_frame(15)
    frame.loc[0, "Total_Stops"] = None
    frame = pd.concat([frame, frame.iloc[[5]]], ignore_index=True)
    report = audit_data(frame)
    assert report["n_rows"] == 16
    assert report["missing_values"]["Total_Stops"] == 1
    assert report["exact_duplicate_rows"] == 1
    assert report["price"]["min"] > 0


def test_real_dataset_schema_if_available():
    try:
        path = find_dataset_file()
    except DataValidationError:
        pytest.skip("Kaggle Data_Train.xlsx not present in data/raw/")
    frame = load_raw_data(path)
    assert len(frame) > 10_000
    assert (frame[config.TARGET] > 0).all()
