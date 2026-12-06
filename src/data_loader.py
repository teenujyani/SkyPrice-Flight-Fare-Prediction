"""Loading, auditing and cleaning the Kaggle flight-fare data.

Run ``python -m src.data_loader`` to audit the raw file and write the cleaned
copy to ``data/processed/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.feature_engineering import (
    expected_duration_from_clock,
    parse_clock,
    parse_duration_minutes,
    parse_journey_date,
)


class DataValidationError(ValueError):
    """Raised when a dataset file is missing or does not have the expected schema."""


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def find_dataset_file(candidates=config.TRAIN_FILE_CANDIDATES, directory: Path = config.RAW_DATA_DIR) -> Path:
    for name in candidates:
        path = directory / name
        if path.exists():
            return path
    raise DataValidationError(
        f"Dataset not found. Download 'Data_Train.xlsx' from "
        f"https://www.kaggle.com/datasets/nikhilmittal/flight-fare-prediction-mh "
        f"and place it in: {directory}"
    )


def load_raw_data(path: str | Path | None = None, require_target: bool = True) -> pd.DataFrame:
    """Read the Kaggle file (.xlsx or .csv) and verify its schema."""
    path = Path(path) if path is not None else find_dataset_file()
    if not path.exists():
        raise DataValidationError(f"File not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise DataValidationError(f"Unsupported file type '{path.suffix}'. Use .xlsx or .csv")
    validate_schema(df, require_target=require_target)
    return df


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    required = config.REQUIRED_TRAIN_COLUMNS if require_target else config.RAW_FEATURE_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Dataset is missing required columns: {missing}")
    if len(df) == 0:
        raise DataValidationError("Dataset is empty.")


# ----------------------------------------------------------------------------
# Auditing
# ----------------------------------------------------------------------------
def find_inconsistent_duration_rows(df: pd.DataFrame, tolerance: int = config.DURATION_TOLERANCE_MINUTES) -> pd.Series:
    """Boolean mask: Duration disagrees with (Arrival - Departure) by > tolerance minutes.

    A flight's duration modulo 24 h must equal the gap between the two clock
    times, because both are local Indian time. Rows violating this are corrupt.
    """
    dep_h, dep_m = parse_clock(df["Dep_Time"])
    arr_h, arr_m = parse_clock(df["Arrival_Time"])
    duration = parse_duration_minutes(df["Duration"])
    expected = expected_duration_from_clock(dep_h, dep_m, arr_h, arr_m)
    gap = (duration % 1440 - expected).abs()
    gap = np.minimum(gap, 1440 - gap)           # circular distance on a 24 h clock
    return (gap > tolerance).fillna(False)


def find_implausible_duration_rows(df: pd.DataFrame) -> pd.Series:
    """Boolean mask: duration is shorter than any real domestic flight (e.g. '5m')."""
    duration = parse_duration_minutes(df["Duration"])
    return (duration < config.MIN_PLAUSIBLE_DURATION_MINUTES).fillna(False)


def audit_data(df: pd.DataFrame) -> dict:
    """Build the data-quality report (returned as a JSON-serialisable dict)."""
    price = df[config.TARGET]
    q1, q3 = price.quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    dates = parse_journey_date(df["Date_of_Journey"])

    categorical_summary = {
        col: df[col].value_counts(dropna=False).rename(index=str).to_dict()
        for col in ["Airline", "Source", "Destination", "Total_Stops", "Additional_Info"]
    }
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v > 0},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_counts": {c: int(df[c].nunique()) for c in df.columns},
        "categorical_value_counts": categorical_summary,
        "price": {
            "min": float(price.min()), "median": float(price.median()), "mean": float(price.mean()),
            "max": float(price.max()), "std": float(price.std()), "skewness": float(price.skew()),
            "non_positive_prices": int((price <= 0).sum()),
            "iqr_upper_fence": float(upper_fence),
            "n_outliers_above_fence": int((price > upper_fence).sum()),
        },
        "journey_date_range": {"min": str(dates.min().date()), "max": str(dates.max().date()),
                               "n_distinct_dates": int(dates.nunique()),
                               "months_covered": sorted(int(m) for m in dates.dt.month.dropna().unique())},
        "unparsable_values": {
            "Date_of_Journey": int(dates.isna().sum()),
            "Duration": int(parse_duration_minutes(df["Duration"]).isna().sum()),
        },
        "rows_with_inconsistent_duration": int(find_inconsistent_duration_rows(df).sum()),
        "rows_with_implausibly_short_duration": int(find_implausible_duration_rows(df).sum()),
        "notes": [
            "Delhi and New Delhi appear as separate destinations with different price profiles; kept separate.",
            "'No info' and 'No Info' are the same category spelled differently; merged during feature engineering.",
            "Source->Destination pairs are almost one-to-one, so Route adds little beyond Source, Destination and stops.",
            "Journey dates cover only March-June 2019: the model cannot learn seasonality outside this window.",
        ],
    }


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def clean_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove records that would corrupt training; return (clean_df, log).

    Order matters: duplicates are removed BEFORE any train/test split, otherwise
    identical rows could land on both sides of the split and inflate scores.
    """
    log = {"rows_in": int(len(df))}
    df = df.copy()

    before = len(df)
    df = df.dropna(subset=[config.TARGET])
    df = df[df[config.TARGET] > 0]
    log["dropped_missing_or_non_positive_price"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates()
    log["dropped_exact_duplicates"] = int(before - len(df))

    before = len(df)
    df = df[~find_inconsistent_duration_rows(df)]
    log["dropped_inconsistent_duration"] = int(before - len(df))

    before = len(df)
    df = df[~find_implausible_duration_rows(df)]
    log["dropped_implausibly_short_duration"] = int(before - len(df))

    # Rows with a missing Total_Stops (1 row in the Kaggle file) are KEPT: the
    # value is imputed inside the pipeline, using statistics from training folds only.
    log["rows_with_missing_total_stops_kept"] = int(df["Total_Stops"].isna().sum())
    log["rows_out"] = int(len(df))
    return df.reset_index(drop=True), log


def load_clean_training_data(path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Load the raw Kaggle training file and return (cleaned_df, cleaning_log)."""
    return clean_training_data(load_raw_data(path))


def split_dev_test(df: pd.DataFrame):
    """Reproducible development / held-out-test split (fixed seed).

    The test part is only ever used for the final evaluation. All model
    selection and tuning happens by cross-validation inside the development part.
    """
    from sklearn.model_selection import train_test_split

    # "Route" rides along ONLY so the route ablation can use it; the production
    # feature engineer ignores it unless include_route=True.
    extra = ["Route"] if "Route" in df.columns else []
    features = df[config.RAW_FEATURE_COLUMNS + extra]
    target = df[config.TARGET]
    return train_test_split(features, target, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def flight_group_key(features: pd.DataFrame) -> pd.Series:
    """Identify 'the same flight': carrier + date + city pair + departure time.

    Many rows share this key but differ in price (tickets sold at different
    times). Grouping by it lets us measure performance on flights the model has
    never seen at all, which is a stricter test than a random row split.
    """
    cols = ["Airline", "Date_of_Journey", "Source", "Destination", "Dep_Time"]
    return features[cols].astype(str).agg("|".join, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and clean the raw flight-fare dataset.")
    parser.add_argument("--data", type=Path, default=None, help="Path to Data_Train.xlsx/.csv")
    args = parser.parse_args()

    raw = load_raw_data(args.data)
    report = audit_data(raw)
    clean, log = clean_training_data(raw)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "data_quality_report.json").write_text(json.dumps({"audit": report, "cleaning": log}, indent=2))
    clean.to_csv(config.PROCESSED_DATA_DIR / "train_clean.csv", index=False)
    print(json.dumps({"cleaning": log, "missing": report["missing_values"]}, indent=2))
    print(f"Wrote {config.REPORTS_DIR / 'data_quality_report.json'} and processed/train_clean.csv")


if __name__ == "__main__":
    main()
