"""Feature engineering for raw Kaggle-format flight records.

The central piece is :class:`FlightFeatureEngineer`, a stateless scikit-learn
transformer. Because it is the FIRST step of the saved pipeline, the pipeline
accepts raw records (``Date_of_Journey="24/03/2019"``, ``Duration="2h 50m"`` ...)
and training and inference are guaranteed to share one code path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import RAW_FEATURE_COLUMNS

# ----------------------------------------------------------------------------
# Output schema
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "Journey_Day",
    "Journey_Month",
    "Journey_Weekday",      # 0 = Monday ... 6 = Sunday
    "Dep_Hour",
    "Dep_Minute",
    "Arrival_Hour",
    "Arrival_Minute",
    "Duration_Minutes",
    "Total_Stops",
    "Arrival_Day_Offset",   # how many midnights the flight crosses
]
CATEGORICAL_FEATURES = [
    "Airline_Name",
    "Cabin_Class",
    "Source",
    "Destination",
    "Additional_Info",
]
ROUTE_FEATURE = "Route"

CABIN_ECONOMY = "Economy"
CABIN_PREMIUM = "Premium economy"
CABIN_BUSINESS = "Business"

INFO_NO_INFO = "No info"
INFO_NO_MEAL = "In-flight meal not included"
INFO_NO_BAGGAGE = "No check-in baggage included"
INFO_OTHER = "Other notes"
ADDITIONAL_INFO_OPTIONS = [INFO_NO_INFO, INFO_NO_MEAL, INFO_NO_BAGGAGE, INFO_OTHER]


# ----------------------------------------------------------------------------
# Parsing helpers (vectorised; unparsable values become NaN, never crash)
# ----------------------------------------------------------------------------
def parse_duration_minutes(duration: pd.Series) -> pd.Series:
    """'2h 50m' -> 170, '19h' -> 1140, '5m' -> 5, anything else -> NaN."""
    text = duration.astype("string").str.strip()
    hours = pd.to_numeric(text.str.extract(r"(\d+)\s*h", expand=False), errors="coerce")
    minutes = pd.to_numeric(text.str.extract(r"(\d+)\s*m", expand=False), errors="coerce")
    total = hours.fillna(0) * 60 + minutes.fillna(0)
    has_any_part = hours.notna() | minutes.notna()
    return total.where(has_any_part).astype("float64")


def parse_clock(clock: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Extract (hour, minute) from '22:20' or '01:10 22 Mar'.

    Kaggle's Arrival_Time appends the arrival date when the flight lands on a
    later day; only the clock part is used here.
    """
    text = clock.astype("string").str.strip()
    parts = text.str.extract(r"^(\d{1,2}):(\d{2})")
    hour = pd.to_numeric(parts[0], errors="coerce")
    minute = pd.to_numeric(parts[1], errors="coerce")
    valid = hour.between(0, 23) & minute.between(0, 59)
    return hour.where(valid).astype("float64"), minute.where(valid).astype("float64")


def parse_total_stops(stops: pd.Series) -> pd.Series:
    """'non-stop' -> 0, '1 stop' -> 1, '2 stops' -> 2 ... ; missing stays NaN."""
    text = stops.astype("string").str.strip().str.lower()
    numeric = pd.to_numeric(text.str.extract(r"(\d+)", expand=False), errors="coerce")
    numeric = numeric.where(~text.str.contains("non", na=False), 0)
    return numeric.astype("float64")


def parse_journey_date(date: pd.Series) -> pd.Series:
    """'1/05/2019' or '24/03/2019' (day first) -> Timestamp, invalid -> NaT."""
    return pd.to_datetime(date.astype("string").str.strip(), format="%d/%m/%Y", errors="coerce")


def split_airline_and_cabin(airline: pd.Series, additional_info: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Separate the carrier from the cabin class.

    Kaggle encodes cabin inside the airline label ('Jet Airways Business',
    'Vistara Premium economy') and, for a few rows, inside Additional_Info
    ('Business class'). Splitting them gives the model one clean carrier
    feature and one clean cabin feature instead of sparse combined labels.
    """
    name = airline.astype("string").str.strip().fillna("Unknown")
    info = additional_info.astype("string").str.strip().str.lower()

    is_business = (name.str.endswith(" Business") | (info == "business class")).fillna(False).astype(bool)
    is_premium = name.str.endswith(" Premium economy").fillna(False).astype(bool)

    brand = name.str.replace(r"\s+(Business|Premium economy)$", "", regex=True)
    cabin = np.select([is_business.to_numpy(), is_premium.to_numpy()], [CABIN_BUSINESS, CABIN_PREMIUM], CABIN_ECONOMY)
    return brand.astype(object), pd.Series(cabin, index=airline.index, dtype=object)


def clean_additional_info(additional_info: pd.Series) -> pd.Series:
    """Normalise spelling and merge the extremely sparse notes.

    * 'No info' / 'No Info' / missing  -> 'No info'
    * 'Business class'                 -> 'No info' (already captured as Cabin_Class)
    * layover / change airports / red-eye notes (29 of ~10.5k rows) -> 'Other notes'
    """
    text = additional_info.astype("string").str.strip().str.lower()
    def mask(condition: pd.Series) -> np.ndarray:
        return condition.fillna(False).to_numpy(dtype=bool)   # NA-safe boolean array

    cleaned = np.select(
        [
            text.isna().to_numpy(dtype=bool) | mask(text.isin(["no info", "business class"])),
            mask(text == "in-flight meal not included"),
            mask(text == "no check-in baggage included"),
        ],
        [INFO_NO_INFO, INFO_NO_MEAL, INFO_NO_BAGGAGE],
        INFO_OTHER,
    )
    return pd.Series(cleaned, index=additional_info.index, dtype=object)


def _as_object_with_nan(series: pd.Series) -> pd.Series:
    """Stripped text as plain object dtype, with missing values as np.nan.

    pandas' string dtype uses pd.NA, which scikit-learn's imputers cannot handle.
    """
    text = series.astype("string").str.strip()
    return text.astype(object).where(text.notna(), np.nan)


def expected_duration_from_clock(dep_hour, dep_minute, arr_hour, arr_minute) -> pd.Series:
    """Minutes between departure and arrival clock times, modulo 24 h.

    Used only for data validation (not as a model feature): duration modulo a
    day must match this value for a consistent record.
    """
    return ((arr_hour * 60 + arr_minute) - (dep_hour * 60 + dep_minute)) % 1440


# ----------------------------------------------------------------------------
# The transformer
# ----------------------------------------------------------------------------
class FlightFeatureEngineer(TransformerMixin, BaseEstimator):
    """Turn raw Kaggle-format flight rows into model-ready columns.

    The transformer is stateless (nothing is learned from data), therefore it
    cannot leak information from validation/test folds.

    Parameters
    ----------
    include_route : bool, default=False
        Also pass the raw ``Route`` string through as a categorical feature.
        Only used for the route ablation experiment; the production model
        excludes it because users cannot supply it.
    """

    def __init__(self, include_route: bool = False):
        self.include_route = include_route

    def fit(self, X, y=None):
        self._check_columns(X)
        self.n_features_in_ = len(RAW_FEATURE_COLUMNS)
        return self

    def _check_columns(self, X) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FlightFeatureEngineer expects a pandas DataFrame of raw flight records.")
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

    def transform(self, X):
        self._check_columns(X)
        out = pd.DataFrame(index=X.index)

        # --- date features -------------------------------------------------
        journey_date = parse_journey_date(X["Date_of_Journey"])
        out["Journey_Day"] = journey_date.dt.day.astype("float64")
        out["Journey_Month"] = journey_date.dt.month.astype("float64")
        out["Journey_Weekday"] = journey_date.dt.weekday.astype("float64")

        # --- clock features ------------------------------------------------
        dep_hour, dep_minute = parse_clock(X["Dep_Time"])
        arr_hour, arr_minute = parse_clock(X["Arrival_Time"])
        out["Dep_Hour"], out["Dep_Minute"] = dep_hour, dep_minute
        out["Arrival_Hour"], out["Arrival_Minute"] = arr_hour, arr_minute

        # --- duration, stops, midnight crossings ----------------------------
        out["Duration_Minutes"] = parse_duration_minutes(X["Duration"])
        out["Total_Stops"] = parse_total_stops(X["Total_Stops"])
        out["Arrival_Day_Offset"] = ((dep_hour * 60 + dep_minute + out["Duration_Minutes"]) // 1440).astype("float64")

        # --- categorical features -----------------------------------------
        brand, cabin = split_airline_and_cabin(X["Airline"], X["Additional_Info"])
        out["Airline_Name"] = brand
        out["Cabin_Class"] = cabin
        out["Source"] = _as_object_with_nan(X["Source"])
        out["Destination"] = _as_object_with_nan(X["Destination"])
        out["Additional_Info"] = clean_additional_info(X["Additional_Info"])

        columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if self.include_route:
            route = X["Route"] if "Route" in X.columns else pd.Series(np.nan, index=X.index)
            out[ROUTE_FEATURE] = _as_object_with_nan(route)
            columns = columns + [ROUTE_FEATURE]
        return out[columns]

    def get_feature_names_out(self, input_features=None):
        names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        if self.include_route:
            names = names + [ROUTE_FEATURE]
        return np.asarray(names, dtype=object)
