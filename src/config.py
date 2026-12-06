"""Central configuration: paths, seeds and column definitions.

Every path is derived from the location of this file, so nothing is
machine-specific and the project runs the same on WSL, Linux, macOS or Windows.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REFERENCE_SAMPLE_PATH = MODELS_DIR / "reference_sample.csv"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

# File names the Kaggle dataset is usually distributed under.
TRAIN_FILE_CANDIDATES = ("Data_Train.xlsx", "Data_Train.csv")
TEST_FILE_CANDIDATES = ("Test_set.xlsx", "Test_set.csv")

# ----------------------------------------------------------------------------
# Reproducibility / experiment settings
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # held-out data, touched only for the final evaluation
CV_FOLDS = 5              # cross-validation folds used on the development split
SEARCH_CV_FOLDS = 3       # folds used inside RandomizedSearchCV (keeps CPU time sane)
SEARCH_ITERATIONS = 12    # random configurations tried per tuned model
N_MODELS_TO_TUNE = 3      # the most promising models (by CV MAE) get tuned

# ----------------------------------------------------------------------------
# Data schema
# ----------------------------------------------------------------------------
TARGET = "Price"

# Columns of the original Kaggle file that the pipeline consumes.
# "Route" is deliberately NOT here: a user cannot know the layover airports
# before choosing a flight (see the route ablation in the README).
RAW_FEATURE_COLUMNS = [
    "Airline",
    "Date_of_Journey",
    "Source",
    "Destination",
    "Dep_Time",
    "Arrival_Time",
    "Duration",
    "Total_Stops",
    "Additional_Info",
]
REQUIRED_TRAIN_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET]

# A record whose Duration disagrees with (Arrival - Departure) by more than this
# many minutes is treated as corrupt and removed from training.
DURATION_TOLERANCE_MINUTES = 30
# Shortest duration treated as physically plausible for a domestic flight (the
# shortest genuine non-stop flight in the data is 75 min; one corrupt row says "5m").
MIN_PLAUSIBLE_DURATION_MINUTES = 45
# Tolerance used when a *user* supplies departure, arrival and duration together.
USER_DURATION_TOLERANCE_MINUTES = 10

# Categories with fewer training rows than this are not offered in the web UI,
# because the model has too little evidence to say anything meaningful about them.
MIN_UI_SUPPORT = 10

# Brand display names (the dataset spells "Bengaluru" as "Banglore").
CITY_DISPLAY_NAMES = {"Banglore": "Bengaluru"}
