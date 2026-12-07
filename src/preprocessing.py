"""Preprocessing + model pipeline construction.

Everything that *learns* from data (imputation statistics, scaling, one-hot
categories) lives inside the scikit-learn Pipeline, so it is re-fitted on the
training part of every cross-validation fold and never sees validation data.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ROUTE_FEATURE,
    FlightFeatureEngineer,
)


def build_preprocessor(scale_numeric: bool = False, include_route: bool = False) -> ColumnTransformer:
    """Impute (+ optionally scale) numeric columns; impute + one-hot categorical ones.

    * Tree models do not need scaling, so ``scale_numeric`` is only switched on
      for linear models.
    * ``handle_unknown="ignore"`` makes the pipeline robust to a category that
      was never seen in training (it gets an all-zero one-hot row).
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_columns = CATEGORICAL_FEATURES + ([ROUTE_FEATURE] if include_route else [])
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", Pipeline(categorical_steps), categorical_columns),
        ],
        remainder="drop",
    )


def build_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = False,
    log_target: bool = False,
    include_route: bool = False,
):
    """raw records -> features -> preprocessing -> model (-> inverse target transform).

    With ``log_target=True`` the model is trained on log(1 + price) and its
    predictions are transformed back to rupees, which often helps with the
    right-skewed price distribution.
    """
    pipeline = Pipeline(
        steps=[
            ("features", FlightFeatureEngineer(include_route=include_route)),
            ("preprocess", build_preprocessor(scale_numeric, include_route)),
            ("model", estimator),
        ]
    )
    if log_target:
        return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    return pipeline


def model_param_prefix(log_target: bool) -> str:
    """Prefix needed to address the estimator's hyper-parameters in a search."""
    return "regressor__model__" if log_target else "model__"
