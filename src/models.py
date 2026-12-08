"""Candidate regression models and hyper-parameter search spaces."""
from __future__ import annotations

from dataclasses import dataclass, field

from scipy.stats import loguniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from src.config import RANDOM_STATE


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: callable                 # returns a fresh, unfitted estimator
    scale_numeric: bool = False       # linear models need scaled numeric inputs
    search_space: dict = field(default_factory=dict)   # empty => not tuned (only ensembles are tuned)
    log_target_factory: callable | None = None         # used instead of `factory` when the target is log-transformed


def _spec_list() -> list[ModelSpec]:
    seed = RANDOM_STATE
    return [
        ModelSpec("Dummy (median)", lambda: DummyRegressor(strategy="median")),
        ModelSpec("Linear Regression", lambda: LinearRegression(), scale_numeric=True),
        ModelSpec("Ridge", lambda: Ridge(alpha=1.0, random_state=seed), scale_numeric=True),
        # alpha=1 is sensible in rupees but wipes out every coefficient on the log scale,
        # so the log-target variant uses a much weaker penalty (a fair comparison).
        ModelSpec("Lasso", lambda: Lasso(alpha=1.0, max_iter=10_000, random_state=seed), scale_numeric=True,
                  log_target_factory=lambda: Lasso(alpha=0.001, max_iter=10_000, random_state=seed)),
        ModelSpec("Decision Tree", lambda: DecisionTreeRegressor(random_state=seed)),
        ModelSpec("Random Forest", lambda: RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
                  search_space={"n_estimators": [200, 300, 400], "max_depth": [None, 12, 20, 30],
                                "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                                "max_features": ["sqrt", 0.5, 1.0]}),
        ModelSpec("Extra Trees", lambda: ExtraTreesRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
                  search_space={"n_estimators": [200, 300, 400], "max_depth": [None, 12, 20, 30],
                                "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                                "max_features": ["sqrt", 0.5, 1.0]}),
        ModelSpec("Gradient Boosting", lambda: GradientBoostingRegressor(random_state=seed),
                  search_space={"n_estimators": [100, 200, 300, 400], "learning_rate": loguniform(0.03, 0.3),
                                "max_depth": [3, 4, 5, 6], "subsample": [0.6, 0.8, 1.0],
                                "min_samples_leaf": [1, 3, 5, 10], "max_features": [None, "sqrt", 0.5]}),
        ModelSpec("HistGradientBoosting", lambda: HistGradientBoostingRegressor(random_state=seed),
                  search_space={"learning_rate": loguniform(0.03, 0.3), "max_iter": [150, 300, 500],
                                "max_depth": [None, 6, 8, 10], "max_leaf_nodes": [15, 31, 63],
                                "min_samples_leaf": [5, 10, 20, 40], "l2_regularization": loguniform(1e-3, 10)}),
    ]


MODEL_SPECS: dict[str, ModelSpec] = {spec.name: spec for spec in _spec_list()}


def get_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown model '{name}'. Available: {list(MODEL_SPECS)}") from exc


def make_estimator(spec: ModelSpec, log_target: bool):
    """Fresh estimator for a spec, honouring a log-specific factory if one exists."""
    if log_target and spec.log_target_factory is not None:
        return spec.log_target_factory()
    return spec.factory()
