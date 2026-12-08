"""Model experimentation, hyper-parameter tuning and final training.

Usage (the default runs every stage from scratch)::

    python -m src.train                       # compare -> tune -> final
    python -m src.train --stage compare       # only the model comparison
    python -m src.train --stage tune          # tune the top models (cached per model)
    python -m src.train --stage final         # pick the winner, evaluate, save

Validation design
-----------------
1. The cleaned data is split ONCE into a development set (80 %) and a held-out
   test set (20 %) with a fixed seed. The test set is used only in ``final``.
2. Model comparison and tuning use K-fold cross-validation INSIDE the
   development set. All preprocessing lives in the pipeline, so it is
   re-fitted on the training part of every fold (no leakage).
3. The winner is chosen by cross-validated MAE, then evaluated once on the test set.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_validate

from src import config
from src.data_loader import flight_group_key, load_clean_training_data, split_dev_test
from src.evaluate import regression_metrics, run_final_evaluation
from src.explain import grouped_permutation_importance, plot_importance
from src.feature_engineering import ADDITIONAL_INFO_OPTIONS, FlightFeatureEngineer, split_airline_and_cabin
from src.feature_engineering import parse_duration_minutes, parse_journey_date, parse_total_stops
from src.models import MODEL_SPECS, get_spec, make_estimator
from src.preprocessing import build_pipeline, model_param_prefix

SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
TUNING_DIR = config.METRICS_DIR / "tuning"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _native(value):
    """Convert numpy scalars to plain Python so the value is JSON-serialisable."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cv_splitter(n_splits: int = config.CV_FOLDS) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)


def cross_validate_pipeline(pipeline, X, y, cv=None, groups=None) -> dict:
    """Run CV and summarise (mean/std of metrics, train-vs-validation gap, timings)."""
    cv = cv or _cv_splitter()
    scores = cross_validate(pipeline, X, y, cv=cv, groups=groups, scoring=SCORING,
                            return_train_score=True, n_jobs=1)
    return {
        "cv_mae": float(-scores["test_mae"].mean()), "cv_mae_std": float(scores["test_mae"].std()),
        "cv_rmse": float(-scores["test_rmse"].mean()), "cv_r2": float(scores["test_r2"].mean()),
        "train_mae": float(-scores["train_mae"].mean()), "train_r2": float(scores["train_r2"].mean()),
        "fit_time_s": float(scores["fit_time"].mean()), "predict_time_s": float(scores["score_time"].mean()),
    }


def _load_data():
    clean, cleaning_log = load_clean_training_data()
    X_dev, X_test, y_dev, y_test = split_dev_test(clean)
    return clean, cleaning_log, X_dev, X_test, y_dev, y_test


# ----------------------------------------------------------------------------
# Stage 1: compare every model with identical preprocessing and CV folds
# ----------------------------------------------------------------------------
def stage_compare() -> pd.DataFrame:
    _, cleaning_log, X_dev, _, y_dev, _ = _load_data()
    print(f"Cleaning log: {cleaning_log}\nDevelopment rows: {len(X_dev)}")
    rows = []
    for name, spec in MODEL_SPECS.items():
        for log_target in ([False] if name.startswith("Dummy") else [False, True]):
            pipeline = build_pipeline(make_estimator(spec, log_target), spec.scale_numeric, log_target)
            summary = cross_validate_pipeline(pipeline, X_dev, y_dev)
            rows.append({"model": name, "target": "log1p(price)" if log_target else "price", **summary})
            print(f"  {name:22s} {rows[-1]['target']:13s} CV MAE={summary['cv_mae']:8.1f}  "
                  f"R2={summary['cv_r2']:.3f}  fit={summary['fit_time_s']:.1f}s")
    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.METRICS_DIR / "model_comparison.csv", index=False)
    (config.METRICS_DIR / "cleaning_log.json").write_text(json.dumps(cleaning_log, indent=2))
    return table


# ----------------------------------------------------------------------------
# Stage 2: tune the most promising models
# ----------------------------------------------------------------------------
def _models_to_tune(comparison: pd.DataFrame) -> list[tuple[str, bool]]:
    """Top models by CV MAE that have a search space, using each model's best target mode."""
    tunable = comparison[comparison["model"].map(lambda n: bool(MODEL_SPECS[n].search_space))]
    best_per_model = tunable.sort_values("cv_mae").drop_duplicates("model").head(config.N_MODELS_TO_TUNE)
    return [(row.model, row.target == "log1p(price)") for row in best_per_model.itertuples()]


def stage_tune(only: str | None = None, force: bool = False) -> None:
    comparison = pd.read_csv(config.METRICS_DIR / "model_comparison.csv")
    _, _, X_dev, _, y_dev, _ = _load_data()
    TUNING_DIR.mkdir(parents=True, exist_ok=True)

    targets = _models_to_tune(comparison)
    if only:
        targets = [(n, l) for n, l in targets if n == only]
        if not targets:
            raise SystemExit(f"'{only}' is not among the models selected for tuning.")
    print("Models selected for tuning:", [n for n, _ in targets])

    for name, log_target in targets:
        out_path = TUNING_DIR / f"{_slug(name)}.json"
        if out_path.exists() and not force:
            print(f"  {name}: cached ({out_path.name}), skipping")
            continue
        spec = get_spec(name)
        prefix = model_param_prefix(log_target)
        pipeline = build_pipeline(make_estimator(spec, log_target), spec.scale_numeric, log_target)
        search = RandomizedSearchCV(
            pipeline,
            param_distributions={prefix + k: v for k, v in spec.search_space.items()},
            n_iter=config.SEARCH_ITERATIONS,
            scoring="neg_mean_absolute_error",
            cv=_cv_splitter(config.SEARCH_CV_FOLDS),
            random_state=config.RANDOM_STATE,
            refit=False,
            n_jobs=1,
        )
        start = time.perf_counter()
        search.fit(X_dev, y_dev)
        search_time = time.perf_counter() - start
        best_params = {k[len(prefix):]: _native(v) for k, v in search.best_params_.items()}

        # Re-score the tuned configuration with the SAME 5-fold CV used for the untuned models
        tuned = build_pipeline(make_estimator(spec, log_target).set_params(**best_params), spec.scale_numeric, log_target)
        summary = cross_validate_pipeline(tuned, X_dev, y_dev)
        untuned = comparison[(comparison.model == name) & (comparison.target == ("log1p(price)" if log_target else "price"))].iloc[0]
        result = {
            "model": name, "log_target": log_target, "best_params": best_params,
            "search_cv_mae_3fold": float(-search.best_score_), "search_time_s": search_time,
            "n_configurations_tried": config.SEARCH_ITERATIONS,
            "tuned_cv": summary,
            "untuned_cv_mae": float(untuned.cv_mae), "untuned_cv_r2": float(untuned.cv_r2),
            "improvement_pct": float((untuned.cv_mae - summary["cv_mae"]) / untuned.cv_mae * 100),
        }
        out_path.write_text(json.dumps(result, indent=2))
        print(f"  {name}: untuned MAE={untuned.cv_mae:.1f} -> tuned MAE={summary['cv_mae']:.1f} "
              f"({result['improvement_pct']:+.1f}%)  [{search_time:.0f}s]  params={best_params}")

    _write_tuning_summary()


def _write_tuning_summary() -> pd.DataFrame:
    rows = []
    for path in sorted(TUNING_DIR.glob("*.json")):
        r = json.loads(path.read_text())
        rows.append({"model": r["model"], "target": "log1p(price)" if r["log_target"] else "price",
                     "untuned_cv_mae": r["untuned_cv_mae"], "tuned_cv_mae": r["tuned_cv"]["cv_mae"],
                     "improvement_pct": r["improvement_pct"], "tuned_cv_rmse": r["tuned_cv"]["cv_rmse"],
                     "tuned_cv_r2": r["tuned_cv"]["cv_r2"], "best_params": json.dumps(r["best_params"])})
    table = pd.DataFrame(rows)
    table.to_csv(config.METRICS_DIR / "tuning_summary.csv", index=False)
    return table


# ----------------------------------------------------------------------------
# Stage 3: choose the winner, evaluate on held-out data, save everything
# ----------------------------------------------------------------------------
def _select_winner(comparison: pd.DataFrame) -> dict:
    """Lowest cross-validated MAE across untuned AND tuned candidates."""
    candidates = [{"model": r.model, "log_target": r.target == "log1p(price)", "params": {}, "tuned": False,
                   "cv_mae": r.cv_mae, "cv_rmse": r.cv_rmse, "cv_r2": r.cv_r2} for r in comparison.itertuples()]
    for path in TUNING_DIR.glob("*.json"):
        r = json.loads(path.read_text())
        candidates.append({"model": r["model"], "log_target": r["log_target"], "params": r["best_params"], "tuned": True,
                           "cv_mae": r["tuned_cv"]["cv_mae"], "cv_rmse": r["tuned_cv"]["cv_rmse"], "cv_r2": r["tuned_cv"]["cv_r2"]})
    return min(candidates, key=lambda c: c["cv_mae"])


def _build_final(candidate: dict, include_route: bool = False):
    spec = get_spec(candidate["model"])
    estimator = make_estimator(spec, candidate["log_target"]).set_params(**candidate["params"])
    return build_pipeline(estimator, spec.scale_numeric, candidate["log_target"], include_route=include_route)


def _timing(model, X_test) -> dict:
    start = time.perf_counter()
    model.predict(X_test)
    batch = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(50):
        model.predict(X_test.iloc[[i]])
    single = (time.perf_counter() - start) / 50
    return {"batch_predict_s": batch, "batch_size": int(len(X_test)), "single_predict_ms": single * 1000}


def build_ui_metadata(clean: pd.DataFrame) -> dict:
    """Describe what the dataset supports, so the web app only offers valid choices."""
    brand, cabin = split_airline_and_cabin(clean["Airline"], clean["Additional_Info"])
    frame = pd.DataFrame({"brand": brand, "cabin": cabin, "source": clean["Source"], "destination": clean["Destination"],
                          "stops": parse_total_stops(clean["Total_Stops"]), "duration": parse_duration_minutes(clean["Duration"])})
    dates = parse_journey_date(clean["Date_of_Journey"])

    brands = frame["brand"].value_counts()
    brands = brands[brands >= config.MIN_UI_SUPPORT]
    cabins = {b: {c: int(n) for c, n in frame[frame.brand == b]["cabin"].value_counts().items() if n >= 3} for b in brands.index}
    routes = {}
    for (src, dst), group in frame.groupby(["source", "destination"]):
        if len(group) < config.MIN_UI_SUPPORT:
            continue
        stops = {int(s): int(n) for s, n in group["stops"].dropna().value_counts().items() if n >= 3}
        routes.setdefault(src, {})[dst] = {
            "n": int(len(group)), "stops": stops,
            "median_duration_by_stops": {str(s): int(group[group.stops == s]["duration"].median()) for s in stops},
        }
    return {
        "airlines": {b: int(n) for b, n in brands.items()},
        "cabins_by_airline": cabins,
        "routes": routes,
        "additional_info_options": ADDITIONAL_INFO_OPTIONS,
        "date_window": {"min": str(dates.min().date()), "max": str(dates.max().date())},
        "known_dates": sorted(str(d.date()) for d in dates.dropna().unique()),
        "duration_range_minutes": [int(frame["duration"].min()), int(frame["duration"].max())],
    }


def stage_final() -> dict:
    comparison = pd.read_csv(config.METRICS_DIR / "model_comparison.csv")
    clean, cleaning_log, X_dev, X_test, y_dev, y_test = _load_data()
    winner = _select_winner(comparison)
    print("Selected:", winner)

    # ---- fit on the development set, evaluate once on the held-out test set ----
    model = _build_final(winner)
    start = time.perf_counter()
    model.fit(X_dev, y_dev)
    fit_time = time.perf_counter() - start
    label = f"{winner['model']} ({'tuned' if winner['tuned'] else 'default'}, " \
            f"{'log-target' if winner['log_target'] else 'raw target'})"
    metrics = run_final_evaluation(model, X_dev, y_dev, X_test, y_test, label)
    metrics.update({"fit_time_s": fit_time, **_timing(model, X_test), "cv": {k: winner[k] for k in ("cv_mae", "cv_rmse", "cv_r2")},
                    "tuned": winner["tuned"], "log_target": winner["log_target"], "params": winner["params"]})

    # ---- context: default vs tuned for every tuned family, on the held-out set ----
    # (reported AFTER the winner was chosen by cross-validation; not used for selection)
    comparison_rows = []
    for path in sorted(TUNING_DIR.glob("*.json")):
        t = json.loads(path.read_text())
        base = {"model": t["model"], "log_target": t["log_target"]}
        default_fit = _build_final({**base, "params": {}}).fit(X_dev, y_dev)
        tuned_fit = _build_final({**base, "params": t["best_params"]}).fit(X_dev, y_dev)
        comparison_rows.append({
            "model": t["model"], "target": "log1p(price)" if t["log_target"] else "price",
            "default_cv_mae": t["untuned_cv_mae"], "tuned_cv_mae": t["tuned_cv"]["cv_mae"],
            "default_test_mae": regression_metrics(y_test, default_fit.predict(X_test))["MAE"],
            "tuned_test_mae": regression_metrics(y_test, tuned_fit.predict(X_test))["MAE"],
            "default_test_r2": regression_metrics(y_test, default_fit.predict(X_test))["R2"],
            "tuned_test_r2": regression_metrics(y_test, tuned_fit.predict(X_test))["R2"],
        })
    pd.DataFrame(comparison_rows).to_csv(config.METRICS_DIR / "tuning_vs_default_test.csv", index=False)
    dummy = _build_final({"model": "Dummy (median)", "log_target": False, "params": {}}).fit(X_dev, y_dev)
    metrics["dummy_baseline_test"] = regression_metrics(y_test, dummy.predict(X_test))

    # ---- robustness 1: flights the model has never seen at all (grouped CV) ----
    groups = flight_group_key(X_dev)
    grouped = cross_validate_pipeline(_build_final(winner), X_dev, y_dev, cv=GroupKFold(n_splits=config.CV_FOLDS), groups=groups)
    random_cv = cross_validate_pipeline(_build_final(winner), X_dev, y_dev)
    metrics["grouped_validation"] = {"n_flight_groups": int(groups.nunique()), "grouped_cv": grouped, "random_row_cv": random_cv}

    # ---- robustness 2: does adding Route help? (it cannot be supplied by users) ----
    with_route = cross_validate_pipeline(_build_final(winner, include_route=True), X_dev, y_dev)
    metrics["route_ablation"] = {"without_route": random_cv, "with_route": with_route}

    # ---- explainability ----
    importance = grouped_permutation_importance(model, X_test, y_test)
    importance.to_csv(config.METRICS_DIR / "feature_importance.csv", index=False)
    plot_importance(importance)

    # ---- persistence ----
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH, compress=3)
    X_dev.sample(n=300, random_state=config.RANDOM_STATE).to_csv(config.REFERENCE_SAMPLE_PATH, index=False)
    metadata = {
        "model_name": label, "model_family": winner["model"], "tuned": winner["tuned"], "log_target": winner["log_target"],
        "hyperparameters": winner["params"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "random_state": config.RANDOM_STATE, "cleaning_log": cleaning_log,
        "test_metrics": metrics["test"], "cv_metrics": metrics["cv"],
        "ui": build_ui_metadata(clean),
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    (config.METRICS_DIR / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"model": label, "test": metrics["test"], "train": metrics["train"]}, indent=2))
    return metrics


# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SkyPrice fare model.")
    parser.add_argument("--stage", choices=["all", "compare", "tune", "final"], default="all")
    parser.add_argument("--only", default=None, help="Tune just this model (stage=tune)")
    parser.add_argument("--force", action="store_true", help="Ignore cached tuning results")
    args = parser.parse_args()

    if args.stage in ("all", "compare"):
        stage_compare()
    if args.stage in ("all", "tune"):
        stage_tune(args.only, force=args.force or args.stage == "all")
    if args.stage in ("all", "final"):
        stage_final()


if __name__ == "__main__":
    main()
