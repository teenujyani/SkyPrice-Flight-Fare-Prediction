"""Metrics, diagnostic plots and error analysis for the final model.

``python -m src.evaluate`` re-evaluates the SAVED model on the held-out test
split (the split is reproducible because the seed is fixed in ``config``).
"""
from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

from src import config
from src.data_loader import load_clean_training_data, split_dev_test
from src.plotting import PALETTE, apply_style, save_figure


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, R2, MAPE and median absolute error (all prices are > 0, so MAPE is safe)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = y_true != 0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100),
        "MedianAE": float(median_absolute_error(y_true, y_pred)),
    }


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_actual_vs_predicted(y_true, y_pred, name="model_actual_vs_predicted.png"):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true, y_pred, s=10, alpha=0.35, color=PALETTE["primary"])
    limit = max(np.max(y_true), np.max(y_pred))
    ax.plot([0, limit], [0, limit], "--", color=PALETTE["bad"], label="Perfect prediction")
    ax.set(xlabel="Actual price (INR)", ylabel="Predicted price (INR)", title="Actual vs predicted price (held-out test set)")
    ax.legend()
    return save_figure(fig, name)


def plot_residual_distribution(residuals, name="model_residual_distribution.png"):
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(residuals, bins=60, kde=True, color=PALETTE["primary"], ax=ax)
    ax.axvline(0, color=PALETTE["bad"], linestyle="--")
    ax.set(xlabel="Residual = actual - predicted (INR)", title="Residual distribution (held-out test set)")
    return save_figure(fig, name)


def plot_residuals_vs_predicted(y_pred, residuals, name="model_residuals_vs_predicted.png"):
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_pred, residuals, s=10, alpha=0.35, color=PALETTE["primary"])
    ax.axhline(0, color=PALETTE["bad"], linestyle="--")
    ax.set(xlabel="Predicted price (INR)", ylabel="Residual (INR)", title="Residuals vs predicted price")
    return save_figure(fig, name)


def error_analysis_tables(X_test: pd.DataFrame, y_true, y_pred) -> dict[str, pd.DataFrame]:
    """MAE / MAPE broken down by airline, number of stops and price band."""
    frame = X_test.copy()
    frame["actual"] = np.asarray(y_true, dtype=float)
    frame["predicted"] = np.asarray(y_pred, dtype=float)
    frame["abs_error"] = (frame["actual"] - frame["predicted"]).abs()
    frame["pct_error"] = frame["abs_error"] / frame["actual"] * 100
    frame["Price_Band"] = pd.cut(frame["actual"], [0, 5000, 10000, 15000, 25000, np.inf],
                                 labels=["<5k", "5-10k", "10-15k", "15-25k", ">25k"])

    def summarise(by: str) -> pd.DataFrame:
        grouped = frame.groupby(by, observed=True)
        return grouped.agg(n=("abs_error", "size"), MAE=("abs_error", "mean"),
                           MAPE_pct=("pct_error", "mean"), mean_actual=("actual", "mean")).round(1).reset_index()

    return {"by_airline": summarise("Airline"), "by_stops": summarise("Total_Stops"), "by_price_band": summarise("Price_Band")}


def plot_error_by_group(table: pd.DataFrame, key: str, name: str, title: str):
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = table.sort_values("MAE")
    ax.barh(order[key].astype(str), order["MAE"], color=PALETTE["primary"])
    for y, (mae, n) in enumerate(zip(order["MAE"], order["n"])):
        ax.text(mae, y, f"  {mae:,.0f}  (n={n})", va="center", fontsize=9)
    ax.set(xlabel="Mean absolute error (INR)", title=title)
    ax.set_xlim(0, order["MAE"].max() * 1.25)
    return save_figure(fig, name)


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def run_final_evaluation(model, X_dev, y_dev, X_test, y_test, model_name: str) -> dict:
    """Evaluate on train and held-out test, save plots + tables, return the metrics dict."""
    pred_dev = model.predict(X_dev)
    pred_test = model.predict(X_test)
    residuals = np.asarray(y_test, dtype=float) - pred_test

    plot_actual_vs_predicted(y_test, pred_test)
    plot_residual_distribution(residuals)
    plot_residuals_vs_predicted(pred_test, residuals)

    tables = error_analysis_tables(X_test, y_test, pred_test)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(config.METRICS_DIR / f"error_{name}.csv", index=False)
    plot_error_by_group(tables["by_airline"], "Airline", "model_error_by_airline.png", "Test MAE by airline")
    plot_error_by_group(tables["by_stops"], "Total_Stops", "model_error_by_stops.png", "Test MAE by number of stops")

    metrics = {
        "model": model_name,
        "n_train": int(len(X_dev)), "n_test": int(len(X_test)),
        "train": regression_metrics(y_dev, pred_dev),
        "test": regression_metrics(y_test, pred_test),
        "test_price_mean": float(np.mean(y_test)),
        "share_of_test_predictions_within_10pct": float(np.mean(np.abs(residuals) / np.asarray(y_test) <= 0.10)),
        "share_of_test_predictions_within_20pct": float(np.mean(np.abs(residuals) / np.asarray(y_test) <= 0.20)),
        "share_of_test_predictions_within_1500_inr": float(np.mean(np.abs(residuals) <= 1500)),
    }
    return metrics


def main() -> None:
    if not config.MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {config.MODEL_PATH}. Run `python -m src.train` first.")
    model = joblib.load(config.MODEL_PATH)
    metadata = json.loads(config.METADATA_PATH.read_text()) if config.METADATA_PATH.exists() else {}

    clean, _ = load_clean_training_data()
    X_dev, X_test, y_dev, y_test = split_dev_test(clean)
    metrics = run_final_evaluation(model, X_dev, y_dev, X_test, y_test, metadata.get("model_name", "saved model"))
    out = config.METRICS_DIR / "final_metrics_reevaluated.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["test"], indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
