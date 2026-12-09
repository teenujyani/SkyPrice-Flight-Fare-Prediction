"""Model Insights page: genuine saved evaluation results and plots."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config

from . import theme


def render(metadata: dict) -> None:
    theme.hero("Model insights", "How the estimator was built, validated and what it relies on")
    final = theme.load_json(config.METRICS_DIR / "final_metrics.json")
    if final is None:
        st.warning("`artifacts/metrics/final_metrics.json` not found. Run `python -m src.train` to generate it.")
        return
    test, train = final["test"], final["train"]

    st.subheader(f"Selected model: {final['model']}")
    cols = st.columns(4)
    cols[0].metric("MAE (held-out test)", theme.inr(test["MAE"]))
    cols[1].metric("RMSE", theme.inr(test["RMSE"]))
    cols[2].metric("R² score", f"{test['R2']:.3f}")
    cols[3].metric("MAPE", f"{test['MAPE_%']:.1f}%")
    st.caption(f"Evaluated once on {final['n_test']:,} flights that were never used for training, selection or tuning. "
               f"{final['share_of_test_predictions_within_20pct']:.0%} of predictions were within 20% of the true fare.")

    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **MAE** – the average size of the error in rupees; the easiest number to interpret.\n"
            "- **RMSE** – like MAE but punishes large misses harder; it is larger because a few premium fares are hard to predict.\n"
            "- **R²** – the share of fare variation explained by the model (it is *not* an accuracy percentage).\n"
            "- **MAPE** – the average error as a percentage of the true fare.")

    st.markdown("#### Overfitting check")
    gap = pd.DataFrame({"Train": train, "Held-out test": test}).T[["MAE", "RMSE", "R2", "MAPE_%"]].round(3)
    st.dataframe(gap)
    st.caption("The fully grown trees fit their own training rows almost perfectly, so train error is unrealistically low. "
               "Cross-validated and held-out errors are the honest numbers.")

    comparison = theme.load_csv(config.METRICS_DIR / "model_comparison.csv")
    if comparison is not None:
        st.markdown("#### Model comparison (5-fold cross-validation on the development set)")
        table = comparison.rename(columns={"cv_mae": "CV MAE (₹)", "cv_mae_std": "MAE std", "cv_rmse": "CV RMSE (₹)", "cv_r2": "CV R²",
                                           "train_mae": "Train MAE (₹)", "fit_time_s": "Fit time (s)", "predict_time_s": "Predict time (s)"})
        keep = ["model", "target", "CV MAE (₹)", "MAE std", "CV RMSE (₹)", "CV R²", "Train MAE (₹)", "Fit time (s)", "Predict time (s)"]
        st.dataframe(table[keep].round(3))
        st.caption("Models are ranked by cross-validated MAE, the metric closest to the product question: how many rupees off is the estimate?")

    tuning = theme.load_csv(config.METRICS_DIR / "tuning_summary.csv")
    tuned_test = theme.load_csv(config.METRICS_DIR / "tuning_vs_default_test.csv")
    if tuning is not None:
        st.markdown("#### Hyper-parameter optimisation (RandomizedSearchCV)")
        st.dataframe(tuning.drop(columns=["best_params"]).round(2))
        with st.expander("Best parameters found"):
            for row in tuning.itertuples():
                st.markdown(f"**{row.model}**"); st.code(row.best_params, language="json")
        if tuned_test is not None:
            st.caption("Default vs tuned on the held-out test set (shown for transparency; selection used cross-validation only):")
            st.dataframe(tuned_test.round(3))

    st.markdown("#### How robust is the result?")
    grouped = final["grouped_validation"]
    ablation = final["route_ablation"]
    robustness = pd.DataFrame({
        "Random-row CV": grouped["random_row_cv"], "Unseen-flight CV (grouped)": grouped["grouped_cv"],
        "CV without Route (production)": ablation["without_route"], "CV with Route (not usable in app)": ablation["with_route"],
    }).T[["cv_mae", "cv_rmse", "cv_r2"]].round(3)
    st.dataframe(robustness)
    st.caption("Grouped CV keeps every ticket of the same flight (airline, date, cities, departure time) on one side of the split, "
               "so it measures performance on flights the model has never seen. Route improves accuracy, but users cannot supply it, so it is excluded.")

    st.markdown("#### Diagnostics")
    left, right = st.columns(2)
    with left:
        theme.show_plot("model_actual_vs_predicted.png", "Points near the dashed line are accurate predictions.")
        theme.show_plot("model_residual_distribution.png", "Residuals centre near zero with a long tail from rare premium fares.")
    with right:
        theme.show_plot("model_residuals_vs_predicted.png", "Errors grow with price (heteroscedasticity).")
        theme.show_plot("model_feature_importance.png", "Permutation importance on the held-out test set.")

    st.markdown("#### Where the model struggles")
    left, right = st.columns(2)
    with left:
        theme.show_plot("model_error_by_airline.png")
    with right:
        theme.show_plot("model_error_by_stops.png")
    bands = theme.load_csv(config.METRICS_DIR / "error_by_price_band.csv")
    if bands is not None:
        st.dataframe(bands)
        st.caption("Small price bands are predicted tightly; errors in rupees grow for expensive and rare fares (few training examples).")
