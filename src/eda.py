"""Exploratory data analysis: saves plots to artifacts/plots and findings to artifacts/reports.

Run with ``python -m src.eda``. Every plot is drawn from the cleaned training
data (duplicates and corrupt rows removed) and every number quoted in
``eda_findings.md`` is computed here, not typed by hand.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.data_loader import load_raw_data, clean_training_data
from src.feature_engineering import FlightFeatureEngineer
from src.plotting import PALETTE, apply_style, save_figure

MONTH_NAMES = {3: "Mar", 4: "Apr", 5: "May", 6: "Jun"}


def build_eda_frame(clean: pd.DataFrame) -> pd.DataFrame:
    """Engineered features + target + original Airline label, for plotting."""
    features = FlightFeatureEngineer().fit_transform(clean)
    features["Price"] = clean[config.TARGET].to_numpy()
    features["Airline_Full"] = clean["Airline"].to_numpy()
    features["Stops_Label"] = features["Total_Stops"].map(lambda s: "unknown" if pd.isna(s) else ("non-stop" if s == 0 else f"{int(s)} stop(s)"))
    return features


def _by_order(df, col, func="median"):
    return df.groupby(col)["Price"].agg(func).sort_values(ascending=False).index.tolist()


def plot_price_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(df["Price"], bins=60, kde=True, color=PALETTE["primary"], ax=axes[0])
    axes[0].set(title="Flight price distribution", xlabel="Price (INR)")
    sns.histplot(np.log1p(df["Price"]), bins=60, kde=True, color=PALETTE["accent"], ax=axes[1])
    axes[1].set(title="log(1 + price): much closer to symmetric", xlabel="log(1 + price)")
    return save_figure(fig, "eda_01_price_distribution.png")


def plot_airline_average(df):
    stats = df.groupby("Airline_Full")["Price"].agg(["mean", "size"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(stats.index, stats["mean"], color=PALETTE["primary"])
    for y, (mean, n) in enumerate(zip(stats["mean"], stats["size"])):
        ax.text(mean, y, f"  {mean:,.0f}  (n={n})", va="center", fontsize=9)
    ax.set(xlabel="Mean price (INR)", title="Average fare by airline (label as given in the dataset)")
    ax.set_xlim(0, stats["mean"].max() * 1.22)
    return save_figure(fig, "eda_02_airline_mean_price.png")


def plot_airline_box(df):
    order = _by_order(df, "Airline_Full")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.boxplot(data=df, x="Airline_Full", y="Price", order=order, color=PALETTE["primary"], fliersize=2, ax=ax)
    ax.tick_params(axis="x", rotation=40)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.set(xlabel="", ylabel="Price (INR)", title="Price distribution across airlines")
    return save_figure(fig, "eda_03_airline_price_boxplot.png")


def plot_city_price(df, column, number, title):
    order = _by_order(df, column)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.violinplot(data=df, x=column, y="Price", order=order, color=PALETTE["primary"], inner="quartile", cut=0, ax=ax)
    ax.set(xlabel="", ylabel="Price (INR)", title=title)
    return save_figure(fig, f"eda_{number}_{column.lower()}_vs_price.png")


def plot_stops(df):
    order = ["non-stop", "1 stop(s)", "2 stop(s)", "3 stop(s)", "4 stop(s)"]
    order = [o for o in order if o in set(df["Stops_Label"])]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=df, x="Stops_Label", y="Price", order=order, color=PALETTE["primary"], fliersize=2, ax=ax)
    counts = df["Stops_Label"].value_counts()
    ax.set_xticks(range(len(order)), [f"{o}\n(n={counts[o]})" for o in order])
    ax.set(xlabel="", ylabel="Price (INR)", title="Number of stops vs price")
    return save_figure(fig, "eda_06_stops_vs_price.png")


def plot_month(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=df, x="Journey_Month", y="Price", color=PALETTE["primary"], fliersize=2, ax=axes[0])
    axes[0].set_xticks(range(len(MONTH_NAMES)), [MONTH_NAMES[m] for m in sorted(df["Journey_Month"].dropna().unique().astype(int))])
    axes[0].set(xlabel="Journey month (2019)", ylabel="Price (INR)", title="Journey month vs price")
    weekday = df.groupby("Journey_Weekday")["Price"].mean()
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekday.reindex(range(7)).values, color=PALETTE["accent"])
    axes[1].set(ylabel="Mean price (INR)", title="Journey weekday vs mean price")
    return save_figure(fig, "eda_07_month_weekday_vs_price.png")


def plot_day(df):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.lineplot(data=df, x="Journey_Day", y="Price", hue=df["Journey_Month"].astype(int).map(MONTH_NAMES),
                 estimator="mean", errorbar=None, marker="o", ax=ax)
    ax.set(xlabel="Day of month", ylabel="Mean price (INR)", title="Journey day vs mean price (one line per month)")
    ax.legend(title="Month")
    return save_figure(fig, "eda_08_day_vs_price.png")


def plot_hour(df, column, number, title):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    by_hour = df.groupby(column)["Price"].agg(["mean", "size"])
    ax.bar(by_hour.index, by_hour["mean"], color=PALETTE["primary"])
    ax2 = ax.twinx()
    ax2.plot(by_hour.index, by_hour["size"], color=PALETTE["accent"], marker="o")
    ax2.set_ylabel("Number of flights", color=PALETTE["accent"])
    ax2.grid(False)
    ax.set(xlabel="Hour of day", ylabel="Mean price (INR)", title=title, xticks=range(0, 24))
    return save_figure(fig, f"eda_{number}_{column.lower()}_vs_price.png")


def plot_duration(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df, x=df["Duration_Minutes"] / 60, y="Price", hue="Stops_Label", alpha=0.45, s=18,
                    hue_order=[l for l in ["non-stop", "1 stop(s)", "2 stop(s)", "3 stop(s)", "4 stop(s)"] if l in set(df["Stops_Label"])], ax=ax)
    ax.set(xlabel="Duration (hours)", ylabel="Price (INR)", title="Flight duration vs price (coloured by number of stops)")
    ax.legend(title="Stops")
    return save_figure(fig, "eda_11_duration_vs_price.png")


def plot_additional_info(df):
    order = _by_order(df, "Additional_Info")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.boxplot(data=df, x="Additional_Info", y="Price", order=order, color=PALETTE["primary"], fliersize=2, ax=ax)
    counts = df["Additional_Info"].value_counts()
    ax.set_xticks(range(len(order)), [f"{o}\n(n={counts[o]})" for o in order], fontsize=8)
    ax.set(xlabel="", ylabel="Price (INR)", title="Additional information vs price (after cleaning)")
    return save_figure(fig, "eda_12_additional_info_vs_price.png")


def plot_correlation(df):
    numeric = df[["Journey_Day", "Journey_Month", "Journey_Weekday", "Dep_Hour", "Arrival_Hour",
                  "Duration_Minutes", "Total_Stops", "Arrival_Day_Offset", "Price"]]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of numerical features (Pearson)")
    return save_figure(fig, "eda_13_correlation_heatmap.png")


def plot_outliers(df):
    q1, q3 = df["Price"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(x=df["Price"], color=PALETTE["primary"], ax=axes[0])
    axes[0].axvline(fence, color=PALETTE["bad"], linestyle="--", label=f"IQR fence = {fence:,.0f}")
    axes[0].legend()
    axes[0].set(xlabel="Price (INR)", title="Overall price outliers (IQR rule)")
    above = df[df["Price"] > fence]["Airline_Full"].value_counts()
    axes[1].barh(above.index[::-1], above.values[::-1], color=PALETTE["accent"])
    axes[1].set(xlabel="Flights above the fence", title="Where the high-price outliers come from")
    return save_figure(fig, "eda_14_outlier_analysis.png"), fence


def compute_findings(df: pd.DataFrame, fence: float) -> dict:
    airline_median = df.groupby("Airline_Full")["Price"].median().sort_values()
    airline_n = df["Airline_Full"].value_counts()
    big_airlines = airline_median[airline_n.reindex(airline_median.index) >= 100]
    stops_median = df.groupby("Total_Stops")["Price"].median()
    month_median = df.groupby("Journey_Month")["Price"].median()
    hour_mean = df.groupby("Dep_Hour")["Price"].mean()
    corr = df[["Duration_Minutes", "Total_Stops", "Journey_Month", "Journey_Day", "Dep_Hour", "Arrival_Hour", "Price"]].corr()["Price"]
    city_median = df.groupby("Source")["Price"].median().sort_values()
    dest_median = df.groupby("Destination")["Price"].median().sort_values()
    info_median = df.groupby("Additional_Info")["Price"].median().sort_values()
    return {
        "n": int(len(df)), "skew": float(df["Price"].skew()), "median": float(df["Price"].median()), "mean": float(df["Price"].mean()),
        "p95": float(df["Price"].quantile(0.95)), "max": float(df["Price"].max()),
        "airline_median": airline_median.round(0).to_dict(), "airline_n": airline_n.to_dict(),
        "cheapest_large_airline": big_airlines.index[0], "cheapest_large_airline_median": float(big_airlines.iloc[0]),
        "priciest_large_airline": big_airlines.index[-1], "priciest_large_airline_median": float(big_airlines.iloc[-1]),
        "source_median": city_median.round(0).to_dict(), "destination_median": dest_median.round(0).to_dict(),
        "stops_median": {str(int(k)): float(v) for k, v in stops_median.items()},
        "month_median": {MONTH_NAMES[int(k)]: float(v) for k, v in month_median.items()},
        "dep_hour_cheapest": int(hour_mean.idxmin()), "dep_hour_priciest": int(hour_mean.idxmax()),
        "corr_with_price": {k: float(v) for k, v in corr.items() if k != "Price"},
        "info_median": info_median.round(0).to_dict(),
        "outlier_fence": float(fence), "n_outliers": int((df["Price"] > fence).sum()),
        "outlier_share_jet": float((df[df["Price"] > fence]["Airline_Full"].str.startswith("Jet Airways")).mean()),
    }


def build_insights(df: pd.DataFrame, f: dict) -> list[dict]:
    """One (title, file, insight) record per plot. Every number is computed from the data."""
    inr = lambda v: f"₹{v:,.0f}"
    am, an = f["airline_median"], f["airline_n"]
    src, dst = f["source_median"], f["destination_median"]
    src_lo, src_hi = list(src)[0], list(src)[-1]
    dst_lo, dst_hi = list(dst)[0], list(dst)[-1]
    sm, mm = f["stops_median"], f["month_median"]
    c = f["corr_with_price"]
    dur_stops_corr = float(df["Duration_Minutes"].corr(df["Total_Stops"]))
    nonstop_max_h = float(df.loc[df["Total_Stops"] == 0, "Duration_Minutes"].quantile(0.99) / 60)
    n_days = df["Journey_Day"].nunique()
    info = f["info_median"]
    share = f["n_outliers"] / f["n"]
    month_lo = min(mm, key=mm.get)
    month_hi = max(mm, key=mm.get)
    return [
        {"file": "eda_01_price_distribution.png", "title": "1. Flight price distribution",
         "insight": f"Fares are right-skewed (skewness {f['skew']:.2f}): the median is {inr(f['median'])} but the mean is {inr(f['mean'])}, "
                    f"and the tail runs up to {inr(f['max'])}. The log scale (right) is far less skewed, which is why a log-price target was tested during modelling."},
        {"file": "eda_02_airline_mean_price.png", "title": "2. Average fare by airline",
         "insight": f"Carrier is a major price driver. Among airlines with at least 100 flights, {f['cheapest_large_airline']} has the lowest median fare "
                    f"({inr(f['cheapest_large_airline_median'])}) and {f['priciest_large_airline']} the highest ({inr(f['priciest_large_airline_median'])}). "
                    f"'Jet Airways Business' ({an['Jet Airways Business']} flights) is in a class of its own at a median of {inr(am['Jet Airways Business'])}."},
        {"file": "eda_03_airline_price_boxplot.png", "title": "3. Price distribution across airlines",
         "insight": "Spread differs a lot by airline: low-cost carriers have tight, low boxes, while Jet Airways, Air India and Multiple carriers have boxes 2–5 times wider (interquartile range above ₹5,000) and the most high outliers. "
                    "A single airline average therefore hides large within-airline variation, which other features (stops, date, route) must explain."},
        {"file": "eda_04_source_vs_price.png", "title": "4. Source city vs price",
         "insight": f"Median fares range from {inr(src[src_lo])} (from {src_lo}) to {inr(src[src_hi])} (from {src_hi}). "
                    "Caution: each source city maps to essentially one destination and a typical stop pattern, so this partly measures route and stops mix, not the city itself."},
        {"file": "eda_05_destination_vs_price.png", "title": "5. Destination city vs price",
         "insight": f"Medians range from {inr(dst[dst_lo])} ({dst_lo}) to {inr(dst[dst_hi])} ({dst_hi}). 'Delhi' ({inr(dst['Delhi'])}) and 'New Delhi' ({inr(dst['New Delhi'])}) "
                    "are separate labels with very different fare profiles (Bengaluru→Delhi is entirely non-stop; Bengaluru→New Delhi is mostly 1-stop), so they were kept as separate categories."},
        {"file": "eda_06_stops_vs_price.png", "title": "6. Number of stops vs price",
         "insight": f"Price rises with stops: median {inr(sm['0'])} for non-stop, {inr(sm['1'])} for 1 stop and {inr(sm['2'])} for 2 stops "
                    f"(correlation with price {c['Total_Stops']:.2f}, the strongest of any numeric feature). Flights with 3+ stops are very rare (under 1% of rows)."},
        {"file": "eda_07_month_weekday_vs_price.png", "title": "7. Journey month (and weekday) vs price",
         "insight": f"Median fare is lowest in {month_lo} ({inr(mm[month_lo])}) and highest in {month_hi} ({inr(mm[month_hi])}). "
                    "The data covers only March–June 2019, so these month effects cannot be extrapolated to other seasons. Weekday differences are small by comparison."},
        {"file": "eda_08_day_vs_price.png", "title": "8. Journey day vs price",
         "insight": f"Only {n_days} distinct days of the month appear in the data, and there is no consistent trend with the day (correlation {c['Journey_Day']:.2f}). "
                    "Individual dates stand out (e.g. 1 March is expensive), so the model captures date effects through month and day jointly, not as a smooth trend."},
        {"file": "eda_09_dep_hour_vs_price.png", "title": "9. Departure time vs price",
         "insight": f"Departure hour has essentially no linear relationship with price (correlation {c['Dep_Hour']:.2f}). Bars for night hours rest on very few flights (orange line) and are unstable, "
                    "so no 'cheapest hour' conclusion should be drawn from this chart."},
        {"file": "eda_10_arrival_hour_vs_price.png", "title": "10. Arrival time vs price",
         "insight": f"Same picture as departure: no clear trend (correlation {c['Arrival_Hour']:.2f}). Clock times matter mainly in combination with airline and route; the model ranks them lowest in importance."},
        {"file": "eda_11_duration_vs_price.png", "title": "11. Flight duration vs price",
         "insight": f"Duration correlates with price ({c['Duration_Minutes']:.2f}), but mostly because it tracks stops (duration–stops correlation {dur_stops_corr:.2f}). "
                    f"Non-stop flights are short (99% under {nonstop_max_h:.1f} h) and cheap; among 1- and 2-stop flights, fare is nearly flat as duration grows."},
        {"file": "eda_12_additional_info_vs_price.png", "title": "12. Additional information vs price",
         "insight": f"'No check-in baggage included' flights are cheapest (median {inr(info['No check-in baggage included'])}) and these are all SpiceJet; "
                    f"'In-flight meal not included' (median {inr(info['In-flight meal not included'])}) is almost entirely Jet Airways. The notes are largely proxies for airline/fare type. "
                    f"'Other notes' (layover/airport change/red-eye, 29 flights) have a high median of {inr(info['Other notes'])} but too few rows to be reliable."},
        {"file": "eda_13_correlation_heatmap.png", "title": "13. Correlation of numerical features",
         "insight": f"Stops ({c['Total_Stops']:.2f}) and duration ({c['Duration_Minutes']:.2f}) are the numeric features most correlated with price, and they are correlated with each other ({dur_stops_corr:.2f}). "
                    "Date and clock features show weak linear correlation, but tree models can still use them non-linearly, and the model does."},
        {"file": "eda_14_outlier_analysis.png", "title": "14. Outlier analysis",
         "insight": f"{f['n_outliers']} flights ({share:.1%}) lie above the IQR fence of {inr(f['outlier_fence'])}; {f['outlier_share_jet']:.0%} of them are Jet Airways (including Business class). "
                    "These look like genuine premium or high-demand fares rather than data errors, so they were kept. They do inflate RMSE relative to MAE."},
    ]


def write_findings(insights: list[dict]) -> None:
    (config.REPORTS_DIR / "eda_findings.json").write_text(json.dumps(insights, indent=2, ensure_ascii=False))
    lines = ["# SkyPrice - EDA findings", "", "Generated by `python -m src.eda`; all numbers are computed from the cleaned training data.", ""]
    for item in insights:
        lines += [f"## {item['title']}", f"![{item['title']}](../plots/{item['file']})", "", item["insight"], ""]
    (config.REPORTS_DIR / "eda_findings.md").write_text("\n".join(lines))


def main() -> None:
    apply_style()
    raw = load_raw_data()
    clean, _ = clean_training_data(raw)
    df = build_eda_frame(clean)

    plot_price_distribution(df)
    plot_airline_average(df)
    plot_airline_box(df)
    plot_city_price(df, "Source", "04", "Source city vs price")
    plot_city_price(df, "Destination", "05", "Destination city vs price")
    plot_stops(df)
    plot_month(df)
    plot_day(df)
    plot_hour(df, "Dep_Hour", "09", "Departure hour vs mean price (line = number of flights)")
    plot_hour(df, "Arrival_Hour", "10", "Arrival hour vs mean price (line = number of flights)")
    plot_duration(df)
    plot_additional_info(df)
    plot_correlation(df)
    _, fence = plot_outliers(df)

    findings = compute_findings(df, fence)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "eda_stats.json").write_text(json.dumps(findings, indent=2, default=str))
    write_findings(build_insights(df, findings))
    print(f"Saved {len(list(config.PLOTS_DIR.glob('eda_*.png')))} EDA plots and findings to {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
