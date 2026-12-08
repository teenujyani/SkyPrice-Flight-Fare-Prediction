"""Model explainability that works with any fitted pipeline (no extra dependencies).

Two complementary tools, both operating on *user-facing inputs* rather than on
dozens of one-hot columns, so the results are easy to read:

1. ``grouped_permutation_importance`` - GLOBAL: how much does the held-out MAE
   get worse when one input is shuffled (its link to the price destroyed)?
2. ``explain_prediction`` - LOCAL: for one flight, how far does each input move
   the prediction away from what the model predicts when that input is replaced
   by typical values from the training data?
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.plotting import PALETTE, apply_style, save_figure

# Raw columns that move together when we "remove" one user-facing input.
# Source and Destination are shuffled jointly because they are almost one-to-one.
INPUT_GROUPS: dict[str, list[str]] = {
    "Airline & cabin": ["Airline"],
    "Source -> Destination": ["Source", "Destination"],
    "Journey date": ["Date_of_Journey"],
    "Departure time": ["Dep_Time"],
    "Arrival time": ["Arrival_Time"],
    "Duration": ["Duration"],
    "Number of stops": ["Total_Stops"],
    "Additional info": ["Additional_Info"],
}


def grouped_permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 5,
                                   random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Increase in MAE (INR) when each input group is randomly shuffled across rows."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=float)
    baseline_mae = np.mean(np.abs(y - model.predict(X)))
    rows = []
    for label, columns in INPUT_GROUPS.items():
        increases = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            permutation = rng.permutation(len(X))
            shuffled[columns] = X[columns].to_numpy()[permutation]   # same shuffle for the whole group
            increases.append(np.mean(np.abs(y - model.predict(shuffled))) - baseline_mae)
        rows.append({"input": label, "mae_increase": float(np.mean(increases)), "std": float(np.std(increases))})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)


def plot_importance(importance: pd.DataFrame, name: str = "model_feature_importance.png"):
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ordered = importance.sort_values("mae_increase")
    ax.barh(ordered["input"], ordered["mae_increase"], xerr=ordered["std"], color=PALETTE["primary"], ecolor=PALETTE["muted"])
    ax.set(xlabel="Increase in test MAE when the input is shuffled (INR)", title="Which inputs does the model rely on?")
    return save_figure(fig, name)


def explain_prediction(model, record: pd.DataFrame, reference: pd.DataFrame, n_reference: int = 200,
                       random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Approximate per-input effect of ONE flight on its predicted fare.

    effect(input) = prediction(flight) - mean prediction when `input` is replaced
    by values drawn from `reference` (training rows). Positive = pushes the fare up.
    The effects are one-at-a-time and do not sum exactly to the total difference
    from the average fare because inputs interact; they are meant as guidance.
    """
    if len(record) != 1:
        raise ValueError("explain_prediction expects exactly one record.")
    reference = reference.sample(n=min(n_reference, len(reference)), random_state=random_state).reset_index(drop=True)
    full_prediction = float(model.predict(record)[0])

    rows = []
    for label, columns in INPUT_GROUPS.items():
        replicated = pd.concat([record] * len(reference), ignore_index=True)
        replicated[columns] = reference[columns].to_numpy()
        effect = full_prediction - float(np.mean(model.predict(replicated)))
        rows.append({"input": label, "effect_inr": effect})
    result = pd.DataFrame(rows)
    result["abs_effect"] = result["effect_inr"].abs()
    return result.sort_values("abs_effect", ascending=False).drop(columns="abs_effect").reset_index(drop=True)


def summarize_effects(effects: pd.DataFrame, top: int = 3, minimum_inr: float = 100.0) -> list[str]:
    """Turn the effect table into short plain-English sentences (largest first)."""
    sentences = []
    for row in effects.head(top).itertuples():
        if abs(row.effect_inr) < minimum_inr:
            continue
        verb = "raises" if row.effect_inr > 0 else "lowers"
        sentences.append(f"**{row.input}** {verb} the estimate by about ₹{abs(row.effect_inr):,.0f} "
                         f"compared with a typical flight in the dataset.")
    return sentences or ["No single input moves this estimate by more than a few hundred rupees."]
