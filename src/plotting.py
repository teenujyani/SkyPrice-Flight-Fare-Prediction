"""Shared matplotlib/seaborn styling and figure saving."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: works on servers / WSL without a display
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from src import config  # noqa: E402

PALETTE = {"primary": "#1F6FEB", "accent": "#F59E0B", "dark": "#0B1F3A", "muted": "#94A3B8", "bad": "#DC2626"}


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 130, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid.axis": "y",
    })


def save_figure(fig, name: str, directory: Path | None = None) -> Path:
    directory = directory or config.PLOTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
