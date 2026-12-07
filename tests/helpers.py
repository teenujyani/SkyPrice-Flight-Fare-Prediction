"""Small synthetic datasets so most tests do not depend on the real Kaggle file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_raw_frame(n: int = 60, seed: int = 0, with_price: bool = True) -> pd.DataFrame:
    """Kaggle-format rows with a price that depends on stops/airline (so models can learn it)."""
    rng = np.random.default_rng(seed)
    airlines = rng.choice(["IndiGo", "Jet Airways", "Air India", "SpiceJet"], size=n)
    stops = rng.choice(["non-stop", "1 stop", "2 stops"], size=n, p=[0.4, 0.45, 0.15])
    stop_count = pd.Series(stops).map({"non-stop": 0, "1 stop": 1, "2 stops": 2}).to_numpy()
    dep_hour = rng.integers(0, 24, size=n)
    duration = 90 + stop_count * 400 + rng.integers(0, 120, size=n)
    arrival_total = (dep_hour * 60 + duration) % 1440
    frame = pd.DataFrame({
        "Airline": airlines,
        "Date_of_Journey": [f"{d}/0{m}/2019" for d, m in zip(rng.integers(1, 28, n), rng.integers(3, 7, n))],
        "Source": rng.choice(["Delhi", "Kolkata"], size=n),
        "Destination": rng.choice(["Cochin", "Banglore"], size=n),
        "Dep_Time": [f"{h:02d}:00" for h in dep_hour],
        "Arrival_Time": [f"{t // 60:02d}:{t % 60:02d}" for t in arrival_total],
        "Duration": [f"{d // 60}h {d % 60}m" for d in duration],
        "Total_Stops": stops,
        "Additional_Info": rng.choice(["No info", "In-flight meal not included"], size=n),
    })
    if with_price:
        base = 3000 + stop_count * 3500 + (airlines == "Jet Airways") * 2500
        frame["Price"] = (base + rng.integers(-300, 300, size=n)).astype(int)
    return frame
