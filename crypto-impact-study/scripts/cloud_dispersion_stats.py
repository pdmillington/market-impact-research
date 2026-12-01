"""How much of a bar's return the binned conditional mean explains: raw vs normalised.

For the N = 4,000 bars behind figure 02a, on two bases:
    raw         x = Q (BTC),       y = r (bps)
    normalised  x = Q / V_24h,     y = r / sigma_24h
each bar is assigned to one of 30 equal-count bins of x (pd.qcut, as in
PowerLawImpact cell 16 and the notebook's plot-data cell), and

    R^2 = 1 - sum_t (y_t - ybar_bin(t))^2 / sum_t (y_t - ybar)^2,

the share of the return variance explained by the 30 bin means. This is a
contemporaneous, in-sample description of dispersion around the binned curve,
not a forecast. Pearson and Spearman correlations of x and y are reported too.

Reads tables/power_law_raw_cloud_bars.parquet and
tables/power_law_normalised_cloud_bars.parquet (PowerLawImpact plot-data cell);
writes tables/power_law_cloud_dispersion.csv.

    python crypto-impact-study/scripts/cloud_dispersion_stats.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

STUDY = Path(__file__).resolve().parents[1]
TABLES = STUDY / "reports" / "redo" / "paper" / "tables"
N_BINS = 30


def dispersion(x: pd.Series, y: pd.Series) -> dict:
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    data["bin"] = pd.qcut(data["x"], q=N_BINS, labels=False, duplicates="drop")
    bin_mean = data.groupby("bin")["y"].transform("mean")
    total = float(((data["y"] - data["y"].mean()) ** 2).sum())
    within = float(((data["y"] - bin_mean) ** 2).sum())
    return {
        "bars": len(data),
        "bins": int(data["bin"].nunique()),
        "binned_r_squared": 1.0 - within / total,
        "pearson": float(np.corrcoef(data["x"], data["y"])[0, 1]),
        "spearman": float(stats.spearmanr(data["x"], data["y"])[0]),
    }


def main() -> None:
    raw = pd.read_parquet(TABLES / "power_law_raw_cloud_bars.parquet")
    norm = pd.read_parquet(TABLES / "power_law_normalised_cloud_bars.parquet")
    rows = [
        {"basis": "raw", **dispersion(raw["signed_imbalance"], raw["log_return_bps"])},
        {"basis": "normalised", **dispersion(norm["normalised_signed_imbalance"],
                                             norm["normalised_return"])},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "power_law_cloud_dispersion.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
