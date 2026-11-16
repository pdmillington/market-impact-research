"""Robustness reruns for the activity-surface table (paper section 7.5).

Two checks, both on the headline set N = 250..16,000 (N = 100 identifies only R_N/Q_N, A3f):

1. Event-price rules. The four rules of event_price_rule_robustness.py (E3) refitted on
   N = 250..16,000 instead of all eight N, so they compare directly with the headline fit.
   within_last is the current rule and should reproduce the headline fit.

2. Early period, 2019-10..2020-12, with the shape fixed. The free fit in
   activity_surface_n250_2021_2026/robustness.csv moves alpha and beta as well as gamma
   (eta), so its eta is not comparable with the headline. Here alpha and beta are fixed at
   the headline values (activity surface, and separately P&B for the gamma = 1 benchmark)
   and only gamma and the per-N scales are fitted. The free fit is repeated for reference,
   and gamma gets a month-block bootstrap (15 months, so the interval is indicative).

Output: OUT/{early_fixed_shape,early_gamma_bootstrap,price_rule_fits}.csv
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "crypto-impact-study" / "src"), str(REPO / "crypto-impact-study" / "scripts"),
                str(REPO / "shared-methodology" / "src")]

import event_price_rule_robustness as epr  # noqa: E402
import run_activity_surface as surface  # noqa: E402
from crypto_impact.pb_collapse import pb_shape  # noqa: E402
from crypto_impact.pb_surface import SurfaceFit, _clipped_sigma, aggregate_cells  # noqa: E402

N_HEADLINE = (250, 500, 1000, 2000, 4000, 8000, 16000)
OUT = REPO / "crypto-impact-study" / "reports" / "redo" / "surface_robustness_rerun"
HEADLINE_FITS = REPO / "crypto-impact-study" / "reports" / "redo" / "activity_surface_n250_2021_2026" / "fits.csv"


def fit_fixed_shape(cells: pd.DataFrame, alpha: float, beta: float, gamma: float | None,
                    initial: SurfaceFit | None = None, n_starts: int = 6, random_state: int = 1207) -> SurfaceFit:
    """As pb_surface.fit_activity_surface, but with (alpha, beta) held fixed."""

    n_values = tuple(sorted(cells["n_events"].unique()))
    position = cells["n_events"].map({n: i for i, n in enumerate(n_values)}).to_numpy()
    side, y = cells["side"].to_numpy(), cells["mean_y"].to_numpy()
    logz, loga = cells["mean_logz"].to_numpy(), cells["mean_loga"].to_numpy()
    sigma = _clipped_sigma(cells)
    k = len(n_values)
    free_gamma = gamma is None
    seed_gamma = 0.5 if free_gamma else float(gamma)
    x_seed = np.exp(logz + seed_gamma * loga)
    q0 = np.array([np.median(x_seed[position == i]) for i in range(k)])
    r0 = np.array([max(np.quantile(np.abs(y[position == i]), 0.90), 1e-10) for i in range(k)])
    base = np.r_[[seed_gamma] if free_gamma else [], np.log(q0), np.log(r0)]
    lower = np.r_[[-0.5] if free_gamma else [], np.log(q0) - 6, np.log(r0) - 6]
    upper = np.r_[[1.8] if free_gamma else [], np.log(q0) + 6, np.log(r0) + 6]
    off = 1 if free_gamma else 0

    def unpack(p):
        g = p[0] if free_gamma else seed_gamma
        return g, np.exp(p[off:off + k]), np.exp(p[off + k:])

    def residuals(p):
        g, q, r = unpack(p)
        x = np.exp(logz + g * loga) / q[position]
        return (y - side * r[position] * pb_shape(x, alpha, beta)) / sigma

    starts = []
    if initial is not None:
        sc = initial.scales.set_index("n_events").loc[list(n_values)]
        starts.append(np.r_[[initial.gamma] if free_gamma else [], np.log(sc["q_scale"]), np.log(sc["r_scale"])])
    rng = np.random.default_rng(random_state)
    starts.append(base)
    while len(starts) < n_starts:
        draw = base + rng.normal(0, 0.20, len(base))
        if free_gamma:
            draw[0] = rng.uniform(0.0, 1.2)
        starts.append(draw)
    best = None
    for start in starts:
        result = least_squares(residuals, np.clip(start, lower + 1e-8, upper - 1e-8), bounds=(lower, upper),
                               loss="soft_l1", f_scale=1.0, max_nfev=20_000)
        objective = float(np.sum(2 * (np.sqrt(1 + result.fun ** 2) - 1)))
        if best is None or objective < best[0]:
            best = (objective, result)
    g, q, r = unpack(best[1].x)
    scales = pd.DataFrame({"n_events": n_values, "q_scale": q, "r_scale": r})
    return SurfaceFit(float(alpha), float(beta), float(g), scales, best[0], bool(best[1].success), not free_gamma)


def price_rules() -> pd.DataFrame:
    blocks = epr.build_blocks()
    rows = []
    for rule in epr.RULES:
        stats = []
        for n in N_HEADLINE:
            b = blocks[n].assign(log_return=blocks[n][rule]).dropna(subset=["log_return"])
            stats.append(surface.stats_for(surface.arrays_from_blocks(b, n, epr.START), n, None, "y_vol"))
        cells = aggregate_cells(pd.concat(stats, ignore_index=True))
        for name, fit in surface.fit_all(cells).items():
            rows.append(surface.fit_row(name, fit, cells, {"rule": rule, "sample": "2021-01..2026-08"}))
        print(rule, {k: rows[-1][k] for k in ("gamma", "alpha", "beta", "weighted_rmse", "cells")}, flush=True)
    return pd.DataFrame(rows)


def early_period(root: Path, bootstrap: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    headline = pd.read_csv(HEADLINE_FITS)
    headline = headline.loc[headline["n_events"].isna()].set_index("model")
    shapes = {"activity_surface": (None, headline.loc["activity_surface"]),
              "pb_gamma_1": (1.0, headline.loc["pb_gamma_1"])}

    arrays = {n: surface.load_arrays(root, n, "2019-09", "2019-10", "2020-12") for n in N_HEADLINE}
    stats = pd.concat([surface.stats_for(arrays[n], n, None, "y_vol") for n in N_HEADLINE], ignore_index=True)
    cells = aggregate_cells(stats)
    extra = {"sample": "2019-10..2020-12", "response": "log_return / trailing 24h vol"}

    rows, fixed = [], {}
    for name, (g, h) in shapes.items():
        fit = fit_fixed_shape(cells, h["alpha"], h["beta"], g)
        fixed[name] = fit
        rows.append(surface.fit_row(name, fit, cells, {**extra, "shape": "fixed at 2021-2026 headline"}))
    for name, fit in surface.fit_all(cells, n_starts=6).items():
        if name in shapes:
            rows.append(surface.fit_row(name, fit, cells, {**extra, "shape": "free"}))
    # With >= 100 bars per cell, 2019-2020 has no cells at N = 8,000 and 16,000 and only part of
    # N = 4,000, so eta there is effectively an N = 250..4,000 estimate. Since eta rises with N,
    # compare it with 2021-2026 restricted to the same N and the same fixed shape.
    present = tuple(sorted(cells["n_events"].unique()))
    late = {n: surface.load_arrays(root, n, "2020-12", "2021-01", "2026-08") for n in present}
    late_cells = aggregate_cells(pd.concat([surface.stats_for(late[n], n, None, "y_vol") for n in present],
                                           ignore_index=True))
    late_extra = {"sample": "2021-01..2026-08", "response": "log_return / trailing 24h vol"}
    for name, (g, h) in shapes.items():
        fit = fit_fixed_shape(late_cells, h["alpha"], h["beta"], g)
        rows.append(surface.fit_row(name, fit, late_cells, {**late_extra, "shape": "fixed at 2021-2026 headline"}))
    table = pd.DataFrame(rows)
    table["n_set"] = [",".join(str(n) for n in present)] * len(table)
    print(table[["model", "sample", "shape", "gamma", "alpha", "beta", "weighted_rmse", "cells"]].to_string(index=False),
          flush=True)

    h = headline.loc["activity_surface"]
    months = np.array(sorted(stats["month"].unique()))
    rng = np.random.default_rng(2019)
    draws = []
    for i in range(bootstrap):
        weight = pd.Series(rng.choice(months, len(months), replace=True)).value_counts()
        resampled = aggregate_cells(stats, weights=weight)
        resampled = resampled.loc[resampled["n_events"].isin(present)]
        fit = fit_fixed_shape(resampled, h["alpha"], h["beta"], None, initial=fixed["activity_surface"], n_starts=1)
        draws.append({"replicate": i, "gamma": fit.gamma})
    draws = pd.DataFrame(draws)
    print("bootstrap gamma 2.5/50/97.5%:", draws["gamma"].quantile([0.025, 0.5, 0.975]).round(3).tolist(), flush=True)
    return table, draws


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    early, draws = early_period(REPO / "shared-data")
    early.to_csv(OUT / "early_fixed_shape.csv", index=False)
    draws.to_csv(OUT / "early_gamma_bootstrap.csv", index=False)
    price_rules().to_csv(OUT / "price_rule_fits.csv", index=False)


if __name__ == "__main__":
    main()
