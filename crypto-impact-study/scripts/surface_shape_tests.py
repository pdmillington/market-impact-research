"""Shape robustness tests for the activity surface (paper section 7.5).

Headline surface: E[y | q, nu, N] = side * I*_N * F(q nu^eta / Q_N), F(w) = w / (1 + |w|^alpha)^(beta/alpha),
fitted on N = 250..16,000, 2021-01..2026-08 (run_activity_surface.py, tag activity_surface_n250_2021_2026).

alpha and beta are not separately identified, so every test reports fit quality rather than the shape
parameters (columns of shape_tests.csv):
- rmse_free: standardised RMSE (pb_surface.weighted_rmse) with the shape free;
- rmse_fixed: the same with (alpha, beta) fixed at the headline values, eta and the scales refitted;
- rmse_pb: the P&B benchmark (eta = 1, shape free) on the same cells;
- eta_free, eta_fixed.
Standardised RMSEs are comparable within a row (same cells and SEs), not across rows that change the cells,
grid or weights.

Groups:
A. Functional form: F replaced by a monotone piecewise-linear h(log x) on K = 8, 12 knots (quantiles of the
   pooled log x at the starting values), |E y| = I*_N exp(h(log x)), Q_N = I*_N = 1 at N = 1,000. In sample
   and out of sample (expanding window, test years 2023-2026, as in oos.csv).
B. Shape stability: buy vs sell (separate shape and scales with a common eta; everything separate), calendar
   year (full-sample cuts, as gamma_by_year.csv), N (per-N fits; free fits from fits.csv), early period
   (2019-10..2020-12, from surface_robustness_rerun; refitted here only for the overlay curve).
C. Estimation choices, one at a time: grid (10, 5) and (40, 20); min_obs 50 and 400; SE clipping none and
   (0.05, 0.95); loss "linear".
D. Data construction: event-price rules (from surface_robustness_rerun/price_rule_fits.csv, no fixed-shape
   fit there); sigma window 6h and 7D; V_24h window 6h and 7D (redefines nu, so eta is not comparable with
   the headline); excluding the top 1% and 2% of UTC days by realised variance (sum of squared N = 250 bar log
   returns), applied to day-level statistics on the headline cuts.
E. Noise yardstick: day-clustered (CR1) cell SEs from day-level statistics; the headline fits evaluated with
   them, and refitted with them as weights.

Outputs in reports/redo/surface_shape_tests/:
- shape_tests.csv (one row per fit set; extra columns: objective_free, rmse_pbf_surface, at_bound, note);
- shape_curves.csv (test, variant, log_w, F): fitted F on a grid over the pooled headline support of log w;
  P&B-form fits in their own rescaled coordinate, the flexible h in headline units (Headline.curve);
- shape_cell_points.csv: headline cells on the same axes (for the overlay figure);
- noise_yardstick.csv: clustered / i.i.d. SE ratio by N (median and quartiles).
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "crypto-impact-study" / "src"), str(REPO / "crypto-impact-study" / "scripts"),
                str(REPO / "shared-methodology" / "src")]

import run_activity_surface as surface  # noqa: E402
from crypto_impact.pb_collapse import pb_shape  # noqa: E402
from crypto_impact.pb_surface import (  # noqa: E402
    SurfaceFit, _clipped_sigma, _objective, aggregate_cells, fit_activity_surface, fit_fixed_shape,
)
from crypto_market_data.months import iter_months  # noqa: E402

N_HEADLINE = (250, 500, 1000, 2000, 4000, 8000, 16000)
REF_N = 1000
REDO = REPO / "crypto-impact-study" / "reports" / "redo"
HEADLINE = REDO / "activity_surface_n250_2021_2026"
RERUN = REDO / "surface_robustness_rerun"
OUT = REDO / "surface_shape_tests"
RESPONSE = "y_vol"
CLIP = (0.10, 0.90)
TEST_YEARS = (2023, 2024, 2025, 2026)
GRIDS = ((10, 5), (40, 20))
WINDOWS = (("vol_window", "6h"), ("vol_window", "7D"), ("volume_window", "6h"), ("volume_window", "7D"))
EXTREME_SHARES = (0.01, 0.02)
KNOTS = (8, 12)
T0 = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {message}", flush=True)


def n_set(cells: pd.DataFrame) -> str:
    return ",".join(str(int(n)) for n in sorted(cells["n_events"].unique()))


def std_rmse(cells: pd.DataFrame, prediction: np.ndarray, clip=CLIP) -> float:
    """pb_surface.weighted_rmse for any prediction (cells without a prediction are dropped)."""

    sigma = _clipped_sigma(cells, clip)
    resid = (cells["mean_y"].to_numpy() - prediction) / sigma
    return float(np.sqrt(np.nanmean(resid ** 2)))


def at_bound(fit: SurfaceFit, shape_free: bool) -> list[str]:
    flags = []
    if shape_free:
        for name, value, lo, hi in (("alpha", fit.alpha, 0.10, 8.0), ("beta", fit.beta, 0.01, 5.0)):
            if np.isclose(value, lo, rtol=1e-4) or np.isclose(value, hi, rtol=1e-4):
                flags.append(f"{name}={value:.3g}")
    if not fit.gamma_fixed and (abs(fit.gamma + 0.5) < 1e-4 or abs(fit.gamma - 1.8) < 1e-4):
        flags.append(f"eta={fit.gamma:.3g}")
    return flags


class Headline:
    """Headline free-shape fit, used for the fixed shape, warm starts and the curve units."""

    def __init__(self, fit: SurfaceFit, cells: pd.DataFrame):
        self.fit = fit
        sc = fit.scales.set_index("n_events")
        self.q_ref, self.r_ref = sc.loc[REF_N, "q_scale"], sc.loc[REF_N, "r_scale"]
        q = cells["n_events"].map(sc["q_scale"]).to_numpy()
        self.log_w = cells["mean_logz"].to_numpy() + fit.gamma * cells["mean_loga"].to_numpy() - np.log(q)
        self.grid = np.linspace(self.log_w.min(), self.log_w.max(), 200)

    def curve(self, test: str, variant: str, fit) -> pd.DataFrame:
        """Fitted F on the common log w grid (the pooled headline support).

        A P&B-form fit is drawn in its own rescaled coordinate, F(w) = w / (1 + w^alpha)^(beta/alpha),
        so its own eta and scales do not shift the curve. The flexible h has no normalisation of its
        own, so it is drawn in headline units: its N = 1,000 response divided by the headline
        I*_1000 against w = q nu^eta / headline Q_1000 (equivalent while its eta equals the headline's)."""

        if isinstance(fit, FlexibleFit):
            f = np.exp(fit.h(self.grid + np.log(self.q_ref)) - np.log(self.r_ref))
        else:
            f = pb_shape(np.exp(self.grid), fit.alpha, fit.beta)
        return pd.DataFrame({"test": test, "variant": variant, "log_w": self.grid, "F": f})


def fit_set(cells: pd.DataFrame, head: Headline | None, *, loss="soft_l1", clip=CLIP, n_starts=8,
            initial: SurfaceFit | None = None) -> dict:
    """Free-shape surface, headline-shape surface (eta free) and P&B (eta = 1) on the same cells."""

    free = fit_activity_surface(cells, n_starts=n_starts, loss=loss, clip=clip, initial=initial)
    h = head.fit if head is not None else free
    warm = head.fit if head is not None and set(cells["n_events"]) <= set(head.fit.scales["n_events"]) else None
    fixed = fit_fixed_shape(cells, h.alpha, h.beta, None, initial=warm, loss=loss, clip=clip)
    pb = fit_activity_surface(cells, gamma=1.0, n_starts=n_starts, loss=loss, clip=clip)
    return {"free": free, "fixed": fixed, "pb": pb}


def row(group: str, test: str, variant: str, cells: pd.DataFrame, fits: dict, sample="2021-01..2026-08",
        clip=CLIP, note="") -> dict:
    free, fixed, pb = fits.get("free"), fits.get("fixed"), fits.get("pb")
    flags = (at_bound(free, True) if free is not None else []) + (at_bound(fixed, False) if fixed is not None else []) \
        + ([f"pb:{f}" for f in at_bound(pb, True)] if pb is not None else [])
    out = {"group": group, "test": test, "variant": variant, "n_set": n_set(cells), "sample": sample, "cells": len(cells),
           "eta_free": free.gamma if free is not None else np.nan,
           "alpha_free": free.alpha if free is not None else np.nan,
           "beta_free": free.beta if free is not None else np.nan,
           "rmse_free": std_rmse(cells, free.predict(cells), clip) if free is not None else np.nan,
           "eta_fixed": fixed.gamma if fixed is not None else np.nan,
           "rmse_fixed": std_rmse(cells, fixed.predict(cells), clip) if fixed is not None else np.nan,
           "rmse_pb": std_rmse(cells, pb.predict(cells), clip) if pb is not None else np.nan,
           "converged": all(f.converged for f in (free, fixed, pb) if f is not None),
           "objective_free": free.objective if free is not None else np.nan,
           "rmse_pbf_surface": np.nan, "at_bound": ";".join(flags), "note": note}
    log(f"{group} {test} {variant}: eta {out['eta_free']:.3f}/{out['eta_fixed']:.3f} rmse free {out['rmse_free']:.3f} "
        f"fixed {out['rmse_fixed']:.3f} pb {out['rmse_pb']:.3f} cells {len(cells)} {out['at_bound']}")
    return out


# --- A. Flexible F ---------------------------------------------------------------------------------------

class FlexibleFit:
    """|E y| = I*_N exp(h(log x)), x = q nu^eta / Q_N, h piecewise linear with non-negative slopes."""

    def __init__(self, gamma, knots, c0, slopes, scales, objective, converged):
        self.gamma, self.knots, self.c0, self.slopes = gamma, knots, c0, slopes
        self.scales, self.objective, self.converged = scales, objective, converged
        self.gamma_fixed = False

    def h(self, u: np.ndarray) -> np.ndarray:
        return _piecewise(u, self.knots, self.c0, self.slopes)

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        sc = self.scales.set_index("n_events")
        q = cells["n_events"].map(sc["q_scale"]).to_numpy()
        r = cells["n_events"].map(sc["r_scale"]).to_numpy()
        u = cells["mean_logz"].to_numpy() + self.gamma * cells["mean_loga"].to_numpy() - np.log(q)
        return cells["side"].to_numpy() * r * np.exp(np.minimum(self.h(u), 50.0))


def _piecewise(u, knots, c0, slopes):
    values = c0 + np.r_[0.0, np.cumsum(slopes * np.diff(knots))]
    inner = np.interp(u, knots, values)
    below, above = u < knots[0], u > knots[-1]
    inner = np.where(below, values[0] + slopes[0] * (u - knots[0]), inner)
    return np.where(above, values[-1] + slopes[-1] * (u - knots[-1]), inner)


def fit_flexible(cells: pd.DataFrame, start: SurfaceFit, n_knots: int, clip=CLIP) -> FlexibleFit:
    """Flexible-F surface started from a P&B-F surface fit; knots at quantiles of the starting log x."""

    n_values = tuple(sorted(cells["n_events"].unique()))
    others = [n for n in n_values if n != REF_N]
    pos = cells["n_events"].map({n: i for i, n in enumerate(n_values)}).to_numpy()
    ref = n_values.index(REF_N)
    side, y = cells["side"].to_numpy(), cells["mean_y"].to_numpy()
    logz, loga = cells["mean_logz"].to_numpy(), cells["mean_loga"].to_numpy()
    sigma = _clipped_sigma(cells, clip)
    sc = start.scales.set_index("n_events").loc[list(n_values)]
    log_q0 = np.log(sc["q_scale"].to_numpy() / sc.loc[REF_N, "q_scale"])
    log_r0 = np.log(sc["r_scale"].to_numpy() / sc.loc[REF_N, "r_scale"])
    u0 = logz + start.gamma * loga - log_q0[pos]
    knots = np.quantile(u0, np.linspace(0, 1, n_knots))
    h0 = np.log(sc.loc[REF_N, "r_scale"]) + np.log(pb_shape(np.exp(knots) / sc.loc[REF_N, "q_scale"], start.alpha, start.beta))
    slopes0 = np.maximum(np.diff(h0) / np.diff(knots), 1e-3)
    theta0 = np.log(np.expm1(slopes0))
    k = len(n_values)
    keep = np.array([i != ref for i in range(k)])

    def unpack(p):
        g, c0, theta = p[0], p[1], p[2:n_knots + 1]
        lq, lr = np.zeros(k), np.zeros(k)
        lq[keep], lr[keep] = p[n_knots + 1:n_knots + k], p[n_knots + k:]
        return g, c0, np.logaddexp(0, theta), lq, lr

    def residuals(p):
        g, c0, slopes, lq, lr = unpack(p)
        u = logz + g * loga - lq[pos]
        return (y - side * np.exp(lr[pos] + np.minimum(_piecewise(u, knots, c0, slopes), 50.0))) / sigma

    base = np.r_[start.gamma, h0[0], theta0, log_q0[keep], log_r0[keep]]
    lower = np.r_[-0.5, np.full(len(base) - 1, -np.inf)]
    upper = np.r_[1.8, np.full(len(base) - 1, np.inf)]
    best = None
    for shift in (0.0, -0.1, 0.1):
        start_p = base.copy()
        start_p[0] = np.clip(base[0] + shift, -0.49, 1.79)
        result = least_squares(residuals, start_p, bounds=(lower, upper), loss="soft_l1", f_scale=1.0, max_nfev=20_000)
        objective = _objective(result.fun, "soft_l1")
        if best is None or objective < best[0]:
            best = (objective, result)
    g, c0, slopes, lq, lr = unpack(best[1].x)
    scales = pd.DataFrame({"n_events": n_values, "q_scale": np.exp(lq), "r_scale": np.exp(lr)})
    return FlexibleFit(float(g), knots, float(c0), slopes, scales, best[0], bool(best[1].success))


def flexible_row(test, variant, cells, flex: FlexibleFit, head_row: dict, sample="2021-01..2026-08", note="") -> dict:
    flags = [f"min knot slope={flex.slopes.min():.2g}"] if flex.slopes.min() < 1e-3 else []
    if abs(flex.gamma + 0.5) < 1e-4 or abs(flex.gamma - 1.8) < 1e-4:
        flags.append(f"eta={flex.gamma:.3g}")
    out = {"group": "A", "test": test, "variant": variant, "n_set": n_set(cells), "sample": sample, "cells": len(cells),
           "eta_free": flex.gamma, "alpha_free": np.nan, "beta_free": np.nan,
           "rmse_free": std_rmse(cells, flex.predict(cells)),
           "eta_fixed": head_row["eta_fixed"], "rmse_fixed": head_row["rmse_fixed"], "rmse_pb": head_row["rmse_pb"],
           "converged": flex.converged, "objective_free": flex.objective, "rmse_pbf_surface": head_row["rmse_free"],
           "at_bound": ";".join(flags), "note": note}
    log(f"A {test} {variant}: eta {flex.gamma:.3f} rmse flexible {out['rmse_free']:.3f} vs P&B-F {head_row['rmse_free']:.3f} "
        f"min slope {flex.slopes.min():.3g} {out['at_bound']}")
    return out


# --- B1. Sides --------------------------------------------------------------------------------------------

class SideFit:
    def __init__(self, gamma, shapes, scales, objective, converged):
        self.gamma, self.shapes, self.scales = gamma, shapes, scales   # dicts keyed by side (-1, 1)
        self.objective, self.converged = objective, converged

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        out = np.full(len(cells), np.nan)
        for s in (-1, 1):
            mask = (cells["side"] == s).to_numpy()
            sub, sc = cells.loc[mask], self.scales[s].set_index("n_events")
            x = np.exp(sub["mean_logz"].to_numpy() + self.gamma * sub["mean_loga"].to_numpy()) / sub["n_events"].map(sc["q_scale"]).to_numpy()
            out[mask] = s * sub["n_events"].map(sc["r_scale"]).to_numpy() * pb_shape(x, *self.shapes[s])
        return out


def fit_sides_common_eta(cells: pd.DataFrame, inits: dict, gamma0: float, shape: tuple | None = None,
                         clip=CLIP) -> SideFit:
    """Separate scales (and shape, unless `shape` fixes it) for buy and sell cells, one common eta."""

    n_values = tuple(sorted(cells["n_events"].unique()))
    k = len(n_values)
    pos = cells["n_events"].map({n: i for i, n in enumerate(n_values)}).to_numpy()
    sidx = (cells["side"].to_numpy() > 0).astype(int)
    side, y = cells["side"].to_numpy(), cells["mean_y"].to_numpy()
    logz, loga = cells["mean_logz"].to_numpy(), cells["mean_loga"].to_numpy()
    sigma = _clipped_sigma(cells, clip)
    free_shape = shape is None
    width = (2 if free_shape else 0) + 2 * k
    base, lower, upper = [gamma0], [-0.5], [1.8]
    for s in (-1, 1):
        init = inits[s]
        sc = init.scales.set_index("n_events").loc[list(n_values)]
        lq, lr = np.log(sc["q_scale"].to_numpy()), np.log(sc["r_scale"].to_numpy())
        if free_shape:
            base += [np.log(init.alpha), np.log(init.beta)]
            lower += [np.log(0.10), np.log(0.01)]
            upper += [np.log(8.0), np.log(5.0)]
        base += [*lq, *lr]
        lower += [*(lq - 6), *(lr - 6)]
        upper += [*(lq + 6), *(lr + 6)]
    base, lower, upper = np.array(base), np.array(lower), np.array(upper)

    def unpack(p):
        g, out = p[0], {}
        for j, s in enumerate((-1, 1)):
            block = p[1 + j * width:1 + (j + 1) * width]
            ab = tuple(np.exp(block[:2])) if free_shape else shape
            off = 2 if free_shape else 0
            out[s] = (ab, np.exp(block[off:off + k]), np.exp(block[off + k:]))
        return g, out

    def residuals(p):
        g, par = unpack(p)
        alpha = np.where(sidx == 1, par[1][0][0], par[-1][0][0])
        beta = np.where(sidx == 1, par[1][0][1], par[-1][0][1])
        q = np.where(sidx == 1, par[1][1][pos], par[-1][1][pos])
        r = np.where(sidx == 1, par[1][2][pos], par[-1][2][pos])
        x = np.exp(logz + g * loga) / q
        f = x / np.power(1.0 + np.power(np.abs(x), alpha), beta / alpha)
        return (y - side * r * f) / sigma

    result = least_squares(residuals, np.clip(base, lower + 1e-8, upper - 1e-8), bounds=(lower, upper),
                           loss="soft_l1", f_scale=1.0, max_nfev=20_000)
    g, par = unpack(result.x)
    shapes = {s: tuple(float(v) for v in par[s][0]) for s in (-1, 1)}
    scales = {s: pd.DataFrame({"n_events": n_values, "q_scale": par[s][1], "r_scale": par[s][2]}) for s in (-1, 1)}
    return SideFit(float(g), shapes, scales, _objective(result.fun, "soft_l1"), bool(result.success))


# --- E. Day-clustered SEs ---------------------------------------------------------------------------------

def clustered_cells(cells: pd.DataFrame, day_stats: pd.DataFrame) -> pd.DataFrame:
    """Cells with CR1 day-clustered standard errors of the cell mean (cell grid unchanged)."""

    keys = ["n_events", "side", "iz", "ia"]
    d = day_stats.merge(cells[keys + ["mean_y", "count"]].rename(columns={"count": "cell_count"}), on=keys, how="inner")
    d["u2"] = (d["sum_y"] - d["count"] * d["mean_y"]) ** 2
    g = d.groupby(keys).agg(u2=("u2", "sum"), days=("u2", "size"), count=("count", "sum")).reset_index()
    out = cells.merge(g[keys + ["u2", "days", "count"]].rename(columns={"count": "day_count"}), on=keys, how="left")
    assert (out["day_count"] == out["count"]).all(), "day-level and monthly cell counts differ"
    variance = out["days"] / (out["days"] - 1) * out["u2"] / out["count"] ** 2
    out["iid_standard_error"] = out["standard_error"]
    out["standard_error"] = np.sqrt(variance)
    return out.drop(columns=["u2", "day_count"])


# --- data ----------------------------------------------------------------------------------------------

def build_stats(root: Path) -> dict:
    primary = sorted(surface.month_index(m) for m in iter_months("2021-01", "2026-08"))
    parts = {"headline": [], "day": [], "fold": {y: [] for y in TEST_YEARS}, "grid": {g: [] for g in GRIDS},
             "window": {w: [] for w in WINDOWS}}
    daily_rv = None
    for n in N_HEADLINE:
        blocks = surface.load_blocks(root, n, "2020-12", "2026-08")
        arrays = surface.arrays_from_blocks(blocks, n, "2021-01")
        parts["headline"].append(surface.stats_for(arrays, n, None, RESPONSE))
        parts["day"].append(surface.stats_for(arrays, n, None, RESPONSE, period="day"))
        for g in GRIDS:
            parts["grid"][g].append(surface.stats_for(arrays, n, None, RESPONSE, *g))
        for year in TEST_YEARS:
            parts["fold"][year].append(surface.stats_for(arrays, n, {m for m in primary if m // 12 < year}, RESPONSE))
        if n == 250:
            ok = np.isfinite(arrays["y"])
            daily_rv = pd.Series(arrays["y"][ok] ** 2).groupby(arrays["day"][ok]).sum()
        del arrays
        for key, value in WINDOWS:
            alt = surface.arrays_from_blocks(blocks, n, "2021-01", **{key: value})
            parts["window"][(key, value)].append(surface.stats_for(alt, n, None, RESPONSE))
            del alt
        del blocks
        log(f"N={n}: statistics built")
    cat = lambda frames: pd.concat(frames, ignore_index=True)  # noqa: E731
    return {"headline": cat(parts["headline"]), "day": cat(parts["day"]), "daily_rv": daily_rv, "months": primary,
            "fold": {y: cat(v) for y, v in parts["fold"].items()}, "grid": {g: cat(v) for g, v in parts["grid"].items()},
            "window": {w: cat(v) for w, v in parts["window"].items()}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    root = REPO / "shared-data"
    data = build_stats(root)
    rows, curves = [], []

    # Headline: must reproduce fits.csv exactly.
    cells = aggregate_cells(data["headline"])
    fits = fit_set(cells, None)
    head = Headline(fits["free"], cells)
    fits["fixed"] = fit_fixed_shape(cells, head.fit.alpha, head.fit.beta, None, initial=head.fit)
    head_row = row("Headline", "headline", "headline", cells, fits)
    rows.append(head_row)
    ref = pd.read_csv(HEADLINE / "fits.csv")
    ref = ref.loc[ref["n_events"].isna()].set_index("model")
    for model, key in (("activity_surface", "free"), ("pb_gamma_1", "pb")):
        for column, value in (("gamma", fits[key].gamma), ("weighted_rmse", std_rmse(cells, fits[key].predict(cells)))):
            log(f"check {model} {column}: here {value!r}, fits.csv {ref.loc[model, column]!r}, diff {value - ref.loc[model, column]:.2e}")
    curves.append(head.curve("headline", "headline", head.fit))
    sc = head.fit.scales.set_index("n_events")
    pd.DataFrame({"n_events": cells["n_events"], "side": cells["side"], "log_w": head.log_w,
                  "scaled_response": cells["side"] * cells["mean_y"] / cells["n_events"].map(sc["r_scale"])}
                 ).to_csv(OUT / "shape_cell_points.csv", index=False)

    # A. Flexible F, in sample and out of sample.
    for k in KNOTS:
        flex = fit_flexible(cells, head.fit, k)
        rows.append(flexible_row("flexible F", f"K={k}", cells, flex, head_row,
                                 note="rmse_fixed: headline shape; rmse_pbf_surface: P&B-F surface, free shape"))
        curves.append(head.curve("flexible F", f"K={k}", flex))
    oos = []
    for year in TEST_YEARS:
        train_months = [m for m in data["months"] if m // 12 < year]
        test_months = [m for m in data["months"] if m // 12 == year]
        train = aggregate_cells(data["fold"][year], months=train_months)
        test = aggregate_cells(data["fold"][year], months=test_months)
        pbf = fit_activity_surface(train, n_starts=6)
        pb = fit_activity_surface(train, gamma=1.0, n_starts=6)
        rec = {"test_year": year, "pbf_surface": std_rmse(test, pbf.predict(test)), "pb": std_rmse(test, pb.predict(test)),
               "pbf_eta": pbf.gamma, "test_cells": len(test)}
        for k in KNOTS:
            flex = fit_flexible(train, pbf, k)
            rec[f"flexible_K{k}"] = std_rmse(test, flex.predict(test))
            rec[f"flexible_K{k}_eta"] = flex.gamma
            rec[f"flexible_K{k}_converged"] = flex.converged
            rec[f"flexible_K{k}_min_slope"] = float(flex.slopes.min())
        oos.append(rec)
        log(f"A OOS {year}: {rec}")
    oos = pd.DataFrame(oos)
    oos.to_csv(OUT / "flexible_oos.csv", index=False)
    old = pd.read_csv(HEADLINE / "oos.csv")
    old = old.loc[old["model"] == "activity_surface"].set_index("test_year")["test_weighted_rmse"]
    log("check OOS P&B-F surface vs oos.csv: " + str((oos.set_index("test_year")["pbf_surface"] - old.reindex(TEST_YEARS)).round(6).to_dict()))
    for k in KNOTS:
        flags = [f"min knot slope={v:.2g} ({y})" for y, v in zip(oos["test_year"], oos[f"flexible_K{k}_min_slope"]) if v < 1e-3]
        rows.append({"group": "A", "test": "flexible F, out of sample", "variant": f"K={k}, mean 2023-2026",
                     "n_set": head_row["n_set"], "sample": "train 2021..t-1, test t", "cells": int(oos["test_cells"].sum()),
                     "eta_free": oos[f"flexible_K{k}_eta"].mean(), "alpha_free": np.nan, "beta_free": np.nan,
                     "rmse_free": oos[f"flexible_K{k}"].mean(), "eta_fixed": np.nan, "rmse_fixed": np.nan,
                     "rmse_pb": oos["pb"].mean(), "converged": bool(oos[f"flexible_K{k}_converged"].all()),
                     "objective_free": np.nan, "rmse_pbf_surface": oos["pbf_surface"].mean(), "at_bound": ";".join(flags),
                     "note": "means over test years of test-year standardised RMSE; rmse_pbf_surface: P&B-F surface "
                             "trained on the same data (no fixed-shape fit: the headline shape uses the test years)"})

    # B1. Sides.
    side_free = {s: fit_set(cells.loc[cells["side"] == s], head, initial=head.fit) for s in (-1, 1)}
    label = {-1: "sell", 1: "buy"}
    for s in (-1, 1):
        sub = cells.loc[cells["side"] == s]
        rows.append(row("B", "side", f"{label[s]} only (shape, eta, scales separate)", sub, side_free[s]))
        curves.append(head.curve("side", label[s], side_free[s]["free"]))
    combined = {}
    for key in ("free", "fixed", "pb"):
        pred = np.full(len(cells), np.nan)
        for s in (-1, 1):
            mask = (cells["side"] == s).to_numpy()
            pred[mask] = side_free[s][key].predict(cells.loc[mask])
        combined[key] = pred
    rows.append({"group": "B", "test": "side", "variant": "separate shape and eta (both sides)", "n_set": head_row["n_set"],
                 "sample": "2021-01..2026-08", "cells": len(cells), "eta_free": np.nan, "alpha_free": np.nan,
                 "beta_free": np.nan, "rmse_free": std_rmse(cells, combined["free"]), "eta_fixed": np.nan,
                 "rmse_fixed": std_rmse(cells, combined["fixed"]), "rmse_pb": std_rmse(cells, combined["pb"]),
                 "converged": all(f.converged for s in (-1, 1) for f in side_free[s].values()),
                 "objective_free": side_free[-1]["free"].objective + side_free[1]["free"].objective,
                 "rmse_pbf_surface": np.nan, "at_bound": "",
                 "note": "objective_free: sum of the two side objectives (each side's SEs clipped within that side); "
                         f"pooled headline objective {head.fit.objective:.1f}"})
    common_free = fit_sides_common_eta(cells, {s: side_free[s]["free"] for s in (-1, 1)}, head.fit.gamma)
    common_fixed = fit_sides_common_eta(cells, {s: side_free[s]["fixed"] for s in (-1, 1)}, head.fit.gamma,
                                        shape=(head.fit.alpha, head.fit.beta))
    shape_flags = [f"{label[s]} {n}={v:.3g}" for s in (-1, 1) for n, v, lo, hi in
                   (("alpha", common_free.shapes[s][0], 0.1, 8.0), ("beta", common_free.shapes[s][1], 0.01, 5.0))
                   if np.isclose(v, lo, rtol=1e-4) or np.isclose(v, hi, rtol=1e-4)]
    rows.append({"group": "B", "test": "side", "variant": "separate shape and scales, common eta", "n_set": head_row["n_set"],
                 "sample": "2021-01..2026-08", "cells": len(cells), "eta_free": common_free.gamma, "alpha_free": np.nan,
                 "beta_free": np.nan, "rmse_free": std_rmse(cells, common_free.predict(cells)),
                 "eta_fixed": common_fixed.gamma, "rmse_fixed": std_rmse(cells, common_fixed.predict(cells)),
                 "rmse_pb": std_rmse(cells, combined["pb"]), "converged": common_free.converged and common_fixed.converged,
                 "objective_free": common_free.objective, "rmse_pbf_surface": np.nan, "at_bound": ";".join(shape_flags),
                 "note": f"shapes (alpha, beta): sell {tuple(round(v, 3) for v in common_free.shapes[-1])}, "
                         f"buy {tuple(round(v, 3) for v in common_free.shapes[1])}; pooled headline objective {head.fit.objective:.1f}; "
                         "rmse_pb: P&B fitted separately by side"})
    log(f"B side common eta: {rows[-1]}")

    # B2. Calendar years (full-sample cuts).
    for year in range(2021, 2027):
        yc = aggregate_cells(data["headline"], months=[m for m in data["months"] if m // 12 == year])
        fy = fit_set(yc, head, n_starts=6, initial=head.fit)
        rows.append(row("B", "year", str(year), yc, fy, sample=str(year)))
        curves.append(head.curve("year", str(year), fy["free"]))

    # B3. N: free and P&B per-N fits from fits.csv; headline shape refitted here.
    per_n = pd.read_csv(HEADLINE / "fits.csv")
    per_n = per_n.loc[per_n["n_events"].notna()].set_index(["model", "n_events"])
    for n in N_HEADLINE:
        sub = cells.loc[cells["n_events"] == n]
        fixed = fit_fixed_shape(sub, head.fit.alpha, head.fit.beta, None, initial=head.fit)
        free = per_n.loc[("independent_N_activity_surface", float(n))]
        pb = per_n.loc[("independent_N_pb_gamma_1", float(n))]
        flags = [f"{c}={free[c]:.3g}" for c, lo, hi in (("alpha", 0.1, 8.0), ("beta", 0.01, 5.0))
                 if np.isclose(free[c], lo, rtol=1e-4) or np.isclose(free[c], hi, rtol=1e-4)] + at_bound(fixed, False)
        rows.append({"group": "B", "test": "N", "variant": f"N={n}", "n_set": str(n), "sample": "2021-01..2026-08",
                     "cells": len(sub), "eta_free": free["gamma"], "alpha_free": free["alpha"], "beta_free": free["beta"],
                     "rmse_free": free["weighted_rmse"], "eta_fixed": fixed.gamma, "rmse_fixed": std_rmse(sub, fixed.predict(sub)),
                     "rmse_pb": pb["weighted_rmse"], "converged": bool(free["converged"]) and fixed.converged and bool(pb["converged"]),
                     "objective_free": free["objective"], "rmse_pbf_surface": np.nan, "at_bound": ";".join(flags),
                     "note": "free and P&B from activity_surface_n250_2021_2026/fits.csv"})
        log(f"B N={n}: {rows[-1]['eta_free']:.3f}/{fixed.gamma:.3f} {rows[-1]['rmse_free']:.3f}/{rows[-1]['rmse_fixed']:.3f}")

    # B4. Early period (Step 0 output); free shape refitted only for the overlay curve.
    early = pd.read_csv(RERUN / "early_fixed_shape.csv")
    e = early.loc[early["sample"] == "2019-10..2020-12"].set_index(["model", "shape"])
    efree, efixed = e.loc[("activity_surface", "free")], e.loc[("activity_surface", "fixed at 2021-2026 headline")]
    epb = e.loc[("pb_gamma_1", "free")]
    rows.append({"group": "B", "test": "early period", "variant": "2019-10..2020-12", "n_set": efree["n_set"],
                 "sample": "2019-10..2020-12", "cells": int(efree["cells"]), "eta_free": efree["gamma"],
                 "alpha_free": efree["alpha"], "beta_free": efree["beta"], "rmse_free": efree["weighted_rmse"],
                 "eta_fixed": efixed["gamma"], "rmse_fixed": efixed["weighted_rmse"], "rmse_pb": epb["weighted_rmse"],
                 "converged": bool(efree["converged"]) and bool(efixed["converged"]) and bool(epb["converged"]),
                 "objective_free": efree["objective"], "rmse_pbf_surface": np.nan, "at_bound": "",
                 "note": "from surface_robustness_rerun/early_fixed_shape.csv; N >= 8,000 has no cells with >= 100 bars"})
    early_present = [int(n) for n in str(efree["n_set"]).split(",")]
    ecells = aggregate_cells(pd.concat([surface.stats_for(surface.load_arrays(root, n, "2019-09", "2019-10", "2020-12"), n, None, RESPONSE)
                                        for n in N_HEADLINE], ignore_index=True))
    efit = fit_activity_surface(ecells, n_starts=6)
    log(f"check early free refit: eta {efit.gamma:.4f} vs {efree['gamma']:.4f}, rmse {std_rmse(ecells, efit.predict(ecells)):.4f} "
        f"vs {efree['weighted_rmse']:.4f}; N present {n_set(ecells)} vs {early_present}")
    curves.append(head.curve("early period", "2019-10..2020-12", efit))

    # C. Estimation choices.
    for g in GRIDS:
        gc = aggregate_cells(data["grid"][g])
        rows.append(row("C", "grid", f"(n_z, n_a) = {g}", gc, fit_set(gc, head)))
    for m in (50, 400):
        mc = aggregate_cells(data["headline"], min_obs=m)
        rows.append(row("C", "min_obs", f"min_obs = {m}", mc, fit_set(mc, head)))
    for clip, name in ((None, "none"), ((0.05, 0.95), "(0.05, 0.95)")):
        rows.append(row("C", "SE clipping", name, cells, fit_set(cells, head, clip=clip), clip=clip,
                        note="RMSE with the same clipping as the fit"))
    rows.append(row("C", "loss", "linear (weighted least squares)", cells, fit_set(cells, head, loss="linear")))

    # D. Data construction.
    rules = pd.read_csv(RERUN / "price_rule_fits.csv").set_index(["rule", "model"])
    for rule in rules.index.get_level_values("rule").unique():
        f, p = rules.loc[(rule, "activity_surface")], rules.loc[(rule, "pb_gamma_1")]
        rows.append({"group": "D", "test": "event price rule", "variant": rule, "n_set": head_row["n_set"],
                     "sample": "2021-01..2026-08", "cells": int(f["cells"]), "eta_free": f["gamma"], "alpha_free": f["alpha"],
                     "beta_free": f["beta"], "rmse_free": f["weighted_rmse"], "eta_fixed": np.nan, "rmse_fixed": np.nan,
                     "rmse_pb": p["weighted_rmse"], "converged": bool(f["converged"]) and bool(p["converged"]),
                     "objective_free": f["objective"], "rmse_pbf_surface": np.nan, "at_bound": "",
                     "note": "from surface_robustness_rerun/price_rule_fits.csv (bars rebuilt; no fixed-shape fit)"})
    for (key, value), stats in data["window"].items():
        wc = aggregate_cells(stats)
        note = "nu redefined (V_24h window changed): eta not comparable with the headline" if key == "volume_window" else ""
        rows.append(row("D", "normalisation window", f"{key} = {value}", wc, fit_set(wc, head), note=note))
    day_cells = aggregate_cells(data["day"])
    assert len(day_cells) == len(cells), "day-level cells differ from the headline cells"
    rv = data["daily_rv"].sort_values(ascending=False)
    for share in EXTREME_SHARES:
        drop = set(rv.index[:int(np.ceil(share * len(rv)))])
        keep = [d for d in data["day"]["month"].unique() if d not in drop]
        xc = aggregate_cells(data["day"], months=keep)
        rows.append(row("D", "extreme days", f"top {share:.0%} of days by RV excluded ({len(drop)} days)", xc,
                        fit_set(xc, head), note="days ranked by the sum of squared N = 250 bar log returns"))

    # E. Noise yardstick.
    cl = clustered_cells(cells, data["day"])
    yard = []
    for n in N_HEADLINE:
        ratio = (cl.loc[cl["n_events"] == n, "standard_error"] / cl.loc[cl["n_events"] == n, "iid_standard_error"]).to_numpy()
        yard.append({"n_events": n, "ratio_median": np.median(ratio), "ratio_q25": np.quantile(ratio, 0.25),
                     "ratio_q75": np.quantile(ratio, 0.75), "cells": len(ratio)})
    ratio = (cl["standard_error"] / cl["iid_standard_error"]).to_numpy()
    yard.append({"n_events": "all", "ratio_median": np.median(ratio), "ratio_q25": np.quantile(ratio, 0.25),
                 "ratio_q75": np.quantile(ratio, 0.75), "cells": len(ratio)})
    pd.DataFrame(yard).to_csv(OUT / "noise_yardstick.csv", index=False)
    rows.append(row("E", "day-clustered SEs", "headline fits, evaluated with clustered SEs", cl, fits,
                    note="fits unchanged; standardised RMSE with CR1 day-clustered cell SEs (clipped as headline)"))
    rows.append(row("E", "day-clustered SEs", "refitted with clustered-SE weights", cl, fit_set(cl, head)))

    pd.DataFrame(rows).to_csv(OUT / "shape_tests.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(OUT / "shape_curves.csv", index=False)
    log("DONE")


if __name__ == "__main__":
    main()
