"""Figures and tables for the activity-adjusted P&B surface (thesis chapter).

Reads the headline outputs of run_activity_surface.py and diagnose_activity_surface.py
(reports/redo/activity_surface_n250_2021_2026/, N = 250..16,000), the day-block
intervals of surface_identification_and_stability.py (reports/redo/surface_stability/),
the like-for-like comparison of surface_vs_threshold.py (reports/redo/surface_vs_threshold/),
and recomputes the full-sample cells (same cuts and response) for the collapse figure.

Notation (matching the paper): q = |Q| / V is the imbalance ratio of the bar, nu = V / V_24h
relative activity (column `a` in the data), z the log event intensity (section 6); the
surface exponent is eta (column `gamma` in the data; the paper's gamma is the threshold
model's), the coordinate x_eta = q nu^eta = |Q| / (V^(1-eta) V_24h^eta), so x_1 = x = |Q|/V_24h;
scales Q_N and I*_N, master curve F, as in section 4.

Writes to reports/redo/paper/:
- figures/26_activity_surface_collapse.pdf   P&B coordinate vs activity-adjusted coordinate
- figures/27_activity_surface_eta.pdf        eta by bar size and by calendar year
- figures/28_activity_surface_oos.pdf        out-of-sample weighted RMSE by test year
- figures/29_activity_surface_contours.pdf   response over (activity, imbalance): data vs fitted contours
- figures/31_surface_vs_threshold_oos.pdf    out-of-sample weighted RMSE by test block/year, surface vs threshold
- tables/activity_surface_*.csv              the data behind each figure
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/crypto-impact-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq


REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "crypto-impact-study" / "src"), str(REPO / "crypto-impact-study" / "scripts"),
                str(REPO / "shared-methodology" / "src")]

import run_activity_surface as run  # noqa: E402
from crypto_impact.pb_collapse import pb_shape  # noqa: E402
from crypto_impact.pb_surface import aggregate_cells  # noqa: E402

REDO = REPO / "crypto-impact-study" / "reports" / "redo"
SOURCE = REDO / "activity_surface_n250_2021_2026"   # headline fit
STABILITY = REDO / "surface_stability"
COMPARISON = REDO / "surface_vs_threshold"
N_HEADLINE = (250, 500, 1000, 2000, 4000, 8000, 16000)
OUT = REDO / "paper"
# Categorical slots 1-3 of the dataviz reference palette (pre-validated); secondary
# encoding (hatching / markers) is added so colour never carries identity alone.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#1f1f1f", "#6b6b6b"
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"axes.edgecolor": "#bdbdbd", "grid.color": "#e6e6e6", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "font.size": 10})


def full_sample_cells() -> pd.DataFrame:
    """The redo's full-sample cells (same cuts and response as run_activity_surface.py)."""

    stats = []
    for n in N_HEADLINE:
        arrays = run.load_arrays(REPO / "shared-data", n, "2020-12", "2021-01", "2026-08")
        stats.append(run.stats_for(arrays, n, None, "y_vol"))
    return aggregate_cells(pd.concat(stats, ignore_index=True))


def collapse_figure(cells: pd.DataFrame, fits: pd.DataFrame, scales: pd.DataFrame, figures: Path, tables: Path) -> None:
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=False)
    activity_colours = plt.cm.Blues(np.linspace(0.35, 1.0, int(cells["ia"].max()) + 1))
    for ax, model, title in ((axes[0], "pb_gamma_1", r"P&B coordinate $x/\mathcal{Q}_N$ ($x = q\,\nu$, $\eta=1$)"),
                             (axes[1], "activity_surface", None)):
        f = fits.loc[fits.model == model].iloc[0]
        sc = scales.loc[scales.model == model].set_index("n_events")
        q = cells["n_events"].map(sc["q_scale"]).to_numpy()
        r = cells["n_events"].map(sc["r_scale"]).to_numpy()
        x = np.exp(cells["mean_logz"] + f.gamma * cells["mean_loga"]).to_numpy() / q
        y = cells["side"].to_numpy() * cells["mean_y"].to_numpy() / r
        keep = (y > 0) & (x > 0)
        ax.scatter(x[keep], y[keep], s=9, c=activity_colours[cells["ia"].to_numpy()[keep]], edgecolors="none", alpha=0.85)
        grid = np.geomspace(x[keep].min(), x[keep].max(), 400)
        ax.plot(grid, pb_shape(grid, f.alpha, f.beta), color=INK, lw=2.0,
                label=rf"master curve ($\alpha$={f.alpha:.2f}, $\beta$={f.beta:.2f})")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(title or rf"Activity-adjusted coordinate $x_\eta/\mathcal{{Q}}_N$ ($x_\eta = q\,\nu^{{\eta}}$, $\eta$ = {f.gamma:.2f})")
        ax.set_ylabel(r"Mean response $\bar y/\mathcal{I}^\star_N$  ($y_t=\mathrm{sign}(Q_t)\,r_t/\sigma_{24h,t}$)")
        ax.set_title(f"{'P&B (η = 1)' if model == 'pb_gamma_1' else 'Activity surface'}: standardised RMSE {f.weighted_rmse:.1f}",
                     color=INK, fontsize=11)
        ax.legend(loc="upper left", fontsize=9, frameon=True)
        for i in np.flatnonzero(keep):
            rows.append({"model": model, "n_events": int(cells["n_events"].iat[i]), "side": int(cells["side"].iat[i]),
                         "imbalance_bin": int(cells["iz"].iat[i]), "activity_bin": int(cells["ia"].iat[i]),
                         "observations": int(cells["count"].iat[i]), "scaled_coordinate": x[i], "folded_scaled_response": y[i]})
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(activity_colours),
                               norm=matplotlib.colors.Normalize(1, len(activity_colours)))
    bar = fig.colorbar(sm, ax=axes, shrink=0.85, pad=0.02)
    bar.set_label(r"Relative-activity decile ($\nu=V/V_{24h}$), low → high")
    fig.savefig(figures / "26_activity_surface_collapse.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tables / "activity_surface_collapse_cells.csv", index=False)


def gamma_figure(fits: pd.DataFrame, figures: Path, tables: Path) -> None:
    """Common gamma (month-block band) against gamma fitted by N and by year (day-block 95% intervals)."""

    boot = pd.read_csv(SOURCE / "gamma_bootstrap.csv")
    common = fits.loc[fits.model == "activity_surface", "gamma"].iat[0]
    lo, hi = np.quantile(boot["gamma"], [0.025, 0.975])
    by_n = pd.read_csv(STABILITY / "gamma_by_n.csv")
    by_year = pd.read_csv(STABILITY / "gamma_by_year.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, frame, xcol, xlabel in ((axes[0], by_n, "n_events", "Events per bar, $N$"),
                                    (axes[1], by_year, "year", "Calendar year")):
        xs = frame[xcol].astype(float).to_numpy() if xcol == "n_events" else np.arange(len(frame))
        ax.axhspan(lo, hi, color=BLUE, alpha=0.12, lw=0, label=f"common η, 95% month-block CI [{lo:.2f}, {hi:.2f}]")
        ax.axhline(common, color=BLUE, lw=1.5, ls="--", label=f"common η = {common:.2f} (N = 250–16,000)")
        err = np.vstack([frame["gamma"] - frame["gamma_p025"], frame["gamma_p975"] - frame["gamma"]])
        identified = (frame["n_events"] >= 250).to_numpy() if xcol == "n_events" else np.ones(len(frame), bool)
        ax.errorbar(xs[identified], frame["gamma"][identified], yerr=err[:, identified], color=INK, lw=1.5, marker="o", ms=7,
                    markerfacecolor="white", markeredgewidth=2, capsize=3, label="η fitted separately (95% day-block CI)")
        if (~identified).any():
            ax.errorbar(xs[~identified], frame["gamma"][~identified], yerr=err[:, ~identified], color=MUTED, ls="none",
                        marker="s", ms=6, markerfacecolor="white", markeredgewidth=1.5, capsize=3,
                        label="N = 100: only $\\mathcal{I}^\\star_N/\\mathcal{Q}_N$ identified")
        if xcol == "n_events":
            ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"{int(v):,}" for v in xs], rotation=0, fontsize=8)
            ax.minorticks_off()
        else:
            ax.set_xticks(xs); ax.set_xticklabels([f"{y}" + (" (Jan–Aug)" if y == 2026 else "") for y in frame["year"]])
        ax.set_xlabel(xlabel); ax.set_ylabel("Activity exponent η"); ax.set_ylim(0, 0.8)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_title("η by aggregation scale (2021–Aug 2026)", fontsize=11)
    axes[1].set_title("η by calendar year (N = 250–16,000)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures / "27_activity_surface_eta.pdf", bbox_inches="tight")
    plt.close(fig)
    by_n.to_csv(tables / "activity_surface_eta_by_n.csv", index=False)
    by_year.to_csv(tables / "activity_surface_eta_by_year.csv", index=False)
    pd.DataFrame([{"n_set": "N_250_16000", "common_gamma": common, "month_block_2_5": lo, "month_block_97_5": hi,
                   "replicates": len(boot)}]).to_csv(tables / "activity_surface_eta_bootstrap_summary.csv", index=False)


def oos_figure(figures: Path, tables: Path) -> None:
    oos = pd.read_csv(SOURCE / "oos.csv")
    common = oos.loc[~oos.model.str.startswith("independent")].pivot(index="test_year", columns="model", values="test_weighted_rmse")
    independent = (oos.loc[oos.model == "independent_N_activity_surface"].groupby("test_year")["test_weighted_rmse"]
                   .apply(lambda s: float(np.sqrt(np.mean(s ** 2)))))
    years = common.index.to_numpy()
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.4))
    specs = (("activity_surface", "Activity surface (common η)", BLUE, ""),
             ("pb_gamma_1", "P&B (η = 1)", ORANGE, "//"),
             ("imbalance_ratio_gamma_0", "Imbalance ratio (η = 0)", AQUA, ".."))
    for k, (column, label, colour, hatch) in enumerate(specs):
        ax.bar(np.arange(len(years)) + (k - 1) * width, common[column], width=width - 0.02, color=colour,
               hatch=hatch, edgecolor="white", linewidth=0.8, label=label)
    ax.plot(np.arange(len(years)) - width, independent.loc[years], ls="none", marker="D", ms=7, color=INK,
            markerfacecolor="white", markeredgewidth=1.8, label="Separate surface per N (benchmark)")
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels([f"{y}" + (" (Jan–Aug)" if y == 2026 else "") for y in years])
    ax.set_ylabel("Out-of-sample standardised RMSE (lower is better)")
    ax.set_xlabel("Test year (training: 2021 to the preceding year)")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(l) for l in [s[1] for s in specs] + ["Separate surface per N (benchmark)"]]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=8, loc="upper left", ncol=2)
    ax.set_ylim(0, max(common.max().max(), independent.max()) * 1.25)
    fig.tight_layout()
    fig.savefig(figures / "28_activity_surface_oos.pdf", bbox_inches="tight")
    plt.close(fig)
    table = common.join(independent.rename("independent_N_activity_surface"))
    table.to_csv(tables / "activity_surface_oos_weighted_rmse.csv")


CONTOUR_N = (250, 2000, 16000)


def contour_figure(cells: pd.DataFrame, fits: pd.DataFrame, scales: pd.DataFrame, figures: Path, tables: Path) -> None:
    """Response surface over (log a, log q) for three N: data as filled contours (log scale), fits as lines.

    The colour is the cell mean of the signed response y_t = sign(Q_t) r_t / sigma_24h (sides averaged) divided by the surface's I*_N, so the
    panels share one scale. Lines are contours of the fitted response on the same scale and at
    the same levels: solid = activity surface (slope -gamma in these axes), dashed = P&B (gamma = 1).
    """

    surface = fits.loc[fits.model == "activity_surface"].iloc[0]
    pb = fits.loc[fits.model == "pb_gamma_1"].iloc[0]
    sc = {m: scales.loc[scales.model == m].set_index("n_events") for m in ("activity_surface", "pb_gamma_1")}
    levels = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
    fill_levels = np.geomspace(0.05, 8.0, 25)
    norm = matplotlib.colors.LogNorm(fill_levels[0], fill_levels[-1])
    ramp = matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.05, 0.75, 256)))
    ln10 = np.log(10)
    fig, axes = plt.subplots(1, len(CONTOUR_N), figsize=(4.6 * len(CONTOUR_N), 4.4), sharey=False)
    rows = []
    for ax, n in zip(axes, CONTOUR_N):
        sub = cells.loc[cells["n_events"] == n].assign(fy=lambda d: d["side"] * d["mean_y"])
        fc = sub.groupby(["iz", "ia"])[["mean_logz", "mean_loga", "fy"]].mean().reset_index()
        r_surface = sc["activity_surface"].loc[n, "r_scale"]
        fc["scaled"] = fc["fy"] / r_surface
        # The cells form a complete (z bin x a bin) grid, so the data are drawn on that curvilinear
        # grid (no interpolation outside the cells' hull).
        grid = {c: fc.pivot(index="iz", columns="ia", values=c).to_numpy() for c in ("mean_loga", "mean_logz", "scaled")}
        fill = ax.contourf(grid["mean_loga"] / ln10, grid["mean_logz"] / ln10,
                           np.clip(grid["scaled"], fill_levels[0], fill_levels[-1]),
                           levels=fill_levels, cmap=ramp, norm=norm)
        # Fitted contours drawn exactly. The fit depends on (log a, log q) only through
        # log q + gamma log a, so each level is the straight line log q = log(Q_N u*) - gamma log a,
        # with r F(u*) / r_surface = level. Contouring the fit on the coarse cell grid instead
        # interpolates F linearly between cells and puts kinks in these lines.
        A, Z = grid["mean_loga"] / ln10, grid["mean_logz"] / ln10
        outline = np.vstack([np.c_[A[0, :], Z[0, :]], np.c_[A[1:, -1], Z[1:, -1]],
                             np.c_[A[-1, -2::-1], Z[-1, -2::-1]], np.c_[A[-2:0:-1, 0], Z[-2:0:-1, 0]]])
        hull = matplotlib.patches.Polygon(outline, closed=True, facecolor="none", edgecolor="none")
        ax.add_patch(hull)
        a_line = np.linspace(A.min(), A.max(), 2)
        for f, model, style, colour in ((surface, "activity_surface", "-", INK), (pb, "pb_gamma_1", "--", ORANGE)):
            q, r = sc[model].loc[n, "q_scale"], sc[model].loc[n, "r_scale"]
            for level in levels:
                target = level * r_surface / r
                u_star = brentq(lambda u: pb_shape(u, f.alpha, f.beta) - target, 1e-12, 1e12)
                (line,) = ax.plot(a_line, (np.log(q * u_star) - f.gamma * a_line * ln10) / ln10,
                                  color=colour, ls=style, lw=1.4)
                line.set_clip_path(hull)
        # Limits from the data outline, so the clipped line ends do not stretch the axes.
        ax.set_xlim(outline[:, 0].min(), outline[:, 0].max()); ax.set_ylim(outline[:, 1].min(), outline[:, 1].max())
        ax.set_title(f"N = {n:,} events", fontsize=11, color=INK)
        ax.set_xlabel(r"$\log_{10} \nu$  ($\nu=V/V_{24h}$)")
        ax.grid(False)
        for row in fc.itertuples():
            rows.append({"n_events": n, "imbalance_bin": int(row.iz), "activity_bin": int(row.ia),
                         "log10_q": row.mean_logz / ln10, "log10_a": row.mean_loga / ln10,
                         "folded_mean_response": row.fy, "scaled_by_surface_r_n": row.scaled})
    axes[0].set_ylabel(r"$\log_{10} q$  ($q=|Q|/V$)")
    handles = [matplotlib.lines.Line2D([], [], color=INK, lw=1.4, label=f"Activity surface, η = {surface.gamma:.2f}"),
               matplotlib.lines.Line2D([], [], color=ORANGE, lw=1.4, ls="--", label="P&B, η = 1")]
    axes[0].legend(handles=handles, loc="lower left", fontsize=8, frameon=True)
    bar = fig.colorbar(fill, ax=axes, shrink=0.85, pad=0.02, ticks=levels)
    bar.ax.set_yticklabels([f"{v:g}" for v in levels])
    bar.set_label(r"Mean response $\bar y/\mathcal{I}^\star_N$ (contour levels marked)")
    fig.savefig(figures / "29_activity_surface_contours.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tables / "activity_surface_contour_cells.csv", index=False)
    pd.DataFrame({"contour_level_scaled_response": levels}).to_csv(tables / "activity_surface_contour_levels.csv", index=False)


# Surface specification compared on each bar construction: shape fixed at the headline
# estimate; on time bars the scales follow the bar's event count (xi, psi from the headline).
SURFACE_FOR = {"event_bars": "surface_volume", "time_bars": "surface_volume_scaled"}


def comparison_oos_figure(figures: Path, tables: Path) -> None:
    """Out-of-sample weighted RMSE by test block, surface vs threshold models, 4,000-event and 5-minute bars."""

    oos = pd.read_csv(COMPARISON / "out_of_sample.csv")
    oos["surface"] = oos["construction"].map(SURFACE_FOR)
    keep = oos.loc[(oos["model"] == oos["surface"]) | oos["model"].isin(["activity_tail", "state_log"])].copy()
    keep["model"] = np.where(keep["model"] == keep["surface"], "activity_surface", keep["model"])
    specs = (("activity_surface", "Activity surface (3 parameters)", BLUE, ""),
             ("activity_tail", "Threshold model (activity tail, 7)", ORANGE, "//"),
             ("state_log", "State log (4)", AQUA, ".."))
    designs = (("blocked", "blocked (five contiguous day blocks)"),
               ("expanding_year", "expanding (train 2021 to Y−1, test Y)"))
    constructions = (("event_bars", "4,000-event bars"), ("time_bars", "Five-minute bars"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharey="col")
    width = 0.26
    for row, (design, design_label) in enumerate(designs):
        for col, (construction, construction_label) in enumerate(constructions):
            ax = axes[row, col]
            sub = keep.loc[(keep["construction"] == construction) & (keep["design"] == design)]
            table = sub.pivot(index="test_block", columns="model", values="wrmse") * 1e3
            spans = sub.drop_duplicates("test_block").set_index("test_block")
            xs = np.arange(len(table))
            for k, (model, label, colour, hatch) in enumerate(specs):
                ax.bar(xs + (k - 1) * width, table[model], width=width - 0.02, color=colour, hatch=hatch,
                       edgecolor="white", linewidth=0.8, label=label)
            if design == "blocked":
                labels = [f"{pd.Timestamp(spans.loc[b, 'test_start']):%b %Y}–\n{pd.Timestamp(spans.loc[b, 'test_end']):%b %Y}"
                          for b in table.index]
            else:
                labels = [f"{b}" + (" (Jan–Aug)" if int(b) == 2026 else "") for b in table.index]
            ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
            ax.set_title(f"{construction_label}, {design_label}", fontsize=10, color=INK)
            if col == 0:
                ax.set_ylabel(r"Out-of-sample weighted RMSE ($\times 10^{-3}$)")
            ax.grid(axis="x", visible=False)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    for ax in axes.ravel():
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    fig.savefig(figures / "31_surface_vs_threshold_oos.pdf", bbox_inches="tight")
    plt.close(fig)
    keep.drop(columns="surface").to_csv(tables / "surface_vs_threshold_oos_by_block.csv", index=False)


SHAPE_TESTS = REDO / "surface_shape_tests"


def shape_overlay_figure(figures: Path) -> None:
    """Fitted F from surface_shape_tests.py: P&B-form fits in their own rescaled coordinate, the
    flexible F in headline units (see surface_shape_tests.Headline.curve).

    Curves: headline, flexible F (K = 8, 12), buy and sell (all separate), the calendar years with
    the lowest and highest free eta, and 2019-10..2020-12. Grey points: headline cells
    (side x mean y / I*_N), positive ones only on the log axes."""

    curves = pd.read_csv(SHAPE_TESTS / "shape_curves.csv")
    points = pd.read_csv(SHAPE_TESTS / "shape_cell_points.csv")
    tests = pd.read_csv(SHAPE_TESTS / "shape_tests.csv")
    years = tests.loc[tests["test"] == "year"].sort_values("eta_free")
    low, high = str(years["variant"].iloc[0]), str(years["variant"].iloc[-1])
    specs = [("headline", "headline", "Headline", INK, "-", 2.4),
             ("flexible F", "K=8", "Flexible F, K = 8", AQUA, "--", 1.6),
             ("flexible F", "K=12", "Flexible F, K = 12", AQUA, ":", 1.8),
             ("side", "buy", "Buy cells only", BLUE, "-", 1.3),
             ("side", "sell", "Sell cells only", ORANGE, "-", 1.3),
             ("year", low, f"{low} (lowest year η)", MUTED, "-.", 1.3),
             ("year", high, f"{high} (highest year η)", MUTED, (0, (5, 1.5)), 1.3),
             ("early period", "2019-10..2020-12", "2019-10 to 2020-12", "#8a4fbf", "--", 1.3)]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    pos = points.loc[points["scaled_response"] > 0]
    ax.scatter(np.exp(pos["log_w"]), pos["scaled_response"], s=4, color="#b5b5b5", alpha=0.5, lw=0,
               label="Headline cells", zorder=1)
    for test, variant, label, colour, style, width in specs:
        c = curves.loc[(curves["test"] == test) & (curves["variant"].astype(str) == variant)]
        ax.plot(np.exp(c["log_w"]), c["F"], color=colour, ls=style, lw=width, label=label, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(np.exp(curves["log_w"].min()), np.exp(curves["log_w"].max()))
    ax.set_ylim(curves["F"].min() / 3, curves["F"].max() * 2)   # a few outlying cells fall outside
    ax.set_xlabel(r"Rescaled coordinate $w = q\,\nu^{\eta}/\mathcal{Q}_N$")
    ax.set_ylabel(r"$F(w)$, response $/\ \mathcal{I}^\star_N$")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "surface_shape_overlay.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figures, tables = OUT / "figures", OUT / "tables"
    figures.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)
    fits = pd.read_csv(SOURCE / "fits.csv")
    scales = pd.read_csv(SOURCE / "scales.csv")
    common = fits.loc[~fits.model.str.startswith("independent")]
    common[["model", "gamma", "alpha", "beta", "weighted_rmse", "cells"]].to_csv(tables / "activity_surface_model_comparison.csv", index=False)
    pd.read_csv(SOURCE / "identification_by_n.csv").to_csv(tables / "activity_surface_identification_by_n.csv", index=False)
    pd.read_csv(SOURCE / "scaling_exponents_identified.csv").to_csv(tables / "activity_surface_scaling_exponents.csv", index=False)
    pd.read_csv(SOURCE / "displacement.csv").to_csv(tables / "activity_surface_displacement.csv", index=False)
    pd.read_csv(SOURCE / "robustness.csv").to_csv(tables / "activity_surface_robustness.csv", index=False)
    gamma_figure(fits, figures, tables)
    oos_figure(figures, tables)
    comparison_oos_figure(figures, tables)
    cells = full_sample_cells()
    collapse_figure(cells, fits, scales, figures, tables)
    contour_figure(cells, fits, scales, figures, tables)
    shape_overlay_figure(figures)
    print(json.dumps(sorted(p.name for p in figures.glob("*.pdf") if p.name[:2] in {"26", "27", "28", "29", "31"})))


if __name__ == "__main__":
    main()
