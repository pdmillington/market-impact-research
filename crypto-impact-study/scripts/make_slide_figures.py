"""Slide versions of the paper figures (seminar talk, thesis/presentations/market_impact).

The paper figures are drawn at about 8 x 5 in with 10pt text. On a 16:9 Beamer slide
they are scaled to a third of that, so their text becomes ~3.5pt and unreadable when
projected. This script redraws the same data at the size each figure occupies on the
slide, with fonts at 8-9pt, so LaTeX places them unscaled.

It only reads saved outputs; it computes nothing new. Every slide figure is a redraw of
a paper figure from the data that the paper figure was drawn from:

    02a  PowerLawImpact.ipynb (figure 02a): tables/power_law_raw_cloud_bars.parquet,
         tables/power_law_raw_cloud_bins.csv
    04   PowerLawImpact.ipynb (figure 04): tables/power_law_normalised_curve.csv, with the
         free-power fit from tables/impact_model_comparison.csv; drawn log-log (slope =
         exponent). Variants 04logx (the paper's axes) and 04lin (linear axes).

    22   PatzeltBouchaudScaling.ipynb (figure 22): tables/pb_volume_response_curves.csv,
         tables/pb_collapsed_volume_curves.csv; full slide width, folded, log-log,
         unscaled by N (left) and rescaled (right), no fitted curve.

    26pb, 26surf  make_surface_figures.py (figure 26, left and right panels):
         tables/activity_surface_collapse_cells.csv, tables/activity_surface_model_comparison.csv.

    26dec  figure 26 cells for N = 4,000 only, one line per activity decile (same data).
    oos    tab:surface-oos-yearly as bars: tables/activity_surface_oos_weighted_rmse.csv.

    27     figure 27: tables/activity_surface_eta_by_n.csv, _eta_by_year.csv,
           _eta_bootstrap_summary.csv (N = 100 omitted, as not identified).

    rob    tab:surface-robustness as a forest plot of eta: tables/surface_robustness.csv.

    30     figure 30, lower row: reports/redo/surface_concavity/delta_by_decile.csv and the
           surface beta from tables/activity_surface_model_comparison.csv.

    volnorm  P&B residual gap by activity, raw vs volatility-normalised returns:
           reports/redo/pb_activity_residuals_normalised/residuals.csv.

    cloudcmp  figure 02a beside the same bars normalised (Q/V_24h, r/sigma_24h), same
           binning; tables/power_law_normalised_cloud_{bars.parquet,bins.csv}; binned R^2
           from tables/power_law_cloud_dispersion.csv (scripts/cloud_dispersion_stats.py).

(The three PowerLawImpact files are written by the notebook's plot-data cell, added 2026-11-30; run
`scripts/run_paper_notebooks.py PowerLawImpact` once to create them.)

Slide geometry (metropolis, 16:9, 11pt): text width 398pt = 5.53 in; a half-width
column (0.48 of the text width) is 2.65 in. \\footnotesize captions are 9pt.

Writes reports/redo/paper/figures_slides/<paper name>_slide.pdf. Copy them to
thesis/market impact/ for the talk.

    python crypto-impact-study/scripts/make_slide_figures.py          # all
    python crypto-impact-study/scripts/make_slide_figures.py 02a 04   # some
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/crypto-impact-matplotlib")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parents[1]
PAPER = STUDY / "reports" / "redo" / "paper"
TABLES = PAPER / "tables"
OUT = PAPER / "figures_slides"
CONCAVITY = STUDY / "reports" / "redo" / "surface_concavity"
RESIDUALS = STUDY / "reports" / "redo" / "pb_activity_residuals_normalised"

# Slide geometry, inches.
TEXT_WIDTH = 398.34 / 72.27
HALF_WIDTH = 0.48 * TEXT_WIDTH

# Deck colours (presentation.tex): metropolis dark teal, orange accent, second blue.
DARK_TEAL = "#23373B"
ACCENT = "#EB811B"
BLUE = "#2E6FA8"

# Fira Sans, the deck's font, from the TeX installation; DejaVu Sans if absent.
FIRA_DIR = Path("/usr/local/texlive/2023/texmf-dist/fonts/opentype/public/fira")
for name in ("FiraSans-Regular.otf", "FiraSans-Italic.otf", "FiraSans-Bold.otf"):
    if (FIRA_DIR / name).exists():
        font_manager.fontManager.addfont(str(FIRA_DIR / name))

SLIDE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Fira Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Fira Sans",
    "mathtext.it": "Fira Sans:italic",
    "mathtext.bf": "Fira Sans:bold",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": DARK_TEAL,
    "axes.labelcolor": DARK_TEAL,
    "xtick.color": DARK_TEAL,
    "ytick.color": DARK_TEAL,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.bbox": "tight",
    # Transparent, so figures sit on the slide background (metropolis is light grey).
    "savefig.transparent": True,
    "savefig.pad_inches": 0.02,
    # Type 3 embedding: Fira ships as CFF-based .otf, which Type 42 mis-embeds.
    "pdf.fonttype": 3,
}


def need(*paths: Path) -> bool:
    missing = [p for p in paths if not p.exists()]
    for p in missing:
        print(f"  missing input: {p.relative_to(STUDY)}")
    return not missing


def fig_02a() -> plt.Figure | None:
    """Raw cloud: bar return against signed imbalance, 30-bin mean and IQR band (N = 4,000)."""
    bars_path = TABLES / "power_law_raw_cloud_bars.parquet"
    bins_path = TABLES / "power_law_raw_cloud_bins.csv"
    if not need(bars_path, bins_path):
        return None
    bars = pd.read_parquet(bars_path)
    bins = pd.read_csv(bins_path)

    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 0.54 * HALF_WIDTH))
    ax.scatter(bars["signed_imbalance"], bars["log_return_bps"], s=0.6, alpha=0.03,
               color=BLUE, linewidths=0, rasterized=True)
    ax.fill_between(bins["mean_signed_imbalance"], bins["p25_log_return"],
                    bins["p75_log_return"], color=ACCENT, alpha=0.22, linewidth=0,
                    label="bin IQR (25-75%)")
    ax.plot(bins["mean_signed_imbalance"], bins["mean_log_return"], color=ACCENT, linewidth=1.8,
            label="bin mean")
    # Legend proxy for the scatter: the plotted points are too faint to show in a legend.
    ax.plot([], [], "o", color=BLUE, markersize=3, alpha=0.6, label="bars")
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.2,
              handletextpad=0.4, borderaxespad=0.1)
    ax.axhline(0, color=DARK_TEAL, linewidth=0.5, alpha=0.6)
    ax.axvline(0, color=DARK_TEAL, linewidth=0.5, alpha=0.6)
    # Same window as the paper figure (cell 16): all bars are binned, the axes are cropped.
    ax.set_xlim(-1000, 1000)
    ax.set_ylim(-75, 75)
    ax.set_xlabel(r"Signed imbalance $Q_t$ (BTC)")
    ax.set_ylabel(r"Return $r_t$ (bps)")
    return fig


def _normalised_curve(log_x: bool) -> plt.Figure | None:
    path = TABLES / "power_law_normalised_curve.csv"
    if not need(path):
        return None
    curve = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 0.54 * HALF_WIDTH))
    ax.errorbar(curve["mean_x"], curve["mean_impact"], yerr=1.96 * curve["standard_error"],
                fmt="o", markersize=2.2, color=ACCENT, ecolor=ACCENT, elinewidth=0.6,
                capsize=0, linewidth=0)
    ax.plot(curve["mean_x"], curve["mean_impact"], color=ACCENT, linewidth=0.9, alpha=0.6)
    ax.axhline(0, color=DARK_TEAL, linewidth=0.5, alpha=0.6)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(r"$x_t = |Q_t|\,/\,V_{24h}$")
    ax.set_ylabel(r"$y_t = \mathrm{sign}(Q_t)\,r_t\,/\,\sigma_{24h}$")
    return fig


def fig_04() -> plt.Figure | None:
    """Normalised folded curve on log-log axes (the slide version of figure 04).

    A power law A x^delta is a straight line of slope delta here, so concavity shows as a
    slope below 1. Points: the 60 equal-count bin means (all positive). Line: the paper's
    free-power fit, amplitude and delta read from tables/impact_model_comparison.csv
    (regression.compare_impact_models: prediction = amplitude * x**delta, x unscaled).
    Dashed: slope 1 (linear response) through the fitted line at the median bin, for
    reference. Error bars are omitted: +/-1.96 SE is smaller than the markers except in the
    lowest bins, where it crosses zero and cannot be drawn on a log axis.
    """
    curve_path = TABLES / "power_law_normalised_curve.csv"
    models_path = TABLES / "impact_model_comparison.csv"
    if not need(curve_path, models_path):
        return None
    curve = pd.read_csv(curve_path)
    fit = pd.read_csv(models_path).set_index("model").loc["free_power"]
    amplitude, delta = float(fit["amplitude"]), float(fit["delta"])

    x = curve["mean_x"].to_numpy()
    grid = np.geomspace(x.min(), x.max(), 100)
    anchor = float(np.median(x))
    level = amplitude * anchor**delta

    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 0.54 * HALF_WIDTH))
    ax.plot(grid, level * grid / anchor, color=DARK_TEAL, linewidth=0.8, linestyle="--",
            alpha=0.7, label="slope 1 (linear)")
    ax.plot(grid, amplitude * grid**delta, color=BLUE, linewidth=1.2,
            label=f"power fit, slope = {delta:.2f}")
    ax.plot(x, curve["mean_impact"], "o", markersize=2.4, color=ACCENT, label="bin means")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$x_t = |Q_t|\,/\,V_{24h}$")
    ax.set_ylabel(r"$y_t = \mathrm{sign}(Q_t)\,r_t\,/\,\sigma_{24h}$")
    ax.legend(frameon=False, loc="lower right", handlelength=1.0, handletextpad=0.4, borderaxespad=0.0)
    return fig


def fig_04_logx() -> plt.Figure | None:
    """As the paper's figure 04: log x-axis only (makes a concave power law look convex)."""
    return _normalised_curve(log_x=True)


def fig_04_linear() -> plt.Figure | None:
    """As figure 04 on linear axes, where the concavity is visible directly."""
    return _normalised_curve(log_x=False)


def _pb_shape(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """P&B master curve F(x) = x / (1 + |x|^alpha)^(beta/alpha), as in the notebook."""
    return x / (1.0 + np.abs(x) ** alpha) ** (beta / alpha)


def _symlog_ticks(ax: plt.Axes, exponents: list[int], include_zero: bool) -> None:
    """Explicit ticks +/-10^k (and 0) on a symlog axis; the defaults crowd around zero."""
    values = [-(10.0 ** k) for k in exponents] + ([0.0] if include_zero else []) \
        + [10.0 ** k for k in reversed(exponents)]
    def label(v: float) -> str:
        if v == 0:
            return "0"
        k = int(round(np.log10(abs(v))))
        body = "1" if k == 0 else ("10" if k == 1 else f"10^{{{k}}}")
        return f"${'-' if v < 0 else ''}{body}$"
    ax.set_xticks(values)
    ax.set_xticklabels([label(v) for v in values])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig_22() -> plt.Figure | None:
    """P&B scale collapse, folded and on log-log axes like slide 5: unscaled by N (left),
    rescaled (right). Empirical curves only; no fitted master curve.

    Data as in the paper figure (PatzeltBouchaudScaling cell 9): 60 equal-count bins per
    side of the raw (not volatility-normalised) mean log return. Folded here: both sides
    are plotted against |Q| with the response multiplied by sign(Q) (all 960 folded points
    are positive). The paper figure shows the unfolded curves on symmetric-log axes, whose
    linear band around zero puts a kink in the curves; log-log avoids it.
    """
    raw_path = TABLES / "pb_volume_response_curves.csv"
    col_path = TABLES / "pb_collapsed_volume_curves.csv"
    if not need(raw_path, col_path):
        return None
    raw = pd.read_csv(raw_path)
    col = pd.read_csv(col_path)

    n_values = sorted(raw["n_events"].unique())
    colours = plt.cm.viridis(np.linspace(0.05, 0.9, len(n_values)))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.42 * TEXT_WIDTH))
    for colour, n in zip(colours, n_values):
        r = raw.loc[raw["n_events"] == n]
        c = col.loc[col["n_events"] == n]
        axes[0].plot(r["mean_q"].abs(), 1e4 * np.sign(r["mean_q"]) * r["mean_response"],
                     "o", ms=1.8, color=colour, label=f"{n:,}")
        axes[1].plot(c["scaled_q"].abs(), np.sign(c["scaled_q"]) * c["scaled_response"],
                     "o", ms=1.8, color=colour)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
    axes[0].set_xlabel(r"$|Q|\,/\,V_{24h}$")
    axes[0].set_ylabel(r"Mean return, folded (bps)")
    axes[1].set_xlabel(r"$|Q|\,/\,\mathcal{Q}_N$")
    axes[1].set_ylabel(r"$\mathcal{I}_N\,/\,\mathcal{I}^\star_N$")
    # N legend as one column to the right of both panels: inside either panel it would
    # sit on the curves, and above them it costs the panels their height.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", ncol=1, frameon=False,
               title="$N$", title_fontsize=8, fontsize=7, markerscale=1.6,
               handlelength=0.8, handletextpad=0.4, labelspacing=0.35,
               bbox_to_anchor=(1.0, 0.55))
    for ax, tag in zip(axes, ["unscaled", "rescaled"]):
        ax.text(0.97, 0.05, tag, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, color=DARK_TEAL, fontweight="bold")
    fig.tight_layout(w_pad=1.6, rect=(0, 0, 0.88, 1))
    return fig


def _surface_panel(model: str, tag: str, width: float, height: float) -> plt.Figure | None:
    """One panel of figure 26: (q, nu) cells, N = 250..16,000, rescaled by the model's
    scales, coloured by relative-activity decile (nu = V / V_24h), with that model's
    fitted master curve. Data: tables/activity_surface_collapse_cells.csv (positive
    folded cells, as plotted in the paper) and tables/activity_surface_model_comparison.csv
    (alpha, beta, eta) -- both written by make_surface_figures.py.
    """
    cells_path = TABLES / "activity_surface_collapse_cells.csv"
    fits_path = TABLES / "activity_surface_model_comparison.csv"
    if not need(cells_path, fits_path):
        return None
    cells = pd.read_csv(cells_path)
    cells = cells.loc[cells["model"] == model]
    fit = pd.read_csv(fits_path).set_index("model").loc[model]

    n_deciles = int(cells["activity_bin"].max()) + 1
    cmap = matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, n_deciles)))
    fig, ax = plt.subplots(figsize=(width, height))
    pts = ax.scatter(cells["scaled_coordinate"], cells["folded_scaled_response"], s=4,
                     c=cells["activity_bin"] + 1, cmap=cmap, vmin=0.5, vmax=n_deciles + 0.5,
                     edgecolors="none", alpha=0.9, rasterized=True)
    x = cells["scaled_coordinate"].to_numpy()
    grid = np.geomspace(x.min(), x.max(), 300)
    ax.plot(grid, _pb_shape(grid, float(fit["alpha"]), float(fit["beta"])), color=ACCENT,
            lw=1.6, label=r"master curve $\mathcal{F}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Crop at 1e-3: one cell of 2,788 lies below it in each model (noise at tiny
    # imbalance) and would otherwise stretch the axis by two decades. Say so on the plot.
    hidden = int((cells["folded_scaled_response"] < 1e-3).sum())
    ax.set_ylim(bottom=1e-3)
    if hidden:
        ax.text(0.03, 0.03, f"{hidden} cell $<10^{{-3}}$ hidden", transform=ax.transAxes,
                fontsize=6, color=DARK_TEAL, alpha=0.8, ha="left", va="bottom")
    eta = float(fit["gamma"])
    ax.set_xlabel(rf"$q\,\nu^{{\eta}}\,/\,\mathcal{{Q}}_N$,  $\eta = {eta:.2f}$" if model != "pb_gamma_1"
                  else r"$q\,\nu\,/\,\mathcal{Q}_N$  (P&B, $\eta = 1$)")
    ax.set_ylabel(r"$\bar y\,/\,\mathcal{I}^\star_N$")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    ax.text(0.97, 0.05, tag, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=DARK_TEAL, fontweight="bold")
    bar = fig.colorbar(pts, ax=ax, pad=0.02, fraction=0.06, ticks=[1, n_deciles])
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label(r"activity decile, $\nu = V/V_{24h}$", fontsize=7.5)
    bar.ax.tick_params(labelsize=7, length=0)
    bar.outline.set_linewidth(0.4)
    fig.tight_layout()
    return fig


def fig_26_pb() -> plt.Figure | None:
    """Figure 26, left panel, large (slide 7): the P&B coordinate (eta = 1)."""
    return _surface_panel("pb_gamma_1", "P&B", 0.55 * TEXT_WIDTH, 0.44 * TEXT_WIDTH)


def fig_26_pb_half() -> plt.Figure | None:
    """Figure 26, left panel, half width (slide 8, beside the surface panel)."""
    return _surface_panel("pb_gamma_1", "P&B", HALF_WIDTH, 0.34 * TEXT_WIDTH)


def fig_26_surface() -> plt.Figure | None:
    """Figure 26, right panel, half width (slide 8): the activity surface coordinate."""
    return _surface_panel("activity_surface", "surface", HALF_WIDTH, 0.34 * TEXT_WIDTH)


def fig_26_deciles(n_events: int = 4000) -> plt.Figure | None:
    """Figure 26 regrouped for one bar size: one line per relative-activity decile.

    Same cells and rescaling as figure 26 (tables/activity_surface_collapse_cells.csv),
    restricted to N = n_events and drawn as one line per activity decile and side, on the
    P&B coordinate (left, eta = 1) and the surface coordinate (right). Nothing is
    re-estimated: the cells, scales and master curves are those of the multi-N fit
    (tables/activity_surface_model_comparison.csv). The y-axis is cropped at 1e-2; the
    number of cells below it is printed on each panel.
    """
    cells_path = TABLES / "activity_surface_collapse_cells.csv"
    fits_path = TABLES / "activity_surface_model_comparison.csv"
    if not need(cells_path, fits_path):
        return None
    cells = pd.read_csv(cells_path)
    fits = pd.read_csv(fits_path).set_index("model")
    cells = cells.loc[cells["n_events"] == n_events]
    n_deciles = int(cells["activity_bin"].max()) + 1
    colours = plt.cm.Blues(np.linspace(0.3, 1.0, n_deciles))
    cmap = matplotlib.colors.ListedColormap(colours)

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.34 * TEXT_WIDTH))
    for ax, model, tag in zip(axes, ["pb_gamma_1", "activity_surface"], ["P&B", "surface"]):
        d = cells.loc[cells["model"] == model]
        for a in range(n_deciles):
            for side in (-1, 1):
                line = d.loc[(d["activity_bin"] == a) & (d["side"] == side)].sort_values("scaled_coordinate")
                ax.plot(line["scaled_coordinate"], line["folded_scaled_response"], "-o", ms=1.4,
                        lw=0.8, color=colours[a])
        fit = fits.loc[model]
        grid = np.geomspace(d["scaled_coordinate"].min(), d["scaled_coordinate"].max(), 300)
        ax.plot(grid, _pb_shape(grid, float(fit["alpha"]), float(fit["beta"])), color=ACCENT,
                lw=1.6, zorder=5, label=r"master curve $\mathcal{F}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-2)
        hidden = int((d["folded_scaled_response"] < 1e-2).sum())
        if hidden:
            ax.text(0.97, 0.16, f"{hidden} cells $<10^{{-2}}$ hidden", transform=ax.transAxes,
                    fontsize=6, color=DARK_TEAL, alpha=0.8, ha="right", va="bottom")
        eta = float(fit["gamma"])
        ax.set_xlabel(r"$q\,\nu\,/\,\mathcal{Q}_N$" if model == "pb_gamma_1"
                      else rf"$q\,\nu^{{\eta}}\,/\,\mathcal{{Q}}_N$")
        ax.text(0.97, 0.05, f"{tag} ($\\eta = {eta:.2f}$)" if model != "pb_gamma_1" else f"{tag} ($\\eta = 1$)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=DARK_TEAL,
                fontweight="bold")
    for ax in axes:
        ax.set_ylabel(r"$\bar y\,/\,\mathcal{I}^\star_N$")
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0.5, n_deciles + 0.5))
    bar = fig.colorbar(sm, ax=axes, pad=0.015, fraction=0.03, ticks=[1, n_deciles])
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label(r"activity decile, $\nu = V/V_{24h}$", fontsize=7.5)
    bar.ax.tick_params(labelsize=7, length=0)
    bar.outline.set_linewidth(0.4)
    return fig


def fig_oos() -> plt.Figure | None:
    """Out-of-sample standardised RMSE by test year (tab:surface-oos-yearly), as bars.

    Data: tables/activity_surface_oos_weighted_rmse.csv (expanding window from 2021,
    tested on each following year; all seven N).
    """
    path = TABLES / "activity_surface_oos_weighted_rmse.csv"
    if not need(path):
        return None
    oos = pd.read_csv(path)
    series = [("activity_surface", "surface", ACCENT), ("pb_gamma_1", "P&B", DARK_TEAL),
              ("imbalance_ratio_gamma_0", "imbalance ratio", "#9AA5A8")]
    years = oos["test_year"].astype(str).tolist()
    years = [y + " (Jan-Aug)" if y == "2026" else y for y in years]
    x = np.arange(len(years))
    width = 0.26
    fig, ax = plt.subplots(figsize=(0.55 * TEXT_WIDTH, 0.40 * TEXT_WIDTH))
    for k, (col, label, colour) in enumerate(series):
        bars = ax.bar(x + (k - 1) * width, oos[col], width, color=colour, label=label)
        if col == "activity_surface":
            ax.bar_label(bars, fmt="%.1f", fontsize=6.5, padding=1.5, color=DARK_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Std. RMSE, out of sample")
    ax.axhline(1, color=DARK_TEAL, lw=0.8, ls=":", alpha=0.8, label="sampling noise (= 1)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)
    return fig


def fig_27() -> plt.Figure | None:
    """Figure 27: eta fitted separately by bar size (left) and by calendar year (right),
    with the pooled eta and its month-block 95% interval.

    Data: tables/activity_surface_eta_by_n.csv, tables/activity_surface_eta_by_year.csv
    (day-block 95% intervals) and tables/activity_surface_eta_bootstrap_summary.csv.
    N = 100 is left out: the paper marks it as reference only (just I*_N / Q_N identified).
    """
    by_n_path = TABLES / "activity_surface_eta_by_n.csv"
    by_year_path = TABLES / "activity_surface_eta_by_year.csv"
    pooled_path = TABLES / "activity_surface_eta_bootstrap_summary.csv"
    if not need(by_n_path, by_year_path, pooled_path):
        return None
    by_n = pd.read_csv(by_n_path)
    by_n = by_n.loc[by_n["n_events"] >= 250]
    by_year = pd.read_csv(by_year_path)
    pooled = pd.read_csv(pooled_path).iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.36 * TEXT_WIDTH), sharey=True)
    panels = ((axes[0], by_n, np.log(by_n["n_events"].to_numpy(dtype=float)),
               [f"{int(v):,}" for v in by_n["n_events"]], "events per bar $N$"),
              (axes[1], by_year, np.arange(len(by_year)),
               [f"{y}" + ("*" if y == 2026 else "") for y in by_year["year"]], "calendar year"))
    for ax, frame, xs, labels, xlabel in panels:
        ax.axhspan(pooled["month_block_2_5"], pooled["month_block_97_5"], color=ACCENT, alpha=0.18, lw=0)
        ax.axhline(pooled["common_gamma"], color=ACCENT, lw=1.4, ls="--",
                   label=f"pooled $\\eta$ = {pooled['common_gamma']:.2f}")
        err = np.vstack([frame["gamma"] - frame["gamma_p025"], frame["gamma_p975"] - frame["gamma"]])
        ax.errorbar(xs, frame["gamma"], yerr=err, color=DARK_TEAL, lw=1.0, marker="o", ms=3.5,
                    capsize=2, label="$\\eta$ fitted separately")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7)
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(r"activity exponent $\eta$")
    axes[0].set_ylim(0, 0.8)
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.4, borderaxespad=0.1)
    axes[1].text(0.98, 0.03, "*Jan-Aug", transform=axes[1].transAxes, ha="right", va="bottom",
                 fontsize=6.5, color=DARK_TEAL)
    fig.tight_layout(w_pad=1.5)
    return fig


def fig_robustness() -> plt.Figure | None:
    """tab:surface-robustness as a forest plot of eta (fixed-shape column) on a 0-1 axis.

    Data: tables/surface_robustness.csv (the paper table's source). Rows without an eta
    value in the fixed-shape column (flexible F out of sample, sides all separate, event
    price rules) are left out; the slide caption gives the price rules' free-shape eta.
    Ranges (single years, single N) are drawn as bars from min to max.
    """
    path = TABLES / "surface_robustness.csv"
    pooled_path = TABLES / "activity_surface_eta_bootstrap_summary.csv"
    if not need(path, pooled_path):
        return None
    rob = pd.read_csv(path)
    rob = rob.loc[rob["eta_fixed_min"].notna()].reset_index(drop=True)
    pooled = pd.read_csv(pooled_path).iloc[0]

    def plain(label: str) -> str:
        for a_, b_ in (("\\(", ""), ("\\)", ""), ("\\times", "x"), ("\\%", "%"), ("--", "-"),
                       ("\\sigma", "\u03c3"), ("\\eta", "\u03b7"), ("V_{24h}", "V24h"),
                       ("^d", " (\u03bd changes)"), ("^f", ""), ("^g", "")):
            label = label.replace(a_, b_)
        return label.replace("$", "")

    labels = [plain(t) for t in rob["test"]]
    y = np.arange(len(rob))[::-1]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.46 * TEXT_WIDTH))
    ax.axvspan(pooled["month_block_2_5"], pooled["month_block_97_5"], color=ACCENT, alpha=0.18, lw=0)
    ax.axvline(pooled["common_gamma"], color=ACCENT, lw=1.2, ls="--")
    for xv, text, ha, dx in ((0.0, "imbalance ratio ($\\eta = 0$)", "left", 0.012),
                             (1.0, "P&B ($\\eta = 1$)", "right", -0.012)):
        ax.axvline(xv, color=DARK_TEAL, lw=0.9)
        ax.text(xv + dx, len(rob) + 0.2, text, ha=ha, va="center", fontsize=7, color=DARK_TEAL)
    for yi, (_, row) in zip(y, rob.iterrows()):
        lo, hi = row["eta_fixed_min"], row["eta_fixed_max"]
        if row["rows"] > 1:
            ax.plot([lo, hi], [yi, yi], color=DARK_TEAL, lw=2.4, solid_capstyle="round")
            ax.text(hi + 0.015, yi, f"{lo:.2f}-{hi:.2f}", va="center", fontsize=6.5, color=DARK_TEAL)
        else:
            ax.plot(lo, yi, "o", ms=3.5, color=DARK_TEAL)
            ax.text(lo + 0.015, yi, f"{lo:.2f}", va="center", fontsize=6.5, color=DARK_TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.7, len(rob) + 0.9)
    ax.set_xlabel(r"activity exponent $\eta$ (fixed master-curve shape)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def fig_30() -> plt.Figure | None:
    """Figure 30 (lower row) for slides: fitted power delta by activity decile, N = 1,000,
    4,000, 16,000, with day-block 95% intervals; pooled delta (fitted in x = |Q|/V_24h)
    as dashed lines; the surface master curve's tail slope 1 - beta as a dotted line.

    Data: reports/redo/surface_concavity/delta_by_decile.csv (groups decile_1..10 and
    pooled_x) and tables/activity_surface_model_comparison.csv (beta of the surface).
    """
    path = CONCAVITY / "delta_by_decile.csv"
    fits_path = TABLES / "activity_surface_model_comparison.csv"
    if not need(path, fits_path):
        return None
    d = pd.read_csv(path)
    beta = float(pd.read_csv(fits_path).set_index("model").loc["activity_surface", "beta"])
    ns = sorted(d["n_events"].unique())
    colours = [plt.cm.viridis(v) for v in np.linspace(0.15, 0.8, len(ns))]

    fig, ax = plt.subplots(figsize=(0.58 * TEXT_WIDTH, 0.42 * TEXT_WIDTH))
    offsets = np.linspace(-0.18, 0.18, len(ns))
    for colour, n, off in zip(colours, ns, offsets):
        dec = d.loc[(d["n_events"] == n) & d["group"].str.startswith("decile")].copy()
        dec["k"] = dec["group"].str.split("_").str[1].astype(int)
        dec = dec.sort_values("k")
        err = np.vstack([dec["delta"] - dec["delta_p025"], dec["delta_p975"] - dec["delta"]])
        ax.errorbar(dec["k"] + off, dec["delta"], yerr=err, fmt="o", ms=2.6, capsize=0,
                    elinewidth=0.7, color=colour, label=f"$N$ = {n:,}")
        pooled = float(d.loc[(d["n_events"] == n) & (d["group"] == "pooled_x"), "delta"].iloc[0])
        ax.axhline(pooled, color=colour, lw=1.0, ls="--")
    ax.axhline(1 - beta, color=ACCENT, lw=1.2, ls=":")
    ax.text(0.7, 0.785, f"dotted: surface tail slope $1-\\beta$ = {1 - beta:.2f}",
            ha="left", va="center", fontsize=6.5, color=ACCENT)
    ax.text(0.7, 0.575, "dashed: pooled over activity, by $N$", ha="left", va="center",
            fontsize=6.5, color=DARK_TEAL)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel(r"activity decile ($\nu = V/V_{24h}$), low $\rightarrow$ high")
    ax.set_ylabel(r"fitted power $\delta$")
    ax.set_ylim(0.55, 1.0)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=7, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout()
    return fig


def fig_volnorm() -> plt.Figure | None:
    """Why volatility-normalise: P&B master-curve residual gap (high minus ordinary
    activity, in units of the response scale) on raw returns and on volatility-normalised
    returns y_t, by N, for the two activity measures (event intensity; volume share nu).

    Data: reports/redo/pb_activity_residuals_normalised/residuals.csv, variants
    pb_binned_raw (log_return) and pb_binned_y (y_vol); error bars +/-1.96 day-clustered SE
    (high_minus_ordinary_se_day). Section 5.2 of the paper reports the event-intensity rows.
    """
    path = RESIDUALS / "residuals.csv"
    if not need(path):
        return None
    r = pd.read_csv(path)
    r = r.loc[r["variant"].isin(["pb_binned_raw", "pb_binned_y"])]
    fig, axes = plt.subplots(1, 2, figsize=(0.60 * TEXT_WIDTH, 0.40 * TEXT_WIDTH), sharey=True)
    for ax, measure, title in zip(axes, ["event_intensity", "volume_share"],
                                  ["event intensity", r"volume share $\nu$"]):
        for variant, label, colour, face in (("pb_binned_raw", "raw returns", DARK_TEAL, "white"),
                                             ("pb_binned_y", "normalised $y_t$", ACCENT, ACCENT)):
            d = r.loc[(r["variant"] == variant) & (r["activity_measure"] == measure)].sort_values("n_events")
            x = np.arange(len(d))
            ax.errorbar(x, d["high_minus_ordinary"], yerr=1.96 * d["high_minus_ordinary_se_day"],
                        fmt="o-", ms=3.5, lw=0.9, capsize=2, color=colour, mfc=face, label=label)
        ax.axhline(0, color=DARK_TEAL, lw=0.5, alpha=0.6)
        ax.set_xticks(np.arange(len(d)))
        ax.set_xticklabels([f"{int(n):,}" for n in d["n_events"]], fontsize=7)
        ax.set_xlabel("$N$")
        ax.set_title(title, fontsize=8.5, color=DARK_TEAL)
    axes[0].set_ylabel("P&B residual: high $-$ ordinary")
    axes[1].legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.4, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.8)
    return fig


def fig_cloud_compare() -> plt.Figure | None:
    """The raw cloud (figure 02a) beside the same bars on the normalised basis.

    Same 584,092 bars (N = 4,000), unfolded; same construction as figure 02a (30
    equal-count bins of x: mean and IQR band). Left: Q (BTC) against r (bps); right:
    Q / V_24h against r / sigma_24h. The raw panel keeps the paper's window
    (+/-1,000 BTC, +/-75 bps); the normalised panel's window covers the same share of
    bars on each axis, so the two spreads are compared like for like.
    Data: tables/power_law_raw_cloud_{bars.parquet,bins.csv} and
    tables/power_law_normalised_cloud_{bars.parquet,bins.csv} (PowerLawImpact plot-data cell).
    """
    paths = [TABLES / "power_law_raw_cloud_bars.parquet", TABLES / "power_law_raw_cloud_bins.csv",
             TABLES / "power_law_normalised_cloud_bars.parquet",
             TABLES / "power_law_normalised_cloud_bins.csv"]
    if not need(*paths):
        return None
    raw, raw_bins, norm, norm_bins = (pd.read_parquet(paths[0]), pd.read_csv(paths[1]),
                                      pd.read_parquet(paths[2]), pd.read_csv(paths[3]))
    # Binned R^2 per basis, from scripts/cloud_dispersion_stats.py (if it has been run).
    disp_path = TABLES / "power_law_cloud_dispersion.csv"
    r2 = (pd.read_csv(disp_path).set_index("basis")["binned_r_squared"].to_dict()
          if disp_path.exists() else {})
    raw_x, raw_y = raw["signed_imbalance"], raw["log_return_bps"]
    norm_x, norm_y = norm["normalised_signed_imbalance"], norm["normalised_return"]
    # Window for the normalised panel: same share of bars inside, per axis.
    share_x = float((raw_x.abs() <= 1000).mean())
    share_y = float((raw_y.abs() <= 75).mean())
    lim_x = float(norm_x.abs().quantile(share_x))
    lim_y = float(norm_y.abs().quantile(share_y))

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.40 * TEXT_WIDTH))
    panels = ((axes[0], raw_x, raw_y, raw_bins, 1000, 75,
               r"Signed imbalance $Q_t$ (BTC)", r"Return $r_t$ (bps)", "raw"),
              (axes[1], norm_x, norm_y, norm_bins, lim_x, lim_y,
               r"$Q_t\,/\,V_{24h}$", r"$r_t\,/\,\sigma_{24h}$", "normalised"))
    for ax, x, y, bins, lx, ly, xlabel, ylabel, tag in panels:
        ax.scatter(x, y, s=0.6, alpha=0.03, color=BLUE, linewidths=0, rasterized=True)
        bx = bins["mean_signed_imbalance"]
        lo = bins["p25_log_return"] if "p25_log_return" in bins else bins["p25_return"]
        hi = bins["p75_log_return"] if "p75_log_return" in bins else bins["p75_return"]
        mean = bins["mean_log_return"] if "mean_log_return" in bins else bins["mean_return"]
        ax.fill_between(bx, lo, hi, color=ACCENT, alpha=0.22, linewidth=0, label="bin IQR (25-75%)")
        ax.plot(bx, mean, color=ACCENT, linewidth=1.8, label="bin mean")
        ax.axhline(0, color=DARK_TEAL, linewidth=0.5, alpha=0.6)
        ax.axvline(0, color=DARK_TEAL, linewidth=0.5, alpha=0.6)
        ax.set_xlim(-lx, lx)
        ax.set_ylim(-ly, ly)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(0.97, 0.05, tag, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, color=DARK_TEAL, fontweight="bold")
        if tag in r2:
            ax.text(0.97, 0.15, f"$R^2$ of bin means = {r2[tag]:.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color=DARK_TEAL)
    axes[0].plot([], [], "o", color=BLUE, markersize=3, alpha=0.6, label="bars")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.2,
                   handletextpad=0.4, borderaxespad=0.1)
    axes[1].text(0.03, 0.97, f"window holds the same share of bars\nas the raw panel "
                 f"({100 * share_x:.1f}% on $x$, {100 * share_y:.1f}% on $y$)",
                 transform=axes[1].transAxes, ha="left", va="top", fontsize=6.5, color=DARK_TEAL)
    fig.tight_layout(w_pad=1.5)
    return fig


FIGURES = {
    "02a": ("02a_impact_curve_slide.pdf", fig_02a),
    "04": ("04_normalised_signed_impact_curve_slide.pdf", fig_04),
    "04logx": ("04_normalised_signed_impact_curve_logx_slide.pdf", fig_04_logx),
    "04lin": ("04_normalised_signed_impact_curve_linear_slide.pdf", fig_04_linear),
    "22": ("22_pb_volume_impact_scaling_collapse_slide.pdf", fig_22),
    "26pb": ("26_activity_surface_collapse_pb_slide.pdf", fig_26_pb),
    "26pbhalf": ("26_activity_surface_collapse_pb_half_slide.pdf", fig_26_pb_half),
    "26surf": ("26_activity_surface_collapse_surface_slide.pdf", fig_26_surface),
    "26dec": ("26_activity_surface_deciles_n4000_slide.pdf", fig_26_deciles),
    "oos": ("28_activity_surface_oos_slide.pdf", fig_oos),
    "27": ("27_activity_surface_eta_slide.pdf", fig_27),
    "rob": ("surface_robustness_eta_slide.pdf", fig_robustness),
    "30": ("30_surface_concavity_by_activity_slide.pdf", fig_30),
    "volnorm": ("pb_activity_residuals_raw_vs_normalised_slide.pdf", fig_volnorm),
    "cloudcmp": ("02a_impact_curve_raw_vs_normalised_slide.pdf", fig_cloud_compare),
}


def main() -> None:
    keys = sys.argv[1:] or list(FIGURES)
    unknown = [k for k in keys if k not in FIGURES]
    if unknown:
        raise SystemExit(f"Unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(SLIDE_STYLE)
    for key in keys:
        filename, draw = FIGURES[key]
        print(f"{key}: {filename}")
        fig = draw()
        if fig is None:
            print("  skipped")
            continue
        fig.savefig(OUT / filename)
        plt.close(fig)
        print(f"  wrote {OUT / filename}")


if __name__ == "__main__":
    main()
