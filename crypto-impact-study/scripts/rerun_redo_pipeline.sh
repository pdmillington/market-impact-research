#!/usr/bin/env bash
# Rerun every redo analysis, in order, one heavy job at a time (24 GB machine).
# Assumes the shared data layer (events, paper_events_v2, pb_blocks_v1) is current.
# A failing step is logged and the pipeline continues; check the log at the end.
#
#   bash crypto-impact-study/scripts/rerun_redo_pipeline.sh
#
# Log: crypto-impact-study/reports/redo/rerun.log

set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/shared-methodology/.venv/bin/python"
S="$REPO/crypto-impact-study/scripts"
NB="$REPO/crypto-impact-study/notebooks"
LOG="$REPO/crypto-impact-study/reports/redo/rerun.log"
cd "$REPO"
echo "== rerun started $(date -u '+%Y-%m-%d %H:%M:%S') UTC" > "$LOG"

step() {  # step <label> <command...>
  local label="$1"; shift
  local start=$SECONDS
  echo "-- $label: started $(date -u '+%H:%M:%S')" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then
    echo "-- $label: ok ($((SECONDS - start)) s)" >> "$LOG"
  else
    echo "-- $label: FAILED ($((SECONDS - start)) s); see rerun.log.detail" >> "$LOG"
  fi
}
: > "$LOG.detail"

# 1. The paper's P&B collapse: bridge (paper period), pooled primary sample, by year.
step "P&B bridge 2025-01..2026-05" "$PY" -W ignore "$S/run_pb_collapse.py" --start 2025-01 --end 2026-05 --tag bridge_2025_01_2026_05
step "bridge comparison" "$PY" -W ignore "$S/bridge_comparison.py"
step "P&B pooled 2021-01..2026-08" "$PY" -W ignore "$S/run_pb_collapse.py" --start 2021-01 --end 2026-08 --tag pb_collapse_2021_01_2026_08
for year in 2021 2022 2023 2024 2025; do
  step "P&B $year" "$PY" -W ignore "$S/run_pb_collapse.py" --start "$year-01" --end "$year-12" --tag "pb_collapse_year_$year"
done

# 2. Activity surface. All-N fit (robustness), then the headline fit on N = 250..16,000
#    (at N = 100 only R_N/Q_N is identified), robustness and stability scripts, the
#    like-for-like comparison with the threshold model, then figures 26-31 and the tables.
HEADLINE_N=250,500,1000,2000,4000,8000,16000
step "activity surface (all N)" "$PY" -W ignore "$S/run_activity_surface.py"
step "surface diagnostics (all N)" "$PY" -W ignore "$S/diagnose_activity_surface.py"
step "activity surface (headline N)" "$PY" -W ignore "$S/run_activity_surface.py" --tag activity_surface_n250_2021_2026 --n-values "$HEADLINE_N"
step "surface diagnostics (headline N)" "$PY" -W ignore "$S/diagnose_activity_surface.py" --tag activity_surface_n250_2021_2026 --n-values "$HEADLINE_N"
step "event price rule robustness" "$PY" -W ignore "$S/event_price_rule_robustness.py"
step "surface identification and stability" "$PY" -W ignore "$S/surface_identification_and_stability.py"
step "surface concavity by activity" "$PY" -W ignore "$S/surface_concavity_by_activity.py"
step "surface vs threshold" "$PY" -W ignore "$S/surface_vs_threshold.py"
step "surface power-law scales (A3g)" "$PY" -W ignore "$S/surface_power_law_scales.py"
step "surface robustness rerun (price rules, early period, headline N)" "$PY" -W ignore "$S/surface_robustness_rerun.py"
step "surface shape tests (section 7.5)" "$PY" -W ignore "$S/surface_shape_tests.py"
step "P&B activity residuals on y_t (section 5.2 check)" "$PY" -W ignore "$S/pb_activity_residuals_normalised.py"
step "P&B high-nu residuals split by relative V24h" "$PY" -W ignore "$S/pb_activity_nu_v24_split.py"
step "sigma_24h in high vs ordinary activity (section 5.2 y_t paragraph)" "$PY" -W ignore "$S/pb_activity_sigma_by_state.py"
step "sigma_24h by N (y_t P&B exponent check)" "$PY" -W ignore "$S/pb_sigma24_by_n.py"
step "binned y_t/raw ratio by N (y_t P&B exponent check)" "$PY" -W ignore "$S/pb_binned_ratio_by_n.py"
step "surface figures" "$PY" -W ignore "$S/make_surface_figures.py"
step "surface tables" "$PY" -W ignore "$S/make_surface_tables.py"

# 3. Data audits.
step "event construction audit" "$PY" -W ignore "$S/event_construction_audit.py"
step "data description" "$PY" -W ignore "$S/data_description_stats.py"
step "trading gaps audit" "$PY" -W ignore "$S/trading_gaps_audit.py"

# 4. Paper notebooks not yet repointed: run through the runner (outputs not saved in the notebook).
step "runner notebooks" "$PY" -W ignore "$S/run_paper_notebooks.py" BarConstructionRobustness RegimeResponseCurves \
  StateDependentEffectiveLiquidity ImpactDecayAndLeadLag PatzeltBouchaudScaling

# 5. Repointed notebooks: execute in place so their saved outputs are current. The kernel is
#    pinned to the project venv (alpha-search-venv); `python3` would resolve to whichever
#    Jupyter installation runs nbconvert (e.g. Anaconda, with different package versions).
"$PY" "$S/build_activity_surface_notebook.py" >> "$LOG.detail" 2>&1
for name in PowerLawImpact ImbalanceResponseSymmetry VolatilityDayInfluence ActivitySurface; do
  step "notebook $name" env MPLBACKEND=Agg "$REPO/shared-methodology/.venv/bin/jupyter" nbconvert --to notebook \
    --execute --inplace --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=alpha-search-venv "$NB/$name.ipynb"
done

echo "== rerun finished $(date -u '+%Y-%m-%d %H:%M:%S') UTC" >> "$LOG"
