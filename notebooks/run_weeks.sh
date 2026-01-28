#!/usr/bin/env bash
set -euo pipefail

WEEKS=(0 2 4 6 8 10 12 14 16 18 20)

OUT_DIR="results_"
mkdir -p "$OUT_DIR"

MASTER_LOG="$OUT_DIR/all_runs.log"
: > "$MASTER_LOG"

echo "Saving ALL output to: $MASTER_LOG"
echo

{
  echo "TEMPORAL EWS – BATCH RUN"
  echo "Date: $(date)"
  echo "Host: $(hostname)"
  echo "Working dir: $(pwd)"
  echo "Python: $(python3 -V 2>&1)"
  echo "--------------------------------------------"
} >> "$MASTER_LOG"

# -----------------------------
# Per-week runs (snapshot only)
# -----------------------------
for W in "${WEEKS[@]}"; do
  echo "=============================="
  echo "Running week $W"
  echo "=============================="

  WEEK_OUT="$OUT_DIR/week_$W"
  mkdir -p "$WEEK_OUT"

  python3 train_supervised.py \
    --pred_week "$W" \
    --experiment E4_full_realistic \
    --threshold auto \
    --min_at_risk_precision 0.0 \
    --out_dir "$WEEK_OUT" \
    --plots \
    --skip_sweep \
    --use_xgb_main \
    2>&1 | tee "$WEEK_OUT/week_${W}.log" >> "$MASTER_LOG"
done

{
  echo
  echo "--------------------------------------------"
  echo "ALL RUNS COMPLETE"
  echo "--------------------------------------------"
} >> "$MASTER_LOG"

echo
echo "Done."
echo "Master log: $MASTER_LOG"
echo "Sweep results: $SWEEP_OUT/sweep_results.csv"
echo "AUC pivot: $SWEEP_OUT/roc_auc_over_time.csv"
echo "Recall(0) pivot: $SWEEP_OUT/recall_fail_over_time.csv"