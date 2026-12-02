#!/usr/bin/env bash
# Experiment 2: does loop depth help more on complex tasks? (offline, LIBERO suites)
#
# Same frozen Qwen3-VL-2B feature cache as exp1, filtered by task_index into suites:
#   object  20-29  LIBERO-Object: single pick-and-place, varies only by object   (simple)
#   long     0-9   LIBERO-Long (LIBERO-10): two-step, long-horizon tasks          (complex)
#   (spatial 30-39 and goal 10-19 also work: SUITES="object spatial goal long")
#
# Heads: R0 (untied control) vs R1 kmax8 (looped, K ~ U[1,8]). Hypothesis: if looping adds
# useful compute, the R1-vs-R0 gap and the K=1 -> K=8 slope are larger on `long`.
# Metric: held-out energy score (proper; see orbitvla.train.chunk_metrics) at K = 1, 2, 4, 8.
#
#   scripts/exp2.sh train      # MAX_PARALLEL runs at a time on one GPU
#   scripts/exp2.sh summary
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
export PYTHONPATH=""                     # system ROS paths break the venv
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
CACHE=${CACHE:-cache/libero_qwen3vl2b}
OUT=${OUT:-runs/exp2}
STEPS=${STEPS:-3000}                     # ~5k samples/suite: ~70 epochs, about exp1's 67
BATCH=${BATCH:-128}
LR=${LR:-1e-4}
SEEDS=${SEEDS:-"0 1 2"}
SUITES=${SUITES:-"object spatial"}       # simple suites only (D13); add "long goal" for complex
HEADS=${HEADS:-"R0 R1_kmax8"}
MAX_PARALLEL=${MAX_PARALLEL:-6}          # ~2-7 GiB each; the GPU is shared

suite_tasks() {
  case "$1" in
    long) echo 0-9 ;; goal) echo 10-19 ;; object) echo 20-29 ;; spatial) echo 30-39 ;;
    *) echo "unknown suite $1" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  train)
    mkdir -p "$OUT/logs"
    jobs_file=$(mktemp)
    for s in $SEEDS; do for suite in $SUITES; do for h in $HEADS; do
      case "$h" in
        R0)       args="--run R0 --tag $suite" ;;
        R1_kmax8) args="--run R1 --tag kmax8_$suite --train-loops-max 8" ;;
        *) echo "unknown head $h" >&2; exit 2 ;;
      esac
      echo "$args --tasks $(suite_tasks "$suite") --seed $s|${h}_${suite}_s$s" >> "$jobs_file"
    done; done; done
    common="--data $CACHE --steps $STEPS --batch-size $BATCH --lr $LR --out $OUT --val-frac 0.1 --num-workers 4 --eval-every 500 --eval-batches 8"
    # one line per run: "<train args>|<log name>"; at most MAX_PARALLEL at once
    xargs -a "$jobs_file" -d '\n' -P "$MAX_PARALLEL" -I{} bash -c \
      'line="{}"; $0 -m orbitvla.train ${line%%|*} '"$common"' > "'"$OUT"'/logs/${line##*|}.log" 2>&1 || echo "FAILED ${line##*|}"' "$PY"
    rm -f "$jobs_file"
    grep -H "peak GPU\|Error" "$OUT"/logs/*.log || true ;;
  summary)
    $PY scripts/summarize.py "$OUT"
    $PY scripts/report.py "$OUT" ;;
  *) echo "usage: $0 train|summary" >&2; exit 2 ;;
esac
