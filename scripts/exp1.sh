#!/usr/bin/env bash
# Experiment 1: does loop depth help on real features? (offline, LIBERO)
#
#   R0        untied 4-layer flow expert (control)
#   R1        looped dense core, fixed K=4 in training (plan.md as written)
#   R1 kmax8  same, K ~ U[1,8] per step (AUDIT.md A3 fix for K=8 extrapolation)
#   R2 kmax8  looped MoE core, K ~ U[1,8]
#
# Backbone frozen (Qwen3-VL-2B), features cached once; only the head varies.
# Metric: sampled-chunk MSE on held-out *episodes* at K = 1, 2, 4, 8. This is an
# offline proxy for go/no-go gate 1, not a substitute for LIBERO rollouts.
#
#   scripts/exp1.sh cache        # build the feature cache (GPU, ~once)
#   scripts/exp1.sh train        # train all runs for SEEDS
#   scripts/exp1.sh summary
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
export PYTHONPATH=""                     # system ROS paths break the venv
export PYTHONUNBUFFERED=1                # logs are redirected to files; show progress live
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
CACHE=${CACHE:-cache/libero_qwen3vl2b}
OUT=${OUT:-runs/exp1}
STEPS=${STEPS:-10000}                    # ~67 epochs of the ~19k train samples at batch 128
BATCH=${BATCH:-128}         # 256 OOMs next to the other GPU tenants (R1 BPTT over K<=8)
LR=${LR:-1e-4}                           # plan.md: 1e-4 for batch 64-128
SEEDS=${SEEDS:-0}
RUNS=${RUNS:-"R0 R1_kmax8"}               # first pass; follow-ups: R1_k4 R2_kmax8
MAX_FRAMES=${MAX_FRAMES:-20000}
CACHE_BATCH=${CACHE_BATCH:-64}
EVAL=(--eval-every 1000 --eval-batches 8)
PARALLEL_SEEDS=${PARALLEL_SEEDS:-0}      # 1: train all SEEDS at once too (needs a GPU to ourselves)

case "${1:-}" in
  cache)
    $PY -m orbitvla.cache_features --repo-id HuggingFaceVLA/libero --out "$CACHE" \
        --max-frames "$MAX_FRAMES" --ctx-len "${CTX_LEN:-168}" --batch-size "$CACHE_BATCH" ;;
  train)
    # All runs of a seed train concurrently on one GPU (heads are small); logs in $OUT/logs.
    # PARALLEL_SEEDS=1 also runs the seeds concurrently.
    mkdir -p "$OUT/logs"
    common=(--data "$CACHE" --steps "$STEPS" --batch-size "$BATCH" --lr "$LR" --out "$OUT" --num-workers 4 "${EVAL[@]}")
    for s in $SEEDS; do
      for r in $RUNS; do
        case "$r" in
          R0)       args=(--run R0) ;;
          R1_k4)    args=(--run R1 --tag k4) ;;
          R1_kmax8) args=(--run R1 --tag kmax8 --train-loops-max 8) ;;
          R2_kmax8) args=(--run R2 --tag kmax8 --train-loops-max 8) ;;
          *) echo "unknown run $r" >&2; exit 2 ;;
        esac
        $PY -m orbitvla.train "${args[@]}" --seed "$s" "${common[@]}" > "$OUT/logs/${r}_s$s.log" 2>&1 &
      done
      [ "$PARALLEL_SEEDS" = 1 ] || wait
    done
    wait
    grep -H "peak GPU\|Error" "$OUT"/logs/*.log || true ;;
  summary)
    $PY scripts/summarize.py "$OUT" ;;
  *) echo "usage: $0 cache|train|summary" >&2; exit 2 ;;
esac
