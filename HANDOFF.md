# Handoff: where OrbitVLA stands and how to resume

Last updated 2026-12-01. Branch `exp1-libero-setup`, not yet merged into `main`.

> **Update 2026-12-02:** the status and next steps below are from 12-01 and partly superseded. Since then: the eval metric was replaced (energy score), checkpoints and `--eval-only` were added, experiment 1 was rerun with 3 seeds without R2 (MoE dropped), and experiment 2 (simple vs complex suites) was added. See `HISTORY.md` for the current state and decisions.

## Status in one paragraph

Experiment 1 (R0 control vs R1 looped head, LIBERO, frozen Qwen3-VL-2B features) has had a first pass on seed 0.
- R0 trained to 10k steps.
- R1 `kmax8` was stopped by hand at about 5k steps and has no checkpoint.
- **Result:** R1 converges to about R0's held-out chunk MSE but shows **no depth effect** (K=1..8 within ~2%).
- **Blocker:** chunk MSE is biased. R0 scores 0.083 with 1 ODE step vs 0.118 with 10, because one step predicts the mean action. So the current metric can't run the compute-matched comparison the experiment needs.

Full numbers are in `experiments/exp1.md`. `docs/primer.html` is a beginner explainer (published privately as an artifact).

## Next steps, in priority order

1. **Replace the eval metric** in `orbitvla/train.py` (`eval_depth_sweep` / `compute_grid`). Options:
   - MSE of the mean of N samples;
   - best-of-N MSE;
   - ideally, LIBERO rollout success (no sim harness exists yet).

   Keep reporting layer evals per chunk (AUDIT A1).
2. **Re-evaluate R0** from `runs/exp1/R0_s0/head.pt` with the new metric. No retraining is needed; a small eval-only entry point has to be added.
3. **Rerun R1 `kmax8`** to 10k steps (`RUNS=R1_kmax8 scripts/exp1.sh train`). Consider saving checkpoints periodically, since the trainer currently saves only at the end.
4. **Only if depth shows an effect:** run seeds 1 and 2, then `R1_k4` and `R2_kmax8`.
5. **Still-open decisions** from AUDIT.md: the gate-2 metric (A2), the self-distillation ramp (A7), the gate threshold (A8). Teacher caching for R3 is not built.

## Resume from a fresh machine

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev,cache]'
env -u PYTHONPATH .venv/bin/python -m pytest -q          # 13 tests, CPU
scripts/exp1.sh cache     # ~8 min on one GPU: downloads LIBERO (33 GB) + Qwen3-VL-2B (4 GB), writes 13 GB
scripts/exp1.sh train     # RUNS, SEEDS, STEPS, BATCH, LR overridable by env; defaults R0 + R1_kmax8, bs128, 10k steps
scripts/exp1.sh summary
```

## What exists on the original machine (git-ignored, not pushed)

| Path | What |
|---|---|
| `cache/libero_qwen3vl2b/` | 20k cached samples, 40 shards, 13 GB, ctx_len 168, no truncation |
| `runs/exp1/R0_s0/` | finished R0: `head.pt`, `eval.json` (incl. compute grid), `log.jsonl` |
| `runs/exp1/R1_kmax8_s0/` | partial R1: `log.jsonl` only (evals to 5k) |
| `~/.cache/huggingface/lerobot/hub/` | the LIBERO dataset (33 GB) |

All of these can be regenerated from the code:
- **Cache:** `scripts/exp1.sh cache`, about 8 min plus downloads. The same 20k frames are picked every time; bf16 features may differ slightly by GPU or batch size, which is harmless.
- **R0 checkpoint:** `RUNS=R0 scripts/exp1.sh train`, about 20 min.
- **R1 run:** `RUNS=R1_kmax8 scripts/exp1.sh train`, about 35 min.

Retrained results come out close but not bit-identical, because GPU training is nondeterministic.

**Reproducibility gap:** the HF dataset and model revisions are **not pinned**, so a rebuild downloads whatever is latest. The ones used here are LIBERO snapshot `86958911c0f959db2bbbdb107eb3e17c5f9c798e` and Qwen3-VL-2B-Instruct snapshot `89644892e4d85e24eaac8bacfd4f463576704203`. Pin them (a `revision=` arg in `cache_features.py`) before relying on a rebuild.

## Gotchas learned the hard way

- **ROS `PYTHONPATH`** breaks the venv and pytest. Use `env -u PYTHONPATH`; `exp1.sh` clears it itself.
- **Shared GPU (32 GB).** Other tenants (a `reno` uvicorn app ~17 GB, Isaac Sim jobs) come and go. Batch 256 ran out of memory; batch 128 fits R0 + R1 side by side, at about 2 GB and 7 GB. Check `nvidia-smi` first, and never kill processes that aren't ours.
- **CPU threads.** PyTorch's default thread count made the image processor about 100× slower on this busy host. Both entry points now cap it at 8.
- **Don't use `--reader lerobot`** on big datasets: it writes a full Arrow copy to `~/.cache`. Disk is tight (~25 GB free).
- **Don't edit `scripts/exp1.sh` while it runs.** Bash reads scripts incrementally, and editing a running script caused a syntax error.
- **`pkill -f` / `pgrep -f` patterns** match the calling shell's own command line and kill it. Look up PIDs first, or use a pattern that can't match itself.
- **bf16 features** differ from fp32 by about 8% per token at any batch size. That's normal, not a bug.
- **Git identity** is set per-repo (`git config user.name/email`) to match the existing author. Commit on a branch, not `main`.
