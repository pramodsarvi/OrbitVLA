# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Read first

**Resuming work? Start with `HANDOFF.md`:** current status, next steps, and environment gotchas.

**`HISTORY.md` is the running log of work and decisions (D1, D2, …).** Append an entry whenever you do work or make a decision; never rewrite past entries.

`plan.md` is the experiment spec. `AUDIT.md` records where the code departs from the plan and why; code comments cite its IDs (A1–A8). Where the two disagree, the code follows `AUDIT.md`. Read both before changing the design. The "Not built yet" list in `AUDIT.md` is out of date: `orbitvla/cache_features.py` now exists.

## Commands

The system `PYTHONPATH` points at ROS (Python 3.10) and breaks the venv, including pytest plugin loading. Prefix commands with `env -u PYTHONPATH`; `scripts/exp1.sh` clears it itself.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
env -u PYTHONPATH .venv/bin/python -m pytest -q                                  # all tests (CPU, fast)
env -u PYTHONPATH .venv/bin/python -m pytest -q tests/test_heads.py -k adaptive  # single test
# smoke-train on the built-in synthetic dataset (--data defaults to "synthetic")
env -u PYTHONPATH .venv/bin/python -m orbitvla.train --run R2 --steps 400 --batch-size 32 --d-model 128 --ctx-dim 256
```

Useful trainer flags:
- `--train-loops-max N` samples K ~ U[1, N] per step (needed for K=8 to extrapolate, A3).
- `--eval-every N` / `--eval-batches N` run the depth sweep mid-training and log it to `log.jsonl`.
- `--eval-ode-steps 1,2,3,5,10` (default) sets the ODE-step axis of the final `compute_grid` (K × ODE steps) written to `eval.json`.
- `--eval-samples N` (default 2) / `--final-eval-samples N` (default 8) set samples per held-out input for the mid-training evals and for the final `eval.json`. Eval cost scales with N: 8 samples mid-training made each R1 eval take about 13 min.
- `--ckpt-every N` (default 1000) overwrites `ckpt.pt`; `--eval-only <run dir>` re-scores `head.pt` (or `ckpt.pt`) with the current metrics and rewrites `eval.json`. There is no resume-training flag.
- `--tasks 20-29` trains and evaluates on a subset of `task_index` (stored in `config.json`, so `--eval-only` rebuilds the same split). In `HuggingFaceVLA/libero`, task indices 0–9 are LIBERO-Long, 10–19 Goal, 20–29 Object and 30–39 Spatial. `--val-frac` sets the held-out share of episodes (default 0.05).
- `--tag` adds a suffix to the run directory.
- `--seed`, `--out`, `--num-workers`.

Cache backbone features (needs `pip install -e '.[cache]'` and a GPU):
```bash
env -u PYTHONPATH .venv/bin/python -m orbitvla.cache_features --repo-id HuggingFaceVLA/libero --out cache/<name> --max-frames 20000 --ctx-len 168
```
- **Output.** `*.pt` shards plus `manifest.json` and `stats.json`. Train on it with `--data cache/<name>`. `train.py` takes `ctx_dim`, `ctx_len` and the other data dims from the manifest. The shard format is documented at the top of `orbitvla/data.py`.
- **Reader.** The default `--reader parquet` reads LeRobot v3 *image* datasets straight from parquet. Avoid `--reader lerobot` on large datasets: `LeRobotDataset` loads via `datasets.from_parquet`, which writes a full Arrow copy to `~/.cache` (about 32 GB for LIBERO).
- **Sampling.** `--max-frames` samples evenly across the whole dataset.
- **Episode split.** Shards store `episode_index` and `task_index`. `train.py` then splits train and val by episode, with the same split for every run.
- **Context length.** Qwen3-VL-2B with two 224px images plus a LIBERO instruction is about 140–155 tokens, so `--ctx-len 168` suffices; truncation is reported in the manifest.
- **bf16.** bf16 features differ from fp32 by about 8% per token (median), at any batch size. This is normal bf16 inference noise, not a batching bug.

Experiment 1 (R0 vs R1 vs R2 on LIBERO features) is scripted in `scripts/exp1.sh cache|train|summary`. Env vars override it: `RUNS` (named variants `R0`, `R1_k4`, `R1_kmax8`, `R2_kmax8`, mapped to flags inside the script), `SEEDS`, `STEPS`, `BATCH`, `LR`, `CACHE`, `OUT`. All runs of a seed train concurrently on one GPU, with logs in `$OUT/logs/`. Results so far are in `experiments/exp1.md`. Experiment 2 (`scripts/exp2.sh train|summary`) compares R0 with R1 `kmax8` per suite: LIBERO-Object (simple) vs LIBERO-Long (complex), 3000 steps, 10% held-out, at most `MAX_PARALLEL` runs at once. `scripts/report.py runs/<dir>` writes a self-contained `runs/<dir>/report.html`: progress, training loss, held-out metric curves, the depth curve, the compute-matched frontier, grad norm, LR and MoE balance. It works mid-training and needs no extra dependencies. `scripts/summarize.py runs/<dir>` tabulates `eval.json` files together with layer evaluations per chunk.

The trainer writes `runs/<RUN>_s<seed>/{config.json,log.jsonl,eval.json,head.pt}`. `head.pt` is saved at the end; a killed run keeps only its last `ckpt.pt`.

## Architecture

- **One objective, four heads.** Every run uses the same rectified-flow loss and the same `ode_steps` (A1). The runs differ only in the head. `config.preset("R0".."R3")` changes only head and loss fields; data, optimizer and `ode_steps` are shared.
  - R0: `FlowExpert`.
  - R1: `LoopedHead`.
  - R2: R1 with `moe=True`.
  - R3: R2 with `gate=True`, plus teacher, self-distillation and gate loss weights.
- **`LoopedHead` (`heads.py`).** The prelude runs once. Each loop k then:
  1. re-injects the prelude output: `inject([norm(h); e]) + loop_emb(k)`;
  2. runs the shared core;
  3. runs the coda and readout.

  So `HeadOutput.v_loops` holds one velocity per loop, and `losses.compute_loss` builds everything on it: deep supervision weighted ∝ k^γ, loop 4→2 self-distillation, and gate labels (`‖v_k − v_K‖/‖v_K‖ < gate_tol`, A8). The gate reads a detached state. Adaptive early exit is per sample and runs only in eval with `gate_threshold` set.
- **Loop embedding.** It is sinusoidal(k) followed by an MLP, not a lookup table, so K beyond the training depth isn't an untrained row (A3; there is a test for this).
- **Teacher term (R3).** It is L2 between the implied clean action `x_t + (1−t)·v` and the cached teacher chunk, not KL (A5). It applies only when shards carry `teacher_actions`.
- **Action dims.** Actions and proprio are zero-padded to 32 dims. `action_mask` must be applied in every loss and metric.
- **Cosine loss.** `velocity_loss` floors the prediction norm at 0.25·‖target‖ (A6). Removing the floor brings back step-0 gradient norms around 5e5.
- **Parameter counts.** `param_report()` gives unique and active-per-token counts. MoE inflates the unique count, so go/no-go gate 2 is unresolved (A2).
- **Eval.** `eval_depth_sweep` samples N chunks per held-out input at K = 1, 2, 4, 8 (plus `adaptive` for R3), with the same noise for every K and ODE-step count. `chunk_metrics` reports `chunk_mse` (single sample), `mean_mse`, `best_mse` and `energy` (energy score, a proper scoring rule; rank with it). `compute_grid` repeats the sweep over ODE steps, so R1 and R0 can be compared at equal layer evaluations per chunk (A1). It is a proxy only. There is no sim rollout harness yet. **Known flaw of `chunk_mse`:** it rewards predicting the mean action, so fewer ODE steps score *better* (R0: 0.083 at 1 step vs 0.118 at 10). Draw compute-matched conclusions from `energy`, not `chunk_mse`.

## Scope and constraints

- **Frozen backbone.** The VLM is not in this repo. R0–R3 use a frozen backbone with cached bf16 features. LoRA (which plan.md applies in every phase) moves to Phase 3 with live features, in a trainer that doesn't exist yet (A4).
- **Memory.** Cached features take about 1 MiB per sample. `CachedFeatureDataset` keeps shards memory-mapped, so never copy the whole dataset into RAM.
- **Not implemented, though plan.md lists them:** DDP / multi-GPU, `torch.compile`, LoRA, teacher caching, LIBERO / RoboTwin rollouts. `train.py` is single-process: AdamW, warmup + cosine, bf16 autocast on CUDA, grad clip 1.0.
- **Open decisions; don't settle them silently:**
  - gate 2 metric (A2);
  - self-distillation weight is a constant 0.5 and should ramp up after warmup (A7, TODO);
  - gate threshold of 0.5 needs latency calibration (A8);
  - an `ode_steps=1` R1b variant (A1).
- **Plan defaults** (`config.py`): chunk `n=50`, lr 1e-4, batch 64, K=4 in training, 8 experts top-2, `max_loops=16`. Go/no-go gates are in plan.md; AUDIT.md adds the statistical requirements (≥3 seeds, ≥50 rollouts per task, CIs).
