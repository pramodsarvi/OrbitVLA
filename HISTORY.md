# History: work done and decisions

The running log of the project: what was done, what was decided and why. **Append to it** whenever work is done or a decision is made; never rewrite past entries (add a later entry that supersedes them instead). Times are UTC.

- `plan.md`: the experiment spec. `AUDIT.md`: where the code departs from the plan (A1–A8).
- `HANDOFF.md`: how to resume. `experiments/*.md`: per-experiment setup and results.
- This file: the chronological record, plus the decision log at the bottom.

---

## Timeline

### 2026-12-01: scaffold and first pass of experiment 1

- **Initial scaffold** (`013820f`): looped action heads R0–R3 (`heads.py`), losses (`losses.py`), configs and presets (`config.py`), synthetic-data trainer (`train.py`), feature-caching script, `AUDIT.md`.
- **Experiment 1 setup** (`09b877d`): LIBERO feature cache with frozen Qwen3-VL-2B (`cache_features.py`, parquet reader), split by episode, `compute_grid` eval (K × ODE steps), `scripts/exp1.sh`, `scripts/summarize.py`.
- **First pass, seed 0, on a shared 32 GB GPU:** R0 ran to 10k steps (held-out chunk MSE 0.118). R1 `kmax8` was stopped by hand at ~5k steps with no checkpoint. R1 caught up to R0 (2.5% behind at 5k), but there was **no depth effect**: K=1..8 stayed within ~2%. Details in `experiments/exp1.md`.
- **Blocker found:** chunk MSE is biased toward predicting the mean action. R0 scores 0.083 with 1 ODE step vs 0.118 with 10, so it cannot rank runs at equal compute.
- `HANDOFF.md` written (`402f5ee`, `a551ffb`); it notes that the HF dataset and model revisions are not pinned.

### 2026-12-02: new machine, eval metric fixed, experiments 1 and 2

Machine: a single A100 80 GB, shared with another user's jobs (Isaac sim, a VLM server, demo collection; 5–31 GB over the day).

- **12:25 Setup.** Python 3.12 venv with `.[dev,cache]`; torch 2.15 + CUDA. All 13 tests passed.
- **12:30 Pinned HF revisions** (D1). `cache_features.py` now defaults `--revision` / `--model-revision` to the snapshots used on 12-01 and records them in `manifest.json`.
- **12:35–12:50 Rebuilt the feature cache:** `cache/libero_qwen3vl2b`, 20,000 samples, 40 shards, 13 GB, ctx_len 168, 0 truncated, 9.7 min of encoding. The `exp1.sh: syntax error` at the end of `logs/cache.log` is harmless: the script was edited while bash was running it (the known gotcha in `HANDOFF.md`), after caching had finished.
- **12:35 New eval metric** (D2). `chunk_metrics` in `train.py` draws N samples per held-out input and reports `chunk_mse`, `mean_mse`, `best_mse` and `energy`. New tests in `tests/test_eval.py`. `summarize.py` ranks compute budgets by `energy`.
- **12:35 Checkpoints and eval-only mode** (D4): `--ckpt-every` (default 1000) and `--eval-only <run dir>`; `config_from_dict` in `config.py`.
- **12:40 GPU target ~60% VRAM** (user request; D5). Measured per-run peaks at batch 128: R0 1.4, R1 `k4` 2.7, R1 `kmax8` 4.8, R2 `kmax8` 6.8 GiB. Added `PARALLEL_SEEDS=1` to `exp1.sh`.
- **12:41 Experiment 1 launched:** 4 variants × 3 seeds (12 runs) at once (D6). This reached 74 GB (90%), because real usage was above the probe estimates and another user's jobs had started. Stopped our seed-2 runs (D7), which brought it down to 51 GB (62%). Seed 2 was queued behind seeds 0–1 via `logs/seed2_relay.sh`.
- **13:00 Training dashboard:** `scripts/report.py` writes `runs/<dir>/report.html` (D11). Checked by rendering in headless Chrome, light and dark.
- **13:04 Restarted experiment 1** (D3, D8). The 8-sample mid-training evals took more than 13 min each for R1. Evals during training now use 2 samples; the final eval keeps 8. The partial runs (≤3.4k steps) went to `runs/exp1_aborted/`. The first attempt to stop the processes was blocked by the auto-mode permission check, but stopping the launcher tasks had already ended them.
- **13:35 Dropped R2 (MoE)** (user request; D9). It ran at 0.58 steps/s, about 5× slower per step than R0, and would have set the end time (~20:00–21:00). The partial runs (~1k steps) went to `runs/exp1_dropped/`. With its memory freed, seed 2 of R0 / R1 `k4` / R1 `kmax8` started at once instead of waiting.
- **14:03–14:11 R0 seeds 0 and 1 finished.** Held-out energy 0.1806 / 0.1792, mean-of-8 MSE 0.080 / 0.078. The final eval took ~8 min.
  - **The metric fix is confirmed on real data.** Energy ranks 10 ODE steps best (0.181, vs 0.211 at 1 step), while `chunk_mse` still prefers 1 step (0.084).
  - **Generalization plateau.** R0's training loss keeps falling (0.178 → 0.137 from step 3k to 10k), but held-out energy has been flat at ≈0.182 since ~7k. Capacity is not the bottleneck; data coverage (~7% of LIBERO's frames) and the frozen backbone are the likely limits.
- **14:15 Experiment 2 set up** (user request: a simple vs a complex task; D10). Added `--tasks` / `--val-frac` (stored in config), `scripts/exp2.sh` (MAX_PARALLEL queue) and a task-filter test (18 tests). Queued to start when experiment 1's seeds 0–1 finish.
- **14:30 Recorded in git** (D12). Added this file, and `logs/` to `.gitignore`.
- **14:40 Experiment 2 started early.** The other user's jobs had exited and our runs were at 37 GB (46%), below the ~60% target (D5). Instead of waiting for experiment 1, exp2 started with `MAX_PARALLEL=2`. A watcher raises the xargs parallelism with `SIGUSR1` (GNU xargs adds one slot per signal): to 4 when exp1 seeds 0–1 finish, and to 8 when seed 2 finishes.
- **14:50 `HANDOFF.md` reproduce section rewritten** for a from-scratch rerun of today's setup: cache → exp1 (R0, R1 `k4`, R1 `kmax8` × 3 seeds) → exp2 → reports, with times, disk and VRAM needs.

---

## Decision log

Each entry gives the decision, why it was made, and what it affects. Status is **open** where the question is not settled.

| ID | Date | Decision | Why | Affects / where |
|---|---|---|---|---|
| D1 | 12-02 | Pin the dataset (`HuggingFaceVLA/libero@86958911…`) and the backbone (`Qwen3-VL-2B-Instruct@89644892…`) by default. | A rebuild otherwise downloads whatever is latest, so caches would silently differ across machines. | `cache_features.py`; pass `--revision main` for the latest. |
| D2 | 12-02 | The primary held-out metric is the **energy score** over N sampled chunks. Keep `chunk_mse` for continuity and add `mean_mse` / `best_mse`. | `chunk_mse` rewards collapsing to the mean action, so it can't compare runs across ODE steps or K. Energy is a strictly proper scoring rule. Of the options in `HANDOFF.md` (mean-of-N, best-of-N, rollouts), this reports the first two and adds the proper score; rollouts still need a sim harness. | `orbitvla/train.py: chunk_metrics`; `summarize.py`, `report.py` rank by energy. |
| D3 | 12-02 | Use 2 samples per input in mid-training evals and 8 in the final eval. | 8 mid-training made each R1 eval take more than 13 min, adding hours per run. 2 is the minimum for an energy score. | `--eval-samples`, `--final-eval-samples`. |
| D4 | 12-02 | Save `ckpt.pt` every 1000 steps; add `--eval-only`. No resume-training flag yet. | The first-pass R1 run was lost with no checkpoint; re-scoring old runs with new metrics needs an eval-only path. | `train.py`. |
| D5 | 12-02 | Fill the GPU (target ~60% VRAM, user request) by running **more runs at once, not a bigger batch**. | Batch 128 / lr 1e-4 / 10k steps stays comparable with the 12-01 first pass. | `exp1.sh PARALLEL_SEEDS`, `exp2.sh MAX_PARALLEL`. |
| D6 | 12-02 | Run 3 seeds of every variant now, instead of `HANDOFF.md`'s "seeds 1–2 only if depth shows an effect". | Spare GPU capacity made it free in wall-clock time, and AUDIT requires ≥3 seeds before any claim. | exp1. |
| D7 | 12-02 | Keep our share of VRAM near 60% and leave headroom for the other user's jobs. Never stop processes that aren't ours. | Shared GPU: their usage grew from 5 to 31 GB during the day. At 90% total, an eval could have run out of memory before the first checkpoint. | Run scheduling. |
| D8 | 12-02 | Restart experiment 1 from scratch after changing eval cost, rather than resuming. | There is no resume flag, and restarting kept every run identical in setup; the loss was ~23 min of compute. | `runs/exp1_aborted/` (partial, not comparable). |
| D9 | 12-02 | **Drop R2 (MoE) from experiment 1** (user request). | ~5× slower per step than R0 (per-expert routing loop), and it set the experiment's end time. | No evidence on go/no-go gate 2 (A2, already open), and R3 (built on R2) is blocked. To rerun: `RUNS=R2_kmax8 SEEDS="0 1 2" PARALLEL_SEEDS=1 scripts/exp1.sh train`. Partial runs in `runs/exp1_dropped/`. |
| D10 | 12-02 | Experiment 2: R0 vs R1 `kmax8` on **LIBERO-Object (tasks 20–29, simple)** vs **LIBERO-Long (0–9, complex)**. 3 seeds, 3000 steps, 10% of episodes held out, same cache. | Tests whether looping helps more on multi-step tasks, the project's core claim. 3000 steps on about a quarter of the data keeps the number of epochs close to exp1's. 10% held out gives ~40 episodes per suite. | `scripts/exp2.sh`, `--tasks`. |
| D11 | 12-02 | The training-loss chart plots the **final loop's** velocity loss, not `loss/flow`. | For looped heads, `loss/flow` is the k^γ-weighted average over all loops, so it isn't comparable with R0. | `scripts/report.py`. |
| D12 | 12-02 | Keep this file as the running history. Commit to `exp1-libero-setup`, not `main`. Don't track `logs/`. | The user asked for a tracked history of work and decisions. `logs/` holds machine-specific run output. | `HISTORY.md`, `.gitignore`. |
| D13 | 12-02 | **Train on simple suites only**: LIBERO-Object (20–29) and LIBERO-Spatial (30–39); no Long or Goal (user request). `scripts/exp2.sh` defaults to `SUITES="object spatial"`. Before training, fixed two bugs from a code audit: (1) `eval_depth_sweep` reseeded the global torch RNG, so after the first mid-training eval all seeds shared training noise, t and shuffle order (now wrapped in `torch.random.fork_rng`); (2) `flow_targets` sampled t ~ Beta(1.5,1), skewed to the *clean* end under this repo's convention (t=1 clean); now t = 1 − Beta(1.5,1), mean ≈ 0.40. | User asked to train on basic tasks only. Both bugs invalidate earlier multi-seed and few-step comparisons. | Exp1/exp2 results from before this commit are not comparable with new runs. Other audit findings (padded-dim drift at sampling, gate labels unmasked, episode-end action padding, final-loop loss weight) are still open. |
| — | open | Gate 2 metric (A2); self-distillation ramp (A7); gate threshold calibration (A8); `ode_steps=1` R1b variant (A1). | Carried over from `AUDIT.md`; not yet decided. | |
| — | open | Backbone: frozen general VLM (Qwen3-VL-2B) vs a smaller or robotics-pretrained one vs LoRA fine-tuning. | Raised 12-02: Qwen3-VL was not trained on robot data, and the held-out plateau suggests the features or data are the limit. Options discussed: SmolVLM2-500M (cheap, same pipeline), SmolVLA / π0 backbones, LoRA (Phase 3 trainer), a small model from scratch. | Pending the exp1/exp2 results. |
