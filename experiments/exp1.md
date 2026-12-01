# Experiment 1: does loop depth help on real backbone features?

**Question.** On real VLM features, does a weight-tied looped head (R1, R2) reach the same or lower action error as the untied control (R0)? And does more loop depth at inference (K = 1 → 8) actually reduce error?

This is the offline precursor to go/no-go gate 1. It catches a flat depth curve or a broken K=8 extrapolation *before* any simulator rollouts.

## Setup (held constant across runs)

| | |
|---|---|
| Data | `HuggingFaceVLA/libero` (LeRobot v3): 4 LIBERO suites, 40 tasks, 1,693 episodes, 273k frames at 10 Hz, third-person and wrist cameras |
| Sampling | 20,000 frames spaced evenly across the dataset, about 12 per episode |
| Split | by **episode**: 5% of episodes held out, fixed seed, same split for every run |
| Backbone | Qwen3-VL-2B-Instruct, **frozen**, last hidden layer, bf16, images at 224 px, `ctx_len` 168 (AUDIT A4) |
| Actions | chunk n = 50 (5 s at 10 Hz), 7-dim, quantile-normalized to [-1, 1], padded to 32 dims with a mask |
| Objective | rectified flow, 10 Euler ODE steps at eval for every run (AUDIT A1) |
| Optimizer | AdamW, lr 1e-4, warmup then cosine, grad clip 1.0, bf16 autocast, batch 64 |

## Runs

| Run | Head | Train depth | Unique / active params |
|---|---|---|---|
| R0 | untied 4-layer flow expert | — | 18.5M / 18.5M |
| R1 `k4` | prelude 1 + shared dense core 2 + coda 1 | K = 4 fixed (plan.md as written) | 19.5M / 19.5M |
| R1 `kmax8` | same | K ~ U[1, 8] per step (AUDIT A3) | 19.5M / 19.5M |
| R2 `kmax8` | same with an 8-expert top-2 MoE core | K ~ U[1, 8] | 48.9M / 23.7M |

## Metric

**Sampled-chunk MSE** on held-out episodes. The head samples a full 50-step chunk from noise (10 ODE steps), and the result is compared with the ground-truth chunk in normalized action space, masked to the 7 real dims. The noise is fixed per batch, so all K values see the same noise. Each result is reported next to layer evaluations per chunk (`scripts/summarize.py`).

**What would count as a positive result:**
- R1/R2 at K=4 is at or below R0;
- error decreases monotonically from K=1 to K=4;
- for `kmax8`, K=8 is no worse than K=4.

The `k4` run is expected to degrade at K=8 (AUDIT A3).

## Caveats

- Offline MSE is not task success. Gate 1 is defined on LIBERO rollouts, which this repo can't run yet.
- Flow-policy chunk MSE rewards predicting the mean. A lower MSE can come from a less diverse policy rather than a better one.
- Only seed 0 so far. Gate 1 needs at least 3 seeds before any claim (AUDIT).
- Gate 2 can't be judged here: R2's unique parameter count is 2.6× R0's (AUDIT A2, still open).

## Reproduce

```bash
scripts/exp1.sh cache      # about 15 min on one GPU, about 13 GB on disk
scripts/exp1.sh train      # STEPS, BATCH, SEEDS overridable via env
scripts/exp1.sh summary
```

## Results (first pass, seed 0, stopped early)

Trained at batch 128, lr 1e-4. The run list was cut to R0 and R1 `kmax8`, because batch 256 ran out of memory next to the other tenants on the shared GPU. R0 ran all 10k steps. R1 was stopped by hand at about step 5k and has no checkpoint; its evals are in `log.jsonl`.

Held-out chunk MSE (10 ODE steps):

| step | R0 | R1 K=1 | K=2 | K=4 | K=8 |
|---|---|---|---|---|---|
| 1k | 0.246 | 0.249 | 0.244 | 0.245 | 0.247 |
| 2k | 0.178 | 0.203 | 0.207 | 0.208 | 0.209 |
| 3k | 0.155 | 0.170 | 0.167 | 0.168 | 0.170 |
| 4k | 0.149 | 0.161 | 0.157 | 0.157 | 0.158 |
| 5k | 0.137 | 0.142 | 0.141 | 0.142 | 0.143 |
| 10k (final) | 0.118 | — | — | — | — |

- R1 learns more slowly than R0 but closes the gap: 14% behind at 2k, 2.5% at 5k.
- **No depth effect.** K=1 to K=8 stay within about 2% at every eval, and the best K changes from one eval to the next.
- **The metric is biased, which blocks the compute-matched comparison.** R0's chunk MSE is 0.083 with 1 ODE step and 0.118 with 10. One Euler step from noise lands near the conditional *mean* action, which squared error rewards. More steps draw a specific sample. So chunk MSE favours less sampling compute and can't rank heads at equal compute.

**Next:** replace the eval metric before rerunning R1. Candidates are MSE of the mean of N samples, best-of-N MSE, or (best) LIBERO rollout success. Then rerun R1 `kmax8` to 10k steps with a saved checkpoint, and add seeds.
