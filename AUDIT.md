# Audit of plan.md

These are the issues found while turning `plan.md` into code. Each one either changes the design or needs a decision before compute is spent. The code tags each fix with its ID (A1, A2, …).

## Blocking issues: the plan contradicts itself

**A1 · R0 is not compute-matched or objective-matched with R1–R3.**
- R0 runs 4 layers × 10 ODE steps, which is 40 layer evaluations per chunk.
- R1 at K=4 runs 1 prelude + (2 core + 1 coda) × 4 = 13 layers *per ODE step*. If it also integrates over 10 steps, that's about 130 layer evaluations.
- The plan never says whether the looped heads are flow-matching heads. Its deep-supervision loss ("MSE + cosine velocity") suggests they are.
- **Decision taken:** all four heads use the same rectified-flow objective and the same ODE step count, so the head architecture is the only thing that varies. Every result table must still report layer evaluations per chunk next to success rate. Otherwise "K=8 wins" can't be told apart from "more compute wins".
- Open option: a "1 ODE step, loops do the refinement" variant of R1–R3 is the more interesting latency story. It's a one-line config change (`ode_steps=1`) worth adding as R1b.

**A2 · Gate 2 (≥40% fewer unique parameters) can't be passed by the runs as specified.**
- R1 has Prelude 1 + Core 2 + Coda 1 = **4 unique layers, the same as R0**. The table's "2 unique layers" only counts the core.
- R2/R3 replace the core FFNs with 8 experts. That **increases** unique parameters about 2.5× (measured at d=128: R0 1.14M, R1 1.21M, R2 3.06M unique / 1.48M active).
- **Fix options:**
  - (a) Re-state gate 2 in terms of *active* parameters per token. `param_report()` prints both counts.
  - (b) Shrink R1–R3 to `n_core=1` with no separate coda.
  - (c) Compare against a bigger R0 (8 layers).
- Pick one before launching runs. Option (a) is honest only if it's also stated in the write-up.

**A3 · A learned loop-step embedding won't extrapolate to K=8 if training only ever uses K=4.**
- Lookup-table rows for k = 5–8 are never trained.
- **Fix in code:** a sinusoidal loop index feeding an MLP, plus `--train-loops-max N` to sample K ~ U[1, N] per step, as in recurrent-depth LMs.
- The smoke runs already show the failure: K=8 is *worse* than K=4 when training uses a fixed K=4.

**A4 · Caching VLM features conflicts with LoRA-tuning the backbone.**
- §3 caches backbone features in bf16. §2 and §3 also LoRA-tune the backbone in every phase. Once LoRA updates the backbone, the cached features are stale.
- **Decision taken:** Phase 1 and the whole R0–R3 ablation use a **frozen** backbone with cached features. That's also the cleaner control.
- LoRA moves to Phase 3 only, with features computed live (needs a separate, slower trainer that isn't written yet).

**A5 · "KL divergence against teacher chunks" doesn't fit cached chunks.**
- π0.5 and GR00T are flow/diffusion policies. A cached chunk is one sample, not a distribution.
- **Implemented:** L2 between the student's implied clean action `x_t + (1−t)·v` and the teacher chunk.
- If distributional matching matters, cache several teacher samples per observation.

## Training-stability issues found by running the code

**A6 · The cosine velocity loss blows up at initialization.**
- Its gradient scales with 1/‖v‖, and a zero-init readout gives v = 0. The measured step-0 gradient norm was **4.9e5**. Gradient clipping hid this, but it would have masked real instabilities.
- **Fixed:** the prediction norm is floored at 0.25·‖target‖. Step-0 gradient norm is now 0.3.

**A7 · Deep supervision and self-distillation pull in different directions.** Loop 2 is trained toward the ground truth (deep supervision) and toward loop 4's output (self-distillation) at once. Early in training, loop 4 is worse than the ground truth, so the self-distillation weight should be ramped up from 0 after warmup. It is currently a constant 0.5. **TODO.**

**A8 · The sufficiency gate needs labels, and the plan doesn't define them.**
- **Implemented:** loop k counts as "sufficient" when `‖v_k − v_K‖ / ‖v_K‖ < gate_tol` (0.05). The gate reads a *detached* state, so it can't push the trunk toward stopping early.
- Its threshold (0.5) needs calibrating against gate 3's latency target, not just against accuracy.

## Things that need decisions or data

- **Multi-embodiment action spaces:**
  - Actions are zero-padded to `action_dim=32`, with a per-sample `action_mask` applied in every loss.
  - Per-embodiment normalization statistics (quantile-based, as in π0) still need to be computed in the caching script.
  - π0.5 can only serve as a teacher on embodiments it supports. Check how much of the R3 data the teacher actually covers.
- **Gate 1 (K=4 beats K=1 by 5–10 points) needs a single fixed threshold and statistics:**
  - at least 3 seeds;
  - at least 50 rollouts per task;
  - a confidence interval reported with the result.
  
  As written, "5–10 pp" lets the bar be chosen after the results are in.
- **Compute sizing:** with cached features and a head of about 20–50M parameters, 2–4 H100s is far more than the ablation needs; a single GPU will likely be enough. The expensive parts are teacher caching (π0.5 inference over the corpus) and the Phase-3 LoRA run.
- **Citations:** I couldn't verify several of the sources: the arXiv IDs 2602.07845, 2605.09948 and 2611.36219, the Preprints survey, and the `vla-eval` package. The Qwen3-VL link points to a blog, not a model card. Check each one before citing results against them.

## What's built (`orbitvla/`)

| File | Contents |
| --- | --- |
| `config.py` | `preset("R0".."R3")`. Shared defaults hold the plan's constants. |
| `blocks.py` | Action block: self-attention + cross-attention to VLM features + dense or top-2 MoE FFN with a per-call balance loss. |
| `heads.py` | `FlowExpert` (R0). `LoopedHead` (R1–R3): prelude, injection of `[norm(h); e]` plus a loop embedding at every loop, shared core, coda after each loop, optional gate with per-sample early exit. `param_report()`. |
| `losses.py` | Flow loss, deep supervision weighted by k^γ, MoE balance, teacher L2, loop 4→2 self-distillation, gate BCE. |
| `data.py` | Cached-feature shard format (documented in the file) and a learnable synthetic dataset. |
| `train.py` | Single-GPU trainer: bf16, AdamW, warmup + cosine schedule, gradient clip 1.0, offline depth-sweep eval. |

**Not built yet:**
- the feature-caching script (backbone → shards);
- teacher caching;
- DDP;
- the Phase-3 LoRA trainer;
- the sim rollout harness (LIBERO / RoboTwin).

Recommended next step: the feature-caching script on a small LIBERO subset with a frozen Qwen3-VL-2B, then R0 vs R1 on real features with `--train-loops-max 8`.
