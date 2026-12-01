# Looped-Transformer VLA Experiment Plan

A controlled 3-phase protocol for pretraining, distilling, and benchmarking a weight-tied recurrent action head on top of a 2B–3B Vision-Language backbone using rental H100 GPUs.

> **Core Experiment Thesis:** Pair a **Qwen3-VL-2B** or **PaliGemma 2 (3B)** backbone with a weight-tied **Looped Sparse-MoE Action Head** (combining [RD-VLA](https://arxiv.org/html/2602.07845v1)'s Prelude–Core–Coda structure with [LoopVLA](https://arxiv.org/html/2605.09948v1)'s sufficiency gate). Pretrain on a multi-embodiment robotics corpus, optionally distill from [OpenPI (π0.5)](https://github.com/Physical-Intelligence/openpi) or [NVIDIA Isaac GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T), and test whether variable loop depth (`K = 1 → 8`) beats a parameter-matched untied baseline on contact-rich manipulation.

## 1. Ablation Matrix (4 Controlled Runs)

Hold the VLM backbone, dataset, and action chunk horizon (`n = 50`) constant across all four runs to isolate where looping and sparse routing actually pay off—testing the finding from the [Looped Language Models Survey](https://www.preprints.org/manuscript/202610.1404) that sparse Mixture-of-Experts (MoE) inside a loop scales better than dense weight-tied blocks.

| Run ID | Action Head Architecture | Unique Action-Head Layers | Train Depth | Eval Depth | Purpose in Ablation |
| ----- | ----- | ----- | ----- | ----- | ----- |
| **R0 · Baseline** | Untied 4-layer Flow-Matching Expert (10 ODE steps) | 4 layers | 4 layers | 4 × 10 steps (4 effective) | Reference control mirroring [SmolVLA](https://huggingface.co/blog/smolvla) / π0-style heads. |
| **R1 · Dense Loop** | Prelude (1L) + Shared Dense Core (2L) + Coda (1L) | 2 core layers | `K = 4` loops | `K = 1, 2, 4, 8` (up to 16 effective) | Tests pure weight-tying parameter efficiency vs. R0. |
| **R2 · Looped MoE** | Prelude (1L) + Shared Sparse-MoE Core (2L, 8E top-2) + Coda | 2 core layers (MoE) | `K = 4` loops | `K = 1, 2, 4, 8` (up to 16 effective) | Tests whether expert routing per loop breaks the dense capacity ceiling. |
| **R3 · Distilled MoE** | Same as R2 + Sufficiency Gate, distilled from π0.5 / GR00T | 2 core layers (MoE) | `K = 4` loops | Adaptive (`1–8`, 2–16 effective) | Tests whether teacher chunk + latent supervision unlocks frontier accuracy. |

## 2. Three-Phase Training & Distillation Pipeline

### Phase 1 · Broad Pretraining

* **Backbone:** Freeze or LoRA-tune (`r = 16`) a [Qwen3-VL-2B](https://aiindia.ai/best-open-source-vlms-2026/) or [SmolVLM2-2.2B](https://huggingface.co/blog/smolvlm2) / PaliGemma 2 (3B) backbone.
* **Data & Objective:** Pretrain R0–R2 on a curated [LeRobot](https://github.com/huggingface/lerobot) / DROID / Open X-Embodiment subset using full BPTT across `K = 4` loops and loop-wise deep supervision (MSE + cosine velocity loss at every loop step).

### Phase 2 · Teacher Distillation

* **Offline Teacher Caching:** Run [OpenPI (π0.5)](https://github.com/Physical-Intelligence/openpi) or [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) offline on your pretraining trajectories to cache target action chunks.
* **Student Alignment:** Train R3 to minimize both ground-truth action error and KL/L2 divergence against teacher chunks, plus cross-loop self-distillation from loop 4 into loop 2.

### Phase 3 · Adaptive Fine-Tuning

* **Target Benchmarks:** Fine-tune on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), LIBERO-Plus, or RoboTwin 2.0 demonstrations.
* **Early-Exit Gate:** Train a lightweight sufficiency head (following [LoopVLA](https://arxiv.org/html/2605.09948v1)) so easy free-space reaches exit at `K = 1–2` while contact-rich grasps unroll to `K = 4–8`.

## 3. Baseline Hyperparameters & Rental GPU Sizing

Keep VLM features cached in `bfloat16` during action-head iterations to maximize throughput.

| Parameter | Recommended Setting | Rationale |
| ----- | ----- | ----- |
| **Backbone** | `Qwen3-VL-2B` / `PaliGemma 2 3B` | Strong spatial grounding; use LoRA (`r = 16`) in Phases 1–3. |
| **Action Chunk** | `n = 50` steps | Matches [SmolVLA](https://arxiv.org/html/2506.01844v1) and π0 horizons for smooth trajectories. |
| **Loop Depth** | `K = 4` (train) · `1–8` (eval) | Add a learned loop-step embedding so `K = 8` extrapolates cleanly. |
| **Optimization** | `AdamW` · `lr = 1e-4` · `bf16` | Apply cosine decay and gradient clipping (`1.0`) to stabilize BPTT. |
| **Compute Budget** | `2×–4× H100 80GB` | Fits batch size 64–128 with full BPTT and `torch.compile()`. |

## 4. Three Failure Modes to Monitor

* **Representation collapse across loops:** If the recurrent core forgets the visual scene after loop 3, inject the Prelude's static VLM + proprioception conditioning at every loop iteration (the persistent Input Injection pattern from [RD-VLA](https://arxiv.org/html/2602.07845v1)).
* **No improvement from `K = 1` to `K = 4`:** If accuracy is flat across loop depths, the model is ignoring late loops. Enforce loop-wise deep supervision with higher loss weight on later loops so every iteration actively refines the action chunk.
* **Router collapse in Looped MoE:** Add an auxiliary load-balancing loss across experts within each loop step so the model does not route all tokens through the same 2 experts on every iteration.

## 5. Go / No-Go Evaluation Gates

Run automated rollouts via [vla-eval](https://pypi.org/project/vla-eval/) across LIBERO, LIBERO-Plus, and RoboTwin 2.0 before moving to physical robot hardware:

1. **Depth-scaling check:** On the same trained R2/R3 checkpoint, `K = 4` must outperform `K = 1` by at least 5–10 percentage points on long-horizon or precision tasks (confirming latent refinement is doing real work).
2. **Parameter-efficiency check:** R2/R3 must match or exceed R0's overall success rate with at least 40% fewer unique action-head parameters.
3. **Control-loop latency check:** With the adaptive sufficiency gate enabled in R3, average inference latency on your target deployment GPU must stay fast enough for at least 15–30 Hz chunked control.

## Sources

1. [Recurrent-Depth VLA: Implicit Test-Time Compute Scaling of Vision-Language-Action Models (arXiv:2602.07845)](https://arxiv.org/html/2602.07845v1)
2. [LoopVLA: Learning Sufficiency in Recurrent Refinement for Vision-Language-Action Models (arXiv:2605.09948)](https://arxiv.org/html/2605.09948v1)
3. [Looped-WAM: Efficient Robotic Manipulation via Looped World Action Modeling (arXiv:2611.36219)](https://arxiv.org/html/2611.36219)
4. [Looped Language Models: A Survey and Meta-Analysis of Recurrent Depth (Preprints 2026)](https://www.preprints.org/manuscript/202610.1404)
5. [SmolVLA: Efficient Vision-Language-Action Model Trained on Community Data (Hugging Face)](https://huggingface.co/blog/smolvla)
6. [SmolVLM2: Bringing Video Understanding to Every Device (Hugging Face)](https://huggingface.co/blog/smolvlm2)
7. [OpenPI: Physical Intelligence Open-Source VLA Models (GitHub)](https://github.com/Physical-Intelligence/openpi)
8. [NVIDIA Isaac GR00T N1.7 Foundation Model (GitHub)](https://github.com/NVIDIA/Isaac-GR00T)
9. [NVIDIA Isaac Lab Robot Learning Framework (GitHub)](https://github.com/isaac-sim/IsaacLab)
10. [vla-eval: Standardized VLA Evaluation Matrix (PyPI)](https://pypi.org/project/vla-eval/)
