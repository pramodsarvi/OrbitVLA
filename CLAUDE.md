# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state and commands

`plan.md` is the experiment spec. `AUDIT.md` records where the code departs from the plan and why (IDs A1–A8 are referenced in code comments). Read both before changing the design.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]' numpy
.venv/bin/python -m pytest -q                                     # all tests
.venv/bin/python -m pytest -q tests/test_heads.py -k adaptive     # single test
# smoke-train a run on synthetic data (R0|R1|R2|R3)
.venv/bin/python -m orbitvla.train --run R2 --steps 400 --batch-size 32 --d-model 128 --ctx-dim 256
```

Cache backbone features (needs `pip install -e '.[cache]'` and a GPU). This writes shards plus `manifest.json` and `stats.json`; `train.py` takes its dims from the manifest:
```bash
.venv/bin/python -m orbitvla.cache_features --repo-id <lerobot repo> --out cache/<name> --frame-stride 2 --max-frames 20000
```
The trainer writes `runs/<RUN>_s<seed>/{config.json,log.jsonl,eval.json,head.pt}`. `--data <dir>` takes cached-feature shards; their format is documented in `orbitvla/data.py`.

Code structure:
- All heads share one rectified-flow objective (`orbitvla/losses.py`). The head architecture is the only thing that varies across runs.
- `LoopedHead` (`orbitvla/heads.py`) applies the coda after every loop, so `HeadOutput.v_loops` carries one velocity estimate per loop. Deep supervision, self-distillation and the gate all depend on this.
- The VLM backbone is not in this repo. Heads consume cached, frozen backbone features (AUDIT A4).
- One trainer covers every run and every K: `--run R0..R3` selects the preset; eval sweeps K = 1, 2, 4, 8 (plus adaptive for R3).
- Cached features take about 1 MiB per sample. `CachedFeatureDataset` keeps shards memory-mapped, so never copy the whole dataset into RAM.

## What the project is

OrbitVLA is a controlled experiment on a weight-tied, recurrent ("looped") action head for a Vision-Language-Action model. The head sits on a frozen or LoRA-tuned 2B–3B VLM backbone: Qwen3-VL-2B, SmolVLM2-2.2B or PaliGemma 2 3B. It combines two designs:
- RD-VLA's Prelude–Core–Coda structure.
- LoopVLA's learned "sufficiency gate" for early exit.

The question is whether variable loop depth (`K = 1 → 8`) beats a parameter-matched untied baseline on contact-rich manipulation.

## Architecture and design constraints (from plan.md)

**Four ablation runs.** The VLM backbone, dataset and action chunk (`n = 50`) are held constant across all four, so only the action head varies:
- R0: untied 4-layer flow-matching expert, 10 ODE steps. This is the control.
- R1: Prelude (1L) + shared dense Core (2L) + Coda (1L), looped `K = 4` in training.
- R2: same as R1, but the Core is a sparse MoE (8 experts, top-2).
- R3: R2 plus the sufficiency gate, distilled from a π0.5 (OpenPI) or GR00T N1.7 teacher.

**Three phases.**
1. Pretrain R0–R2 on a LeRobot / DROID / Open X-Embodiment subset. Use full BPTT across `K = 4` loops and loop-wise deep supervision (MSE + cosine velocity loss at every loop step).
2. Distill R3: cache teacher action chunks offline, then train on ground-truth error plus KL/L2 against the teacher, plus self-distillation from loop 4 into loop 2.
3. Fine-tune on Isaac Lab, LIBERO-Plus or RoboTwin 2.0, and train the early-exit sufficiency head.

**Implementation requirements the plan calls out.**
- Cache VLM features in `bfloat16` while iterating on the action head.
- Add a learned loop-step embedding so `K = 8` extrapolates beyond the `K = 4` training depth.
- Inject the Prelude's static VLM and proprioception conditioning at every loop iteration, to prevent representation collapse across loops.
- Weight later loops more heavily in the deep-supervision loss, so late loops don't get ignored.
- Add an auxiliary load-balancing loss across experts within each loop step, to prevent router collapse in the MoE.
- Training defaults: AdamW, lr `1e-4`, bf16, cosine decay, grad clip `1.0`, LoRA `r = 16`. Compute is 2–4× H100 80GB, with `torch.compile()` and batch size 64–128.

**Go/No-Go gates**, evaluated with `vla-eval` on LIBERO, LIBERO-Plus and RoboTwin 2.0:
1. On the same R2/R3 checkpoint, `K = 4` must beat `K = 1` by at least 5–10 points on long-horizon or precision tasks.
2. R2/R3 must match R0's success rate with at least 40% fewer unique action-head parameters.
3. With the gate on, R3 inference must be fast enough for 15–30 Hz chunked control.
