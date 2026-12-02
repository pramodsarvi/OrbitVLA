"""Run configs for the R0-R3 ablation. One dataclass, four presets.

Everything that plan.md says must be held constant (chunk length, action dim,
context dim, width, optimizer) lives in shared defaults; presets only change
the action-head fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

HeadKind = Literal["flow_expert", "looped"]


@dataclass
class HeadConfig:
    kind: HeadKind = "flow_expert"
    d_model: int = 512
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0
    # R0
    n_layers: int = 4
    # Looped heads (R1-R3)
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    train_loops: int = 4
    # If >0, sample K ~ U[1, train_loops_max] per step instead of a fixed K.
    # A loop-step signal that has never seen k>4 cannot be trusted at K=8 (see AUDIT.md A3).
    train_loops_max: int = 0
    max_loops: int = 16  # hard cap at eval
    # MoE (R2/R3)
    moe: bool = False
    n_experts: int = 8
    top_k: int = 2
    # Sufficiency gate (R3)
    gate: bool = False


@dataclass
class LossConfig:
    cos_weight: float = 0.1  # cosine velocity term added to MSE
    deep_sup_gamma: float = 1.0  # w_k ∝ k**gamma: later loops weigh more
    moe_balance_weight: float = 0.01
    teacher_weight: float = 0.0  # R3 only
    self_distill_weight: float = 0.0  # loop `self_distill_to` -> loop `self_distill_from`
    self_distill_from: int = 4
    self_distill_to: int = 2
    gate_weight: float = 0.0
    gate_tol: float = 0.05  # loop k counts as "sufficient" if rel. diff to final < tol


@dataclass
class OptimConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 1000
    total_steps: int = 100_000
    grad_clip: float = 1.0
    batch_size: int = 64


@dataclass
class DataConfig:
    chunk_len: int = 50  # n = 50, fixed across runs
    action_dim: int = 32  # padded multi-embodiment action dim (mask the unused dims)
    proprio_dim: int = 32
    ctx_dim: int = 2048  # VLM hidden size (Qwen3-VL-2B = 2048; PaliGemma2-3B = 2304)
    ctx_len: int = 256
    # Train/eval on a subset of a cached dataset: task_index ranges, e.g. "20-29" (LIBERO-Object)
    # or "0-9,30-39". Empty = all tasks. Stored in config.json so --eval-only rebuilds the same split.
    tasks: str = ""
    val_frac: float = 0.05


@dataclass
class RunConfig:
    name: str = "R0"
    head: HeadConfig = field(default_factory=HeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ode_steps: int = 10
    seed: int = 0


def preset(name: str) -> RunConfig:
    base = RunConfig(name=name)
    if name == "R0":
        return base
    looped = replace(base.head, kind="looped")
    if name == "R1":
        return replace(base, head=looped)
    moe = replace(looped, moe=True)
    if name == "R2":
        return replace(base, head=moe)
    if name == "R3":
        return replace(
            base,
            head=replace(moe, gate=True),
            loss=replace(base.loss, teacher_weight=1.0, self_distill_weight=0.5, gate_weight=0.1),
        )
    raise ValueError(f"unknown preset {name!r}; expected R0-R3")


def parse_tasks(spec: str) -> set[int]:
    """'0-9,30-39' -> {0..9, 30..39}; '' -> empty set (meaning all tasks)."""
    out: set[int] = set()
    for part in filter(None, (x.strip() for x in spec.split(","))):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def config_from_dict(d: dict) -> RunConfig:
    """Inverse of dataclasses.asdict(RunConfig), e.g. for the config stored in head.pt."""
    d = dict(d)
    optim = dict(d.pop("optim"))
    optim["betas"] = tuple(optim["betas"])
    return RunConfig(head=HeadConfig(**d.pop("head")), loss=LossConfig(**d.pop("loss")),
                     optim=OptimConfig(**optim), data=DataConfig(**d.pop("data")), **d)
