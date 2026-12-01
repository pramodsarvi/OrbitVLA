"""Action heads.

All four runs use the same rectified-flow objective, so the *only* variable is
the network that predicts velocity (AUDIT.md A1):

    x_t = (1 - t) * noise + t * action,   target v = action - noise,  t in [0, 1]
    sampling: Euler from t=0 (noise) to t=1 over `ode_steps` steps.

R0  FlowExpert : 4 untied ActionBlocks.
R1  LoopedHead : Prelude -> [inject(e) + loop_emb(k) -> shared Core] x K -> Coda
R2  LoopedHead with MoE core.
R3  R2 + sufficiency gate (early exit at inference).

The Coda is applied after every loop so each loop yields a velocity estimate:
that is what loop-wise deep supervision and the gate need.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .blocks import ActionBlock, sinusoidal
from .config import DataConfig, HeadConfig


@dataclass
class HeadOutput:
    v: torch.Tensor  # (B, n, A) final velocity
    v_loops: list[torch.Tensor] = field(default_factory=list)  # per-loop velocity (looped heads)
    gate_logits: list[torch.Tensor] = field(default_factory=list)  # per-loop (B,)
    balance: torch.Tensor | None = None  # mean MoE balance loss over all MoE calls
    loops_used: torch.Tensor | None = None  # (B,) loops actually run (adaptive)


class _Embed(nn.Module):
    """Noisy chunk + flow time + proprio -> tokens; VLM ctx -> d_model."""

    def __init__(self, h: HeadConfig, data: DataConfig):
        super().__init__()
        d = h.d_model
        self.act_in = nn.Linear(data.action_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, data.chunk_len + 1, d))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.proprio = nn.Linear(data.proprio_dim, d)
        self.ctx = nn.Linear(data.ctx_dim, d)
        nn.init.normal_(self.pos, std=0.02)
        self.d = d

    def forward(self, x_t, t, proprio, ctx):
        tok = torch.cat([self.proprio(proprio)[:, None], self.act_in(x_t)], dim=1)
        tok = tok + self.pos + self.time(sinusoidal(t * 1000, self.d))[:, None]
        return tok, self.ctx(ctx)


class _Readout(nn.Module):
    def __init__(self, d: int, action_dim: int):
        super().__init__()
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, action_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h):
        return self.out(self.norm(h[:, 1:]))  # drop proprio token


class ActionHead(nn.Module):
    def forward(self, x_t, t, ctx, proprio, ctx_pad_mask=None, loops: int | None = None) -> HeadOutput:
        raise NotImplementedError

    @torch.no_grad()
    def sample(self, ctx, proprio, chunk_len: int, action_dim: int, ode_steps: int = 10,
               ctx_pad_mask=None, loops: int | None = None, gate_threshold: float | None = None):
        """Euler integration from noise. Returns (actions, mean loops used per ODE step)."""
        B = ctx.shape[0]
        x = torch.randn(B, chunk_len, action_dim, device=ctx.device, dtype=ctx.dtype)
        dt = 1.0 / ode_steps
        used = []
        for i in range(ode_steps):
            t = torch.full((B,), i * dt, device=ctx.device)
            out = self(x, t, ctx, proprio, ctx_pad_mask, loops=loops, gate_threshold=gate_threshold)
            x = x + dt * out.v
            if out.loops_used is not None:
                used.append(out.loops_used.float())
        return x, (torch.stack(used).mean(0) if used else None)


class FlowExpert(ActionHead):
    """R0: untied stack."""

    def __init__(self, h: HeadConfig, data: DataConfig):
        super().__init__()
        self.embed = _Embed(h, data)
        self.blocks = nn.ModuleList(ActionBlock(h.d_model, h.n_heads, h.ffn_mult, h.dropout) for _ in range(h.n_layers))
        self.readout = _Readout(h.d_model, data.action_dim)

    def forward(self, x_t, t, ctx, proprio, ctx_pad_mask=None, loops=None, gate_threshold=None):
        h, c = self.embed(x_t, t, proprio, ctx)
        for blk in self.blocks:
            h, _ = blk(h, c, ctx_pad_mask)
        return HeadOutput(v=self.readout(h))


class LoopedHead(ActionHead):
    """R1-R3: Prelude / weight-tied Core / Coda with persistent input injection."""

    def __init__(self, h: HeadConfig, data: DataConfig):
        super().__init__()
        d = h.d_model
        self.cfg = h
        self.embed = _Embed(h, data)
        mk = lambda moe: ActionBlock(d, h.n_heads, h.ffn_mult, h.dropout, moe, h.n_experts, h.top_k)  # noqa: E731
        self.prelude = nn.ModuleList(mk(False) for _ in range(h.n_prelude))
        self.core = nn.ModuleList(mk(h.moe) for _ in range(h.n_core))
        self.coda = nn.ModuleList(mk(False) for _ in range(h.n_coda))
        self.readout = _Readout(d, data.action_dim)
        # Input injection: h_in = W [norm(h); e] + loop_emb(k). Sinusoidal loop
        # embedding (+ small MLP) so k > train depth is not an untrained table row.
        self.state_norm = nn.LayerNorm(d)
        self.inject = nn.Linear(2 * d, d)
        self.loop_emb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 4), nn.SiLU(), nn.Linear(d // 4, 1)) if h.gate else None

    def _coda(self, h, c, mask):
        for blk in self.coda:
            h, _ = blk(h, c, mask)
        return self.readout(h)

    def forward(self, x_t, t, ctx, proprio, ctx_pad_mask=None, loops: int | None = None,
                gate_threshold: float | None = None):
        K = loops or self.cfg.train_loops
        if K > self.cfg.max_loops:
            raise ValueError(f"loops={K} exceeds max_loops={self.cfg.max_loops}")
        B = x_t.shape[0]
        e, c = self.embed(x_t, t, proprio, ctx)
        for blk in self.prelude:
            e, _ = blk(e, c, ctx_pad_mask)

        h = e
        v_loops, gate_logits, balances = [], [], []
        adaptive = gate_threshold is not None and self.gate is not None and not self.training
        done = torch.zeros(B, dtype=torch.bool, device=x_t.device)
        loops_used = torch.full((B,), K, device=x_t.device)
        v_final = None

        for k in range(K):
            k_emb = self.loop_emb(sinusoidal(torch.full((B,), float(k), device=x_t.device), e.shape[-1]))
            h = self.inject(torch.cat([self.state_norm(h), e], dim=-1)) + k_emb[:, None]
            for blk in self.core:
                h, aux = blk(h, c, ctx_pad_mask)
                balances.append(aux)
            v_k = self._coda(h, c, ctx_pad_mask)
            v_loops.append(v_k)
            if self.gate is not None:
                # Gate reads a detached state: it learns to *judge* sufficiency
                # without pushing the trunk to look sufficient early.
                gate_logits.append(self.gate(h.detach().mean(1)).squeeze(-1))
            if adaptive:
                v_final = v_k if v_final is None else torch.where(done[:, None, None], v_final, v_k)
                exit_now = (~done) & (gate_logits[-1].sigmoid() > gate_threshold)
                loops_used = torch.where(exit_now, torch.full_like(loops_used, k + 1), loops_used)
                done |= exit_now
                if bool(done.all()):
                    break

        balance = torch.stack(balances).mean() if self.cfg.moe else None
        return HeadOutput(v=v_final if adaptive else v_loops[-1], v_loops=v_loops, gate_logits=gate_logits,
                          balance=balance, loops_used=loops_used)


def build_head(h: HeadConfig, data: DataConfig) -> ActionHead:
    return FlowExpert(h, data) if h.kind == "flow_expert" else LoopedHead(h, data)


def param_report(head: nn.Module, h: HeadConfig) -> dict[str, int]:
    """Unique params vs. params *active* per token (MoE runs only top_k experts).

    Gate 2 in plan.md compares unique params, which an 8-expert MoE inflates;
    report both (AUDIT.md A2).
    """
    total = sum(p.numel() for p in head.parameters())
    inactive = 0
    if h.moe:
        for m in head.modules():
            if hasattr(m, "experts"):
                per = sum(p.numel() for p in m.experts[0].parameters())
                inactive += per * (h.n_experts - h.top_k)
    return {"unique": total, "active_per_token": total - inactive}
