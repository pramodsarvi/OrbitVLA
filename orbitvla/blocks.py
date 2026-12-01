"""Shared building blocks: action-token transformer block (self-attn over the
chunk, cross-attn into cached VLM features) with a dense or sparse-MoE FFN."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal(x: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """x: (B,) float -> (B, dim). Used for flow time t and loop index k."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    args = x.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class DenseFFN(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d * mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * mult, d))

    def forward(self, x):
        return self.net(x), x.new_zeros(())


class MoEFFN(nn.Module):
    """Token-choice top-k MoE with a Switch-style load-balancing loss.

    The aux loss is returned per call, so when the core is unrolled K times the
    trainer gets one balance term per loop step (plan.md failure mode 3).
    Loop-over-experts dispatch: simple and correct; swap for a grouped-GEMM
    kernel once profiling says the head matters.
    """

    def __init__(self, d: int, mult: int, dropout: float, n_experts: int, top_k: int):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(DenseFFN(d, mult, dropout) for _ in range(n_experts))

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = self.router(flat).float()
        probs = logits.softmax(-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)
        top_p = top_p / top_p.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            tok, slot = (top_i == e).nonzero(as_tuple=True)
            if tok.numel():
                y, _ = expert(flat[tok])
                out.index_add_(0, tok, (y * top_p[tok, slot, None]).to(out.dtype))
        # fraction of routed assignments per expert × mean router prob per expert
        frac = F.one_hot(top_i, self.n_experts).float().sum((0, 1)) / (flat.shape[0] * self.top_k)
        balance = self.n_experts * (frac * probs.mean(0)).sum()
        return out.reshape(shape), balance


class ActionBlock(nn.Module):
    """Pre-norm block: self-attn over action tokens, cross-attn to VLM ctx, FFN."""

    def __init__(self, d: int, n_heads: int, ffn_mult: int, dropout: float, moe: bool = False,
                 n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ffn = MoEFFN(d, ffn_mult, dropout, n_experts, top_k) if moe else DenseFFN(d, ffn_mult, dropout)

    def forward(self, h, ctx, ctx_pad_mask=None):
        q = self.n1(h)
        h = h + self.self_attn(q, q, q, need_weights=False)[0]
        h = h + self.cross_attn(self.n2(h), ctx, ctx, key_padding_mask=ctx_pad_mask, need_weights=False)[0]
        y, aux = self.ffn(self.n3(h))
        return h + y, aux
