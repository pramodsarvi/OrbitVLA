"""Training objective for all runs (rectified flow + the extras plan.md lists)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import LossConfig
from .heads import HeadOutput


def flow_targets(actions: torch.Tensor, t: torch.Tensor | None = None):
    """Returns (x_t, t, v_target). Here t=0 is noise and t=1 is clean, so t = 1 - Beta(1.5, 1)
    skews toward the noisy end (π0 recipe, which samples Beta on the flipped time)."""
    B = actions.shape[0]
    if t is None:
        t = (1 - torch.distributions.Beta(1.5, 1.0).sample((B,)).to(actions.device)) * 0.999
    noise = torch.randn_like(actions)
    tt = t[:, None, None].to(actions.dtype)
    return (1 - tt) * noise + tt * actions, t, actions - noise


def velocity_loss(v, target, mask, cos_weight: float):
    """Masked MSE + (1 - cosine) over the flattened chunk. mask: (B, A) valid action dims."""
    m = mask[:, None, :].to(v.dtype).expand_as(v)
    mse = ((v - target).pow(2) * m).sum() / m.sum().clamp_min(1)
    if cos_weight == 0:
        return mse
    # Cosine has a 1/||v|| gradient, which explodes at init (zero readout) and
    # whenever the prediction is near zero. Floor the prediction norm at a
    # fraction of the target norm so the term is bounded (AUDIT.md A6).
    pv, pt = (v * m).flatten(1), (target * m).flatten(1)
    tn = pt.norm(dim=-1).clamp_min(1e-6)
    vn = torch.maximum(pv.norm(dim=-1), 0.25 * tn.detach())
    cos = (pv * pt).sum(-1) / (vn * tn)
    return mse + cos_weight * (1 - cos).mean()


def deep_sup_weights(K: int, gamma: float, device) -> torch.Tensor:
    w = torch.arange(1, K + 1, device=device, dtype=torch.float32) ** gamma
    return w / w.sum()


def compute_loss(out: HeadOutput, batch: dict, x_t, t, v_target, cfg: LossConfig) -> tuple[torch.Tensor, dict]:
    mask = batch["action_mask"]
    logs: dict[str, float] = {}

    if out.v_loops:
        K = len(out.v_loops)
        w = deep_sup_weights(K, cfg.deep_sup_gamma, v_target.device)
        per_loop = torch.stack([velocity_loss(v, v_target, mask, cfg.cos_weight) for v in out.v_loops])
        loss = (w * per_loop).sum()
        for k, l in enumerate(per_loop.detach()):
            logs[f"loss/loop{k + 1}"] = l.item()
    else:
        loss = velocity_loss(out.v, v_target, mask, cfg.cos_weight)
    logs["loss/flow"] = loss.item()

    if out.balance is not None and cfg.moe_balance_weight:
        loss = loss + cfg.moe_balance_weight * out.balance
        logs["loss/moe_balance"] = out.balance.item()

    if cfg.teacher_weight and "teacher_actions" in batch:
        # Teacher gives a deterministic chunk, so this is L2 on the implied clean
        # action, not KL (AUDIT.md A5). x1_hat = x_t + (1 - t) * v.
        x1_hat = x_t + (1 - t)[:, None, None] * out.v
        m = mask[:, None, :].to(x1_hat.dtype).expand_as(x1_hat)
        td = ((x1_hat - batch["teacher_actions"]).pow(2) * m).sum() / m.sum().clamp_min(1)
        loss = loss + cfg.teacher_weight * td
        logs["loss/teacher"] = td.item()

    K = len(out.v_loops)
    if cfg.self_distill_weight and K >= cfg.self_distill_from:
        src = out.v_loops[cfg.self_distill_from - 1].detach()
        sd = velocity_loss(out.v_loops[cfg.self_distill_to - 1], src, mask, 0.0)
        loss = loss + cfg.self_distill_weight * sd
        logs["loss/self_distill"] = sd.item()

    if cfg.gate_weight and out.gate_logits:
        # Label: loop k is sufficient if its velocity is within tol of the final loop's.
        final = out.v_loops[-1].detach()
        denom = final.flatten(1).norm(dim=-1).clamp_min(1e-6)
        labels = torch.stack([((v.detach() - final).flatten(1).norm(dim=-1) / denom) < cfg.gate_tol
                              for v in out.v_loops], dim=1).float()
        logits = torch.stack(out.gate_logits, dim=1)
        gl = F.binary_cross_entropy_with_logits(logits.float(), labels)
        loss = loss + cfg.gate_weight * gl
        logs["loss/gate"] = gl.item()
        logs["gate/frac_sufficient"] = labels[:, :-1].mean().item() if K > 1 else 1.0

    logs["loss/total"] = loss.item()
    return loss, logs
