from dataclasses import replace

import pytest
import torch

from orbitvla.config import preset
from orbitvla.data import SyntheticDataset
from orbitvla.heads import build_head, param_report
from orbitvla.losses import compute_loss, deep_sup_weights, flow_targets


def small(name):
    cfg = preset(name)
    return replace(cfg, head=replace(cfg.head, d_model=64, n_heads=4),
                   data=replace(cfg.data, ctx_dim=48, chunk_len=10, action_dim=6, proprio_dim=5, ctx_len=8))


def batch_for(cfg, B=4, teacher=False):
    ds = SyntheticDataset(cfg.data, n=B, teacher=teacher, valid_dims=4)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


@pytest.mark.parametrize("name", ["R0", "R1", "R2", "R3"])
def test_forward_backward(name):
    cfg = small(name)
    head = build_head(cfg.head, cfg.data)
    b = batch_for(cfg, teacher=name == "R3")
    x_t, t, v = flow_targets(b["actions"])
    out = head(x_t, t, b["ctx"], b["proprio"], b["ctx_pad_mask"])
    assert out.v.shape == b["actions"].shape
    if name != "R0":
        assert len(out.v_loops) == cfg.head.train_loops
    loss, logs = compute_loss(out, b, x_t, t, v, cfg.loss)
    loss.backward()
    assert torch.isfinite(loss)
    if name == "R2":
        assert "loss/moe_balance" in logs
    if name == "R3":
        assert {"loss/teacher", "loss/self_distill", "loss/gate"} <= logs.keys()
    # every trainable param except an untrained gate should receive gradient
    # (individual experts may legitimately get zero tokens in a 4-sample batch)
    no_grad = [n for n, p in head.named_parameters()
               if p.grad is None and "gate" not in n and ".experts." not in n]
    assert not no_grad, no_grad


def test_weight_tying_and_depth_extrapolation():
    cfg = small("R1")
    head = build_head(cfg.head, cfg.data)
    n_core = sum(p.numel() for p in head.core.parameters())
    b = batch_for(cfg)
    x_t, t, _ = flow_targets(b["actions"])
    before = sum(p.numel() for p in head.parameters())
    for K in (1, 2, 8):
        out = head(x_t, t, b["ctx"], b["proprio"], loops=K)
        assert len(out.v_loops) == K
    assert sum(p.numel() for p in head.parameters()) == before and n_core > 0


def test_loop_embedding_not_a_lookup_table():
    """k=7 must produce a distinct embedding even though training used K=4."""
    head = build_head(small("R1").head, small("R1").data)
    from orbitvla.blocks import sinusoidal
    e = head.loop_emb(sinusoidal(torch.tensor([3.0, 7.0]), 64))
    assert not torch.allclose(e[0], e[1])


def test_adaptive_exit_and_sampling():
    cfg = small("R3")
    head = build_head(cfg.head, cfg.data).eval()
    # force gate to always fire -> every sample exits after loop 1
    torch.nn.init.constant_(head.gate[-1].bias, 10.0)
    b = batch_for(cfg)
    a, used = head.sample(b["ctx"], b["proprio"], cfg.data.chunk_len, cfg.data.action_dim, ode_steps=3,
                          loops=8, gate_threshold=0.5)
    assert a.shape == b["actions"].shape
    assert torch.all(used == 1)


def test_moe_unique_vs_active_params():
    cfg = small("R2")
    rep = param_report(build_head(cfg.head, cfg.data), cfg.head)
    assert rep["active_per_token"] < rep["unique"]


def test_deep_sup_weights_increase():
    w = deep_sup_weights(4, 1.0, "cpu")
    assert torch.all(w[1:] > w[:-1]) and torch.isclose(w.sum(), torch.tensor(1.0))
