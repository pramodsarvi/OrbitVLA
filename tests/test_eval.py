import json

import torch

from orbitvla.config import config_from_dict, preset
from orbitvla.train import chunk_metrics, main as train_main
from dataclasses import asdict


def _bimodal(B, N, T=10, D=4, seed=0):
    """Truth is +1 or -1 with equal probability: the mean (0) is never a real action."""
    g = torch.Generator().manual_seed(seed)
    y = torch.where(torch.rand(B, 1, 1, generator=g) < 0.5, 1.0, -1.0).expand(B, T, D).clone()
    sign = torch.where(torch.rand(B, N, 1, 1, generator=g) < 0.5, 1.0, -1.0)
    good = sign.expand(B, N, T, D) + 0.05 * torch.randn(B, N, T, D, generator=g)
    collapsed = 0.05 * torch.randn(B, N, T, D, generator=g)
    mask = torch.ones(B, D, dtype=torch.bool)
    return y, good, collapsed, mask


def test_energy_score_does_not_reward_mean_collapse():
    y, good, collapsed, mask = _bimodal(512, 8)
    mg, mc = chunk_metrics(good, y, mask), chunk_metrics(collapsed, y, mask)
    # Single-sample MSE prefers the collapsed sampler (the bias seen in exp1)...
    assert mc["chunk_mse"].mean() < mg["chunk_mse"].mean()
    # ...the proper score and best-of-N prefer the sampler that matches the distribution.
    assert mg["energy"].mean() < mc["energy"].mean()
    assert mg["best_mse"].mean() < mc["best_mse"].mean()


def test_chunk_metrics_respect_action_mask():
    y, good, _, mask = _bimodal(16, 4)
    noisy = good.clone()
    noisy[..., -1] += 100.0  # garbage in a padded dim
    mask[:, -1] = False
    a, b = chunk_metrics(good, y, mask), chunk_metrics(noisy, y, mask)
    for k in a:
        assert torch.allclose(a[k], b[k])


def test_config_roundtrip():
    cfg = preset("R3")
    assert config_from_dict(json.loads(json.dumps(asdict(cfg)))) == cfg


def test_checkpoint_and_eval_only(tmp_path):
    out = tmp_path / "runs"
    train_main(["--run", "R1", "--steps", "6", "--batch-size", "8", "--d-model", "64", "--ctx-dim", "32",
                "--out", str(out), "--ckpt-every", "3", "--eval-ode-steps", "1,2", "--eval-batches", "1",
                "--eval-samples", "2", "--final-eval-samples", "3", "--num-workers", "0"])
    run = out / "R1_s0"
    assert (run / "head.pt").exists() and not (run / "ckpt.pt").exists()
    first = json.loads((run / "eval.json").read_text())
    assert {"chunk_mse", "mean_mse", "best_mse", "energy"} <= set(first["depth_sweep"]["K=4"])
    (run / "eval.json").unlink()
    train_main(["--eval-only", str(run), "--eval-ode-steps", "1,2", "--eval-batches", "1", "--final-eval-samples", "3"])
    again = json.loads((run / "eval.json").read_text())
    assert again["depth_sweep"] == first["depth_sweep"]  # deterministic: same val set and noise
