import json

import torch

from orbitvla.cache_features import cache, normalize, quantile_stats
from orbitvla.data import CachedFeatureDataset
from orbitvla.train import main as train_main


class FakeEncoder:
    """Stands in for the VLM: variable-length outputs exercise padding/truncation."""
    name, hidden_size, layer = "fake", 24, -1

    def encode(self, images, texts):
        B = len(texts)
        lens = [5 + 3 * len(t) % 13 for t in texts]
        L = max(lens)
        attn = torch.zeros(B, L, dtype=torch.bool)
        for i, n in enumerate(lens):
            attn[i, :n] = True
        return torch.randn(B, L, self.hidden_size).to(torch.bfloat16), attn


def fake_samples(n, chunk_len=50, a_dim=7, s_dim=8):
    for i in range(n):
        yield {"images": [torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8)] * 2,
               "text": "pick up the block" * (1 + i % 3), "state": torch.randn(s_dim),
               "actions": torch.randn(chunk_len, a_dim)}


def test_cache_roundtrip_and_train(tmp_path):
    acts = torch.randn(1000, 7)
    stats = {"action": quantile_stats(acts), "state": quantile_stats(torch.randn(1000, 8))}
    out = tmp_path / "cache"
    m = cache(fake_samples(37), 37, stats, FakeEncoder(), out, chunk_len=50, ctx_len=16,
              batch_size=4, shard_size=10, source="fake")
    assert m["n_samples"] == 37 and m["n_shards"] == 4 and m["truncated"] > 0

    ds = CachedFeatureDataset(out)
    assert len(ds) == 37
    s = ds[23]
    assert s["ctx"].shape == (16, 24) and s["ctx"].dtype == torch.bfloat16
    assert s["actions"].shape == (50, 32) and s["action_mask"].sum() == 7
    assert torch.all(s["actions"][:, 7:] == 0)
    assert json.loads((out / "stats.json").read_text())["fake"]["action"]["q01"]

    train_main(["--run", "R1", "--data", str(out), "--steps", "4", "--batch-size", "4",
                "--d-model", "64", "--out", str(tmp_path / "runs")])
    assert (tmp_path / "runs" / "R1_s0" / "eval.json").exists()


def test_normalize_maps_quantiles_to_unit_range():
    x = torch.linspace(0, 10, 1001)[:, None]
    st = quantile_stats(x)
    y = normalize(x, st)
    assert abs(y[10].item() + 1) < 1e-3 and abs(y[990].item() - 1) < 1e-3


def test_episode_split_has_no_overlap():
    from orbitvla.data import episode_split
    eps = torch.arange(40).repeat_interleave(7)
    tr, va = episode_split(eps, val_frac=0.1)
    assert len(tr) + len(va) == len(eps) and len(va) == 4 * 7
    assert not set(eps[tr].tolist()) & set(eps[va].tolist())


def test_cache_stores_episode_ids(tmp_path):
    stats = {"action": quantile_stats(torch.randn(100, 7)), "state": quantile_stats(torch.randn(100, 8))}
    samples = [{**s, "episode_index": i // 3, "task_index": i // 9} for i, s in enumerate(fake_samples(12))]
    cache(iter(samples), 12, stats, FakeEncoder(), tmp_path, chunk_len=50, ctx_len=16,
          batch_size=4, shard_size=5, source="fake")
    ds = CachedFeatureDataset(tmp_path)
    assert ds.column("episode_index").tolist() == [i // 3 for i in range(12)]
    assert ds[10]["task_index"].item() == 1
