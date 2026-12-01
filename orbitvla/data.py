"""Cached-VLM-feature datasets.

Action-head iterations read pre-computed backbone features (plan.md §3). That
only holds while the backbone is frozen: a LoRA-tuned backbone changes its own
features every step, so caching and LoRA are mutually exclusive (AUDIT.md A4).

Shard format (torch.save of a dict, one file per shard, N samples):
    ctx            (N, L, ctx_dim)   bf16   VLM last hidden states
    ctx_pad_mask   (N, L)            bool   True = padding
    proprio        (N, proprio_dim)  float  normalized
    actions        (N, chunk_len, action_dim)  float  normalized, zero-padded dims
    action_mask    (N, action_dim)   bool   valid dims for this embodiment
    teacher_actions (optional, same shape as actions)
    episode_index  (optional, N)     long   source episode: train/val split is by episode
    task_index     (optional, N)     long   source task
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import DataConfig

KEYS = ("ctx", "ctx_pad_mask", "proprio", "actions", "action_mask")
OPTIONAL_KEYS = ("teacher_actions", "episode_index", "task_index")


class CachedFeatureDataset(Dataset):
    """Shards stay memory-mapped; the OS page cache decides what lives in RAM.
    (~1 MiB/sample for Qwen3-VL-2B, so a full copy into RAM is not an option.)"""

    def __init__(self, root: str | Path):
        self.shards = sorted(Path(root).glob("*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"no *.pt shards under {root}")
        self.parts = [torch.load(p, map_location="cpu", mmap=True) for p in self.shards]
        self.keys = [k for k in (*KEYS, *OPTIONAL_KEYS) if all(k in p for p in self.parts)]
        missing = set(KEYS) - set(self.keys)
        if missing:
            raise KeyError(f"shards missing keys: {sorted(missing)}")
        self.offsets = [0]
        for p in self.parts:
            self.offsets.append(self.offsets[-1] + p["actions"].shape[0])

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, i):
        s = bisect.bisect_right(self.offsets, i) - 1
        j = i - self.offsets[s]
        return {k: self.parts[s][k][j].clone() for k in self.keys}


    def column(self, key: str) -> torch.Tensor | None:
        """A small per-sample column (e.g. episode_index) across all shards, or None."""
        if key not in self.keys:
            return None
        return torch.cat([p[key] for p in self.parts])


def episode_split(episodes: torch.Tensor, val_frac: float, seed: int = 0) -> tuple[list[int], list[int]]:
    """Split sample indices so no episode is in both train and val. Neighbouring
    frames are near-duplicates, so a per-frame random split leaks val into train."""
    eps = episodes.unique()
    g = torch.Generator().manual_seed(seed)
    n_val = max(1, round(len(eps) * val_frac))
    val_eps = eps[torch.randperm(len(eps), generator=g)[:n_val]]
    is_val = torch.isin(episodes, val_eps)
    return (~is_val).nonzero().squeeze(1).tolist(), is_val.nonzero().squeeze(1).tolist()


def read_manifest(root: str | Path) -> dict | None:
    p = Path(root) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


class SyntheticDataset(Dataset):
    """Learnable toy task for smoke tests: the action chunk is a fixed function
    of a pooled ctx vector, so loss must drop if the pipeline is wired right."""

    def __init__(self, cfg: DataConfig, n: int = 2048, seed: int = 0, teacher: bool = False, valid_dims: int | None = None):
        g = torch.Generator().manual_seed(seed)
        L = min(cfg.ctx_len, 16)
        self.ctx = torch.randn(n, L, cfg.ctx_dim, generator=g)
        proj = torch.randn(cfg.ctx_dim, cfg.action_dim, generator=g) / cfg.ctx_dim ** 0.5
        phase = torch.linspace(0, 3.14, cfg.chunk_len)
        base = self.ctx.mean(1) @ proj * 4  # (n, A)
        self.actions = torch.tanh(base[:, None, :] * torch.cos(phase)[None, :, None])
        self.proprio = torch.randn(n, cfg.proprio_dim, generator=g)
        self.mask = torch.zeros(n, cfg.action_dim, dtype=torch.bool)
        self.mask[:, : (valid_dims or cfg.action_dim)] = True
        self.actions = self.actions * self.mask[:, None, :]
        self.teacher = teacher

    def __len__(self):
        return self.ctx.shape[0]

    def __getitem__(self, i):
        item = {"ctx": self.ctx[i], "ctx_pad_mask": torch.zeros(self.ctx.shape[1], dtype=torch.bool),
                "proprio": self.proprio[i], "actions": self.actions[i], "action_mask": self.mask[i]}
        if self.teacher:
            item["teacher_actions"] = self.actions[i] + 0.01 * torch.randn_like(self.actions[i])
        return item
