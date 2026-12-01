"""Run a frozen VLM over a LeRobot dataset once and write shards for train.py.

    python -m orbitvla.cache_features \
        --repo-id <lerobot/dataset> --out cache/libero_qwen3vl \
        --model-id Qwen/Qwen3-VL-2B-Instruct --frame-stride 2 --max-frames 20000

Per sample it stores the backbone's hidden states for (camera images + task
instruction), the normalized proprio state, and the normalized future action
chunk (n=50). Shard format: see orbitvla/data.py. Also writes:
    stats.json     per-dataset q01/q99 action+state stats (needed to un-normalize at deploy)
    manifest.json  dims + backbone info; train.py reads it to configure itself

Sizing: one sample = ctx_len * hidden * 2 bytes (256*2048*2 = 1 MiB for
Qwen3-VL-2B). Neighbouring frames are near-duplicates, so --frame-stride 2-5 is
usually a free 2-5x saving.

Backbone frozen by design (AUDIT.md A4). Requires: pip install -e '.[cache]'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterator, Protocol

import torch

PAD_ACTION_DIM = 32
PAD_PROPRIO_DIM = 32


# --------------------------------------------------------------------------- normalization

def quantile_stats(x: torch.Tensor) -> dict:
    """x: (N, D). Quantile (not min/max) bounds: robust to teleop spikes (π0 recipe)."""
    x = x.float()
    if x.shape[0] > 200_000:  # torch.quantile has an input-size limit
        x = x[torch.randperm(x.shape[0])[:200_000]]
    return {"q01": torch.quantile(x, 0.01, dim=0).tolist(), "q99": torch.quantile(x, 0.99, dim=0).tolist()}


def normalize(x: torch.Tensor, st: dict) -> torch.Tensor:
    lo, hi = torch.tensor(st["q01"]), torch.tensor(st["q99"])
    return 2 * (x.float() - lo) / (hi - lo).clamp_min(1e-6) - 1


def pad_dims(x: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad the last dim to d; return (padded, valid-dim mask)."""
    k = x.shape[-1]
    if k > d:
        raise ValueError(f"dim {k} exceeds pad size {d}")
    mask = torch.zeros(d, dtype=torch.bool)
    mask[:k] = True
    return torch.nn.functional.pad(x, (0, d - k)), mask


# --------------------------------------------------------------------------- backbone

class Encoder(Protocol):
    hidden_size: int
    name: str

    def encode(self, images: list[list[torch.Tensor]], texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """images: per sample, a list of uint8 CHW tensors. Returns (B, L, D) features
        and (B, L) bool attention mask (True = real token)."""


class HFVLMEncoder:
    """Any HF image-text-to-text model with a chat template (Qwen3-VL, SmolVLM2, ...).

    Returns hidden_states[layer]. Last layer is the default; π0 / SmolVLA found
    middle layers work as well or better for action heads, so `--layer` is
    worth sweeping once (cheap: cache a few hundred samples per layer).
    """

    def __init__(self, model_id: str, layer: int = -1, device: str = "cuda", image_size: int = 224):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name, self.layer, self.device, self.image_size = model_id, layer, device, image_size
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.proc.tokenizer.padding_side = "right"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
        cfg = self.model.config
        self.hidden_size = getattr(getattr(cfg, "text_config", cfg), "hidden_size")

    def _pil(self, img: torch.Tensor):
        from PIL import Image

        return Image.fromarray(img.permute(1, 2, 0).cpu().numpy()).resize((self.image_size, self.image_size))

    @torch.inference_mode()
    def encode(self, images, texts):
        msgs = [[{"role": "user", "content": [*({"type": "image", "image": self._pil(im)} for im in ims),
                                              {"type": "text", "text": txt}]}]
                for ims, txt in zip(images, texts)]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, return_dict=True,
                                               return_tensors="pt", padding=True).to(self.device)
        out = self.model(**inputs, output_hidden_states=True)
        return out.hidden_states[self.layer].to(torch.bfloat16), inputs["attention_mask"].bool()


# --------------------------------------------------------------------------- data source

def lerobot_samples(repo_id: str, chunk_len: int, frame_stride: int, max_frames: int | None,
                    root: str | None, num_workers: int) -> tuple[Iterator[dict], dict, int]:
    """Yields raw samples {images, text, state, actions}. Returns (iter, stats, n_frames)."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    except ImportError:  # older lerobot layout
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, root=root)
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps={"action": [i / meta.fps for i in range(chunk_len)]})
    cols = ds.hf_dataset.with_format("torch")
    stats = {"action": quantile_stats(torch.stack(list(cols["action"]))),
             "state": quantile_stats(torch.stack(list(cols["observation.state"])))}
    idx = list(range(0, len(ds), frame_stride))[: max_frames or None]
    cams = list(meta.camera_keys)

    def it():
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=None,
                                         num_workers=num_workers, prefetch_factor=4 if num_workers else None)
        for item in dl:
            a = item["action"]
            if "action_is_pad" in item and item["action_is_pad"].any():
                # past episode end: hold the last valid action (robot stays put)
                last = (~item["action_is_pad"]).nonzero().max()
                a = a.clone()
                a[last + 1:] = a[last]
            yield {"images": [(item[c] * 255).round().clamp(0, 255).to(torch.uint8) for c in cams],
                   "text": item["task"], "state": item["observation.state"], "actions": a}

    return it(), stats, len(idx)


# --------------------------------------------------------------------------- writer

class ShardWriter:
    def __init__(self, out: Path, ctx_len: int, shard_size: int):
        self.out, self.ctx_len, self.shard_size = out, ctx_len, shard_size
        self.buf: dict[str, list] = {}
        self.n_shards = self.n = self.truncated = 0

    def add(self, feats: torch.Tensor, attn: torch.Tensor, raw: list[dict], stats: dict):
        for i, r in enumerate(raw):
            f = feats[i][attn[i]]  # drop batch padding
            if f.shape[0] > self.ctx_len:
                # keep the tail: the instruction comes after the images in the template
                self.truncated += 1
                f = f[-self.ctx_len:]
            L = f.shape[0]
            ctx = torch.zeros(self.ctx_len, f.shape[1], dtype=torch.bfloat16)
            ctx[:L] = f.cpu()
            pad = torch.ones(self.ctx_len, dtype=torch.bool)
            pad[:L] = False
            act, amask = pad_dims(normalize(r["actions"], stats["action"]), PAD_ACTION_DIM)
            st, _ = pad_dims(normalize(r["state"], stats["state"]), PAD_PROPRIO_DIM)
            for k, v in (("ctx", ctx), ("ctx_pad_mask", pad), ("proprio", st), ("actions", act), ("action_mask", amask)):
                self.buf.setdefault(k, []).append(v)
            self.n += 1
            if len(self.buf["ctx"]) >= self.shard_size:
                self.flush()

    def flush(self):
        if not self.buf:
            return
        torch.save({k: torch.stack(v) for k, v in self.buf.items()}, self.out / f"shard_{self.n_shards:05d}.pt")
        self.n_shards += 1
        self.buf = {}


def cache(samples: Iterator[dict], n_total: int, stats: dict, encoder: Encoder, out: Path, *,
          chunk_len: int, ctx_len: int, batch_size: int, shard_size: int, source: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    gib = n_total * ctx_len * encoder.hidden_size * 2 / 2**30
    print(f"caching {n_total} samples -> ~{gib:.1f} GiB in {out}")
    w = ShardWriter(out, ctx_len, shard_size)
    t0, batch = time.time(), []

    def run(b):
        feats, attn = encoder.encode([r["images"] for r in b], [r["text"] for r in b])
        w.add(feats, attn, b, stats)

    for r in samples:
        if r["actions"].shape[0] != chunk_len:
            raise ValueError(f"chunk length {r['actions'].shape[0]} != {chunk_len}")
        batch.append(r)
        if len(batch) == batch_size:
            run(batch)
            batch = []
            if w.n % (batch_size * 50) == 0:
                rate = w.n / (time.time() - t0)
                print(f"  {w.n}/{n_total}  {rate:.1f} samples/s  eta {(n_total - w.n) / rate / 60:.0f} min")
    if batch:
        run(batch)
    w.flush()

    manifest = {"source": source, "backbone": encoder.name, "layer": getattr(encoder, "layer", None),
                "n_samples": w.n, "n_shards": w.n_shards, "truncated": w.truncated,
                "data": {"chunk_len": chunk_len, "action_dim": PAD_ACTION_DIM, "proprio_dim": PAD_PROPRIO_DIM,
                         "ctx_dim": encoder.hidden_size, "ctx_len": ctx_len}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "stats.json").write_text(json.dumps({source: stats}, indent=2))
    if w.truncated:
        print(f"WARNING: {w.truncated}/{w.n} samples truncated to ctx_len={ctx_len}; raise --ctx-len")
    print(f"done: {w.n} samples, {w.n_shards} shards, {(time.time() - t0) / 60:.1f} min")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="LeRobot dataset repo id")
    ap.add_argument("--root", default=None, help="local LeRobot dataset root (skip hub download)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--chunk-len", type=int, default=50)
    ap.add_argument("--ctx-len", type=int, default=256)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)

    out = Path(args.out)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already has a cache; pick a new --out")
    samples, stats, n = lerobot_samples(args.repo_id, args.chunk_len, args.frame_stride, args.max_frames,
                                        args.root, args.num_workers)
    enc = HFVLMEncoder(args.model_id, args.layer, "cuda" if torch.cuda.is_available() else "cpu", args.image_size)
    cache(samples, n, stats, enc, out, chunk_len=args.chunk_len, ctx_len=args.ctx_len,
          batch_size=args.batch_size, shard_size=args.shard_size, source=args.repo_id)


if __name__ == "__main__":
    main()
