"""Single-process trainer for R0-R3 on cached features.

    python -m orbitvla.train --run R2 --data synthetic --steps 300 --d-model 128

Multi-GPU (2-4x H100) is a DDP wrap away; kept out until the single-GPU path
is validated on real cached features.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split

from .config import RunConfig, preset
from .data import CachedFeatureDataset, SyntheticDataset, episode_split, read_manifest
from .heads import ActionHead, build_head, param_report
from .losses import compute_loss, flow_targets


def lr_at(step: int, cfg) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def to_device(batch, device):
    # Cached ctx is bf16 on disk; upcast once here so train and eval see the same
    # dtypes (autocast handles the bf16 compute on GPU).
    return {k: (v.float() if v.is_floating_point() else v).to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def eval_depth_sweep(head: ActionHead, loader, cfg: RunConfig, device, loops=(1, 2, 4, 8), max_batches=8,
                     ode_steps: int | None = None, adaptive: bool = True):
    """Offline proxy for go/no-go gate 1: sampled-chunk MSE vs. ground truth per K.
    Not a substitute for sim rollouts (LIBERO / RoboTwin), but catches a flat depth curve early."""
    head.eval()
    ode_steps = ode_steps or cfg.ode_steps
    is_looped = cfg.head.kind == "looped"
    sweep = list(loops) if is_looped else [None]
    if is_looped and cfg.head.gate and adaptive:
        sweep.append("adaptive")
    res = {}
    for K in sweep:
        err, n, used = 0.0, 0, []
        for i, b in enumerate(loader):
            if i >= max_batches:
                break
            b = to_device(b, device)
            kw = {"loops": max(loops) if K == "adaptive" else K,
                  "gate_threshold": 0.5 if K == "adaptive" else None}
            torch.manual_seed(1234 + i)  # same noise across K
            a, u = head.sample(b["ctx"], b["proprio"], cfg.data.chunk_len, cfg.data.action_dim,
                               ode_steps, b["ctx_pad_mask"], **kw)
            m = b["action_mask"][:, None, :].float()
            err += (((a - b["actions"]) ** 2) * m).sum().item() / m.expand_as(a).sum().item() * a.shape[0]
            n += a.shape[0]
            if u is not None:
                used.append(u.mean().item())
        key = "R0" if K is None else f"K={K}"
        res[key] = {"chunk_mse": err / max(n, 1)}
        if K == "adaptive" and used:
            res[key]["mean_loops"] = sum(used) / len(used)
    head.train()
    return res


def compute_grid(head: ActionHead, loader, cfg: RunConfig, device, ode_list, max_batches=8) -> list[dict]:
    """Chunk MSE over (loop depth K) x (ODE steps). Flow sampling is itself iterative
    refinement, so the fair comparison with R0 is at equal layer evaluations per chunk
    (AUDIT.md A1), e.g. R1 with K=4 and 3 ODE steps vs. R0 with 10. ODE steps only
    affect sampling, so one trained checkpoint covers the whole grid."""
    rows = []
    for S in ode_list:
        for key, r in eval_depth_sweep(head, loader, cfg, device, max_batches=max_batches,
                                       ode_steps=S, adaptive=False).items():
            rows.append({"K": None if key == "R0" else int(key.removeprefix("K=")), "ode_steps": S, **r})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="R0", choices=["R0", "R1", "R2", "R3"])
    ap.add_argument("--data", default="synthetic", help="'synthetic' or a directory of cached .pt shards")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="peak LR (default 1e-4, plan.md)")
    ap.add_argument("--d-model", type=int, default=None, help="override head width (smoke tests)")
    ap.add_argument("--ctx-dim", type=int, default=None)
    ap.add_argument("--train-loops-max", type=int, default=None, help="randomize K in [1, N] during training")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=8, help="val batches per depth-sweep eval")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--eval-ode-steps", default="1,2,3,5,10",
                    help="ODE-step counts for the final compute-matched grid ('' to skip)")
    ap.add_argument("--tag", default="", help="suffix for the run directory, e.g. 'kmax8'")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    torch.set_num_threads(8)  # default (one per core) thrashes on a shared many-core host

    cfg = preset(args.run)
    manifest = read_manifest(args.data) if args.data != "synthetic" else None
    if manifest:  # dims come from the cache, not from defaults
        cfg = replace(cfg, data=replace(cfg.data, **manifest["data"]))
        print(f"cache: {manifest['n_samples']} samples, backbone {manifest['backbone']}")
    if args.d_model:
        cfg = replace(cfg, head=replace(cfg.head, d_model=args.d_model, n_heads=max(1, args.d_model // 64)))
    if args.ctx_dim:
        cfg = replace(cfg, data=replace(cfg.data, ctx_dim=args.ctx_dim))
    if args.train_loops_max is not None:
        cfg = replace(cfg, head=replace(cfg.head, train_loops_max=args.train_loops_max))
    if args.steps:
        cfg = replace(cfg, optim=replace(cfg.optim, total_steps=args.steps, warmup_steps=min(cfg.optim.warmup_steps, args.steps // 10)))
    if args.batch_size:
        cfg = replace(cfg, optim=replace(cfg.optim, batch_size=args.batch_size))
    if args.lr:
        cfg = replace(cfg, optim=replace(cfg.optim, lr=args.lr))
    cfg = replace(cfg, seed=args.seed)

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    if args.data == "synthetic":
        ds = SyntheticDataset(cfg.data, teacher=cfg.loss.teacher_weight > 0, valid_dims=cfg.data.action_dim - 4)
    else:
        ds = CachedFeatureDataset(args.data)
    episodes = ds.column("episode_index") if isinstance(ds, CachedFeatureDataset) else None
    if episodes is not None:  # same split for every run and seed: it's part of the dataset, not the run
        tr_idx, va_idx = episode_split(episodes, val_frac=0.05, seed=0)
        # Fixed shuffle: eval reads only the first --eval-batches, which must span all val episodes.
        va_idx = [va_idx[i] for i in torch.randperm(len(va_idx), generator=torch.Generator().manual_seed(0))]
        train_ds, val_ds = Subset(ds, tr_idx), Subset(ds, va_idx)
        print(f"episode split: {len(tr_idx)} train / {len(va_idx)} val samples")
    else:
        n_val = max(1, len(ds) // 20)
        train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    train_dl = DataLoader(train_ds, cfg.optim.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.num_workers, pin_memory=amp, persistent_workers=args.num_workers > 0)
    val_dl = DataLoader(val_ds, cfg.optim.batch_size, shuffle=False)

    head = build_head(cfg.head, cfg.data).to(device)
    params = param_report(head, cfg.head)
    print(f"[{cfg.name}] params {params}")
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.optim.lr, betas=cfg.optim.betas, weight_decay=cfg.optim.weight_decay)

    out_dir = Path(args.out) / (f"{cfg.name}_{args.tag}_s{cfg.seed}" if args.tag else f"{cfg.name}_s{cfg.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_f = (out_dir / "log.jsonl").open("w")

    step, t0 = 0, time.time()
    while step < cfg.optim.total_steps:
        for batch in train_dl:
            if step >= cfg.optim.total_steps:
                break
            b = to_device(batch, device)
            x_t, t, v_tgt = flow_targets(b["actions"])
            loops = None
            if cfg.head.kind == "looped" and cfg.head.train_loops_max:
                loops = random.randint(1, cfg.head.train_loops_max)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg.optim)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                out = head(x_t, t, b["ctx"], b["proprio"], b["ctx_pad_mask"], loops=loops)
            out.v = out.v.float()
            out.v_loops = [v.float() for v in out.v_loops]
            loss, logs = compute_loss(out, b, x_t, t, v_tgt, cfg.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), cfg.optim.grad_clip)
            opt.step()
            logs.update(step=step, lr=opt.param_groups[0]["lr"], grad_norm=gn.item())
            log_f.write(json.dumps(logs) + "\n")
            if step % 50 == 0:
                print(f"step {step:6d} loss {logs['loss/total']:.4f} gn {gn.item():.2f} ({time.time() - t0:.0f}s)")
            if args.eval_every and step and step % args.eval_every == 0:
                ev = eval_depth_sweep(head, val_dl, cfg, device, max_batches=args.eval_batches)
                print("eval", json.dumps(ev))
                log_f.write(json.dumps({"step": step, "eval": ev}) + "\n")
                log_f.flush()
            step += 1

    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    final = eval_depth_sweep(head, val_dl, cfg, device, max_batches=args.eval_batches)
    print("final eval", json.dumps(final))
    ode_list = [int(x) for x in args.eval_ode_steps.split(",") if x]
    grid = compute_grid(head, val_dl, cfg, device, ode_list, max_batches=args.eval_batches) if ode_list else []
    (out_dir / "eval.json").write_text(json.dumps({"params": params, "depth_sweep": final, "compute_grid": grid}, indent=2))
    torch.save({"head": head.state_dict(), "config": asdict(cfg)}, out_dir / "head.pt")
    log_f.close()


if __name__ == "__main__":
    main()
