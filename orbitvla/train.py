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

from .config import RunConfig, config_from_dict, parse_tasks, preset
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


def chunk_metrics(a: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-input metrics for N sampled chunks a [B, N, T, D] vs ground truth y [B, T, D].

    mask [B, D] selects real action dims. All metrics are per masked element (RMS-style), so
    they are comparable across action dims and chunk lengths.
      chunk_mse  MSE of the first sample (the original proxy; rewards collapsing to the mean)
      mean_mse   MSE of the N-sample mean (accuracy of the conditional-mean estimate)
      best_mse   min over the N samples (mode coverage; rewards diversity)
      energy     energy score E|X-y| - 0.5 E|X-X'| on the RMS norm; strictly proper, so
                 predicting the mean is *not* optimal and runs with different ODE steps are
                 comparable. Lower is better.
    """
    m = mask[:, None, None, :].float()                                   # [B,1,1,D]
    n_el = (m.expand(-1, 1, a.shape[2], -1)).sum((1, 2, 3))              # [B]
    se = ((a - y[:, None]) ** 2 * m).sum((2, 3)) / n_el[:, None]         # [B,N]
    mean_se = (((a.mean(1) - y) ** 2) * m[:, 0]).sum((1, 2)) / n_el
    N = a.shape[1]
    flat = (a * m).flatten(2)                                            # [B,N,T*D]
    pair = torch.cdist(flat, flat) / n_el.sqrt()[:, None, None]          # [B,N,N] RMS distances
    spread = pair.sum((1, 2)) / max(N * (N - 1), 1)
    energy = se.sqrt().mean(1) - 0.5 * spread
    return {"chunk_mse": se[:, 0], "mean_mse": mean_se, "best_mse": se.min(1).values, "energy": energy}


def eval_depth_sweep(*args, **kwargs):
    """Runs _eval_depth_sweep without disturbing the training RNG: the eval seeds the global
    torch RNG per batch (same noise across K), so without fork_rng every seed would share
    the same training noise, t and shuffle order after the first mid-training eval."""
    device = kwargs.get("device", args[3] if len(args) > 3 else None)
    cuda = [torch.device(device)] if device is not None and torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        return _eval_depth_sweep(*args, **kwargs)


@torch.no_grad()
def _eval_depth_sweep(head: ActionHead, loader, cfg: RunConfig, device, loops=(1, 2, 4, 8), max_batches=8,
                      ode_steps: int | None = None, adaptive: bool = True, n_samples: int = 8):
    """Offline proxy for go/no-go gate 1: sampled-chunk metrics vs. ground truth per K
    (see chunk_metrics). Not a substitute for sim rollouts (LIBERO / RoboTwin)."""
    head.eval()
    ode_steps = ode_steps or cfg.ode_steps
    is_looped = cfg.head.kind == "looped"
    sweep = list(loops) if is_looped else [None]
    if is_looped and cfg.head.gate and adaptive:
        sweep.append("adaptive")
    res = {}
    for K in sweep:
        sums, n, used = {}, 0, []
        for i, b in enumerate(loader):
            if i >= max_batches:
                break
            b = to_device(b, device)
            B = b["actions"].shape[0]
            rep = lambda x: x.repeat_interleave(n_samples, 0)  # noqa: E731
            kw = {"loops": max(loops) if K == "adaptive" else K,
                  "gate_threshold": 0.5 if K == "adaptive" else None}
            torch.manual_seed(1234 + i)  # same noise across K and ODE steps
            a, u = head.sample(rep(b["ctx"]), rep(b["proprio"]), cfg.data.chunk_len, cfg.data.action_dim,
                               ode_steps, rep(b["ctx_pad_mask"]), **kw)
            a = a.float().view(B, n_samples, *a.shape[1:])
            for k, v in chunk_metrics(a, b["actions"], b["action_mask"]).items():
                sums[k] = sums.get(k, 0.0) + v.sum().item()
            n += B
            if u is not None:
                used.append(u.mean().item())
        key = "R0" if K is None else f"K={K}"
        res[key] = {k: v / max(n, 1) for k, v in sums.items()}
        if K == "adaptive" and used:
            res[key]["mean_loops"] = sum(used) / len(used)
    head.train()
    return res


def compute_grid(head: ActionHead, loader, cfg: RunConfig, device, ode_list, max_batches=8,
                 n_samples: int = 8) -> list[dict]:
    """Metrics over (loop depth K) x (ODE steps). Flow sampling is itself iterative
    refinement, so the fair comparison with R0 is at equal layer evaluations per chunk
    (AUDIT.md A1), e.g. R1 with K=4 and 3 ODE steps vs. R0 with 10. ODE steps only
    affect sampling, so one trained checkpoint covers the whole grid. Compare across
    ODE steps with `energy`, not `chunk_mse` (which favours 1-step mean prediction)."""
    rows = []
    for S in ode_list:
        for key, r in eval_depth_sweep(head, loader, cfg, device, max_batches=max_batches,
                                       ode_steps=S, adaptive=False, n_samples=n_samples).items():
            rows.append({"K": None if key == "R0" else int(key.removeprefix("K=")), "ode_steps": S, **r})
    return rows


def build_loaders(cfg: RunConfig, data: str, num_workers: int, amp: bool):
    """Train / val loaders. The val split is part of the dataset, not the run: every run,
    seed and eval-only pass sees the same held-out episodes in the same order."""
    if data == "synthetic":
        ds = SyntheticDataset(cfg.data, teacher=cfg.loss.teacher_weight > 0, valid_dims=cfg.data.action_dim - 4)
    else:
        ds = CachedFeatureDataset(data)
    episodes = ds.column("episode_index") if isinstance(ds, CachedFeatureDataset) else None
    if episodes is not None:
        keep = None
        if cfg.data.tasks:
            wanted = torch.tensor(sorted(parse_tasks(cfg.data.tasks)))
            keep = torch.isin(ds.column("task_index"), wanted).nonzero().squeeze(1)
            if not len(keep):
                raise SystemExit(f"no samples with task_index in {cfg.data.tasks!r}")
            print(f"tasks {cfg.data.tasks}: {len(keep)} of {len(ds)} samples")
        sub_eps = episodes if keep is None else episodes[keep]
        tr_idx, va_idx = episode_split(sub_eps, val_frac=cfg.data.val_frac, seed=0)
        if keep is not None:  # positions in the subset -> dataset indices
            tr_idx, va_idx = [int(keep[i]) for i in tr_idx], [int(keep[i]) for i in va_idx]
        # Fixed shuffle: eval reads only the first --eval-batches, which must span all val episodes.
        va_idx = [va_idx[i] for i in torch.randperm(len(va_idx), generator=torch.Generator().manual_seed(0))]
        train_ds, val_ds = Subset(ds, tr_idx), Subset(ds, va_idx)
        print(f"episode split: {len(tr_idx)} train / {len(va_idx)} val samples")
    else:
        n_val = max(1, len(ds) // 20)
        train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    train_dl = DataLoader(train_ds, cfg.optim.batch_size, shuffle=True, drop_last=True,
                          num_workers=num_workers, pin_memory=amp, persistent_workers=num_workers > 0)
    val_dl = DataLoader(val_ds, cfg.optim.batch_size, shuffle=False)
    return train_dl, val_dl


def final_eval(head, val_dl, cfg, device, params, out_dir: Path, eval_batches: int, ode_list, n_samples: int):
    final = eval_depth_sweep(head, val_dl, cfg, device, max_batches=eval_batches, n_samples=n_samples)
    print("final eval", json.dumps(final))
    grid = compute_grid(head, val_dl, cfg, device, ode_list, max_batches=eval_batches,
                        n_samples=n_samples) if ode_list else []
    (out_dir / "eval.json").write_text(json.dumps({"params": params, "n_samples": n_samples,
                                                   "depth_sweep": final, "compute_grid": grid}, indent=2))


def save_ckpt(head, opt, cfg, step: int, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save({"head": head.state_dict(), "opt": opt.state_dict() if opt else None,
                "config": asdict(cfg), "step": step}, tmp)
    tmp.replace(path)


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
    ap.add_argument("--tasks", default="", help="task_index ranges to train/eval on, e.g. '20-29' (LIBERO-Object)")
    ap.add_argument("--val-frac", type=float, default=None, help="held-out fraction of episodes (default 0.05)")
    ap.add_argument("--eval-samples", type=int, default=2,
                    help="samples per val input in the mid-training evals (>=2 for the energy score). "
                         "Eval cost scales with it: 8 made each R1 eval ~13 min on a shared A100")
    ap.add_argument("--final-eval-samples", type=int, default=8,
                    help="samples per val input in the final depth sweep and compute grid (eval.json)")
    ap.add_argument("--ckpt-every", type=int, default=1000, help="overwrite <run>/ckpt.pt every N steps (0: off)")
    ap.add_argument("--eval-only", default=None, metavar="RUN_DIR",
                    help="re-run the final eval of RUN_DIR/head.pt (or ckpt.pt) with the current metrics")
    args = ap.parse_args(argv)
    if args.eval_only:
        return eval_only(args)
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
    if args.tasks:
        cfg = replace(cfg, data=replace(cfg.data, tasks=args.tasks))
    if args.val_frac is not None:
        cfg = replace(cfg, data=replace(cfg.data, val_frac=args.val_frac))

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    train_dl, val_dl = build_loaders(cfg, args.data, args.num_workers, amp)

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
                log_f.flush()  # keeps scripts/report.py's progress current
                print(f"step {step:6d} loss {logs['loss/total']:.4f} gn {gn.item():.2f} ({time.time() - t0:.0f}s)")
            if args.eval_every and step and step % args.eval_every == 0:
                ev = eval_depth_sweep(head, val_dl, cfg, device, max_batches=args.eval_batches,
                                      n_samples=args.eval_samples)
                print("eval", json.dumps(ev))
                log_f.write(json.dumps({"step": step, "eval": ev}) + "\n")
                log_f.flush()
            step += 1
            if args.ckpt_every and step % args.ckpt_every == 0:
                save_ckpt(head, opt, cfg, step, out_dir / "ckpt.pt")

    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    torch.save({"head": head.state_dict(), "config": asdict(cfg)}, out_dir / "head.pt")
    (out_dir / "ckpt.pt").unlink(missing_ok=True)
    ode_list = [int(x) for x in args.eval_ode_steps.split(",") if x]
    final_eval(head, val_dl, cfg, device, params, out_dir, args.eval_batches, ode_list, args.final_eval_samples)
    log_f.close()


def eval_only(args):
    """Re-evaluate a finished (head.pt) or interrupted (ckpt.pt) run; rewrites its eval.json."""
    run = Path(args.eval_only)
    ck_path = run / "head.pt" if (run / "head.pt").exists() else run / "ckpt.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ck["config"])
    if args.batch_size:  # eval batch only; the val set and its order don't change
        cfg = replace(cfg, optim=replace(cfg.optim, batch_size=args.batch_size))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_dl = build_loaders(cfg, args.data, 0, device == "cuda")
    head = build_head(cfg.head, cfg.data).to(device)
    head.load_state_dict(ck["head"])
    print(f"eval-only {ck_path} (step {ck.get('step', 'final')})")
    ode_list = [int(x) for x in args.eval_ode_steps.split(",") if x]
    final_eval(head, val_dl, cfg, device, param_report(head, cfg.head), run, args.eval_batches,
               ode_list, args.final_eval_samples)


if __name__ == "__main__":
    main()
