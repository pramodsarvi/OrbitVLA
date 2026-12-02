"""Tabulate runs/<name>/eval.json into one depth-sweep table.

    python scripts/summarize.py runs/exp1

Prints unique/active params, layer evaluations per chunk (AUDIT.md A1: every
result must be reported next to its compute), and the sampled-chunk metrics per K
(see orbitvla.train.chunk_metrics). If eval.json has a compute_grid (K x ODE steps),
also prints the best score each run reaches within fixed layer-evaluation budgets,
and each run's Pareto frontier. Budgets rank by `energy` (a proper score) when the
eval has it; `chunk_mse` favours 1-step mean prediction and can't rank across ODE steps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BUDGETS = (10, 20, 40, 80, 130, 250)
METRICS = ("chunk_mse", "mean_mse", "best_mse", "energy")


def layer_evals(cfg: dict, K: int | None, steps: int | None = None) -> int:
    """Transformer-block evaluations per action chunk (all ODE steps)."""
    h, steps = cfg["head"], steps or cfg["ode_steps"]
    if h["kind"] == "flow_expert":
        return h["n_layers"] * steps
    return (h["n_prelude"] + K * (h["n_core"] + h["n_coda"])) * steps


def main(root: str):
    rows, grids = [], {}
    for ev_path in sorted(Path(root).glob("*/eval.json")):
        cfg = json.loads((ev_path.parent / "config.json").read_text())
        ev = json.loads(ev_path.read_text())
        if ev.get("compute_grid"):
            grids[ev_path.parent.name] = ev["compute_grid"], cfg
        for key, res in ev["depth_sweep"].items():
            K = None if key == "R0" else key.removeprefix("K=")
            if K == "adaptive":  # mean_loops is averaged over samples and ODE steps
                h = cfg["head"]
                evals = round((h["n_prelude"] + res["mean_loops"] * (h["n_core"] + h["n_coda"])) * cfg["ode_steps"])
            else:
                evals = layer_evals(cfg, None if K is None else int(K))
            rows.append((ev_path.parent.name, K or "-", ev["params"]["unique"], ev["params"]["active_per_token"],
                         evals, [res.get(m) for m in METRICS]))
    if not rows:
        raise SystemExit(f"no */eval.json under {root}")
    print(f"{'run':24s} {'K':>8s} {'unique':>11s} {'active':>11s} {'layer-evals':>11s}"
          + "".join(f"{m:>11s}" for m in METRICS))
    for r in rows:
        print(f"{r[0]:24s} {r[1]:>8s} {r[2]:>11,d} {r[3]:>11,d} {r[4]:>11d}"
              + "".join(f"{'-' if v is None else format(v, '.4f'):>11s}" for v in r[5]))
    if grids:
        metric = "energy" if all("energy" in g[0][0] for g in grids.values()) else "chunk_mse"
        for m in dict.fromkeys((metric, "chunk_mse")):
            print_grids({run: [(layer_evals(cfg, g["K"], g["ode_steps"]), g[m], g["K"], g["ode_steps"]) for g in grid]
                         for run, (grid, cfg) in grids.items()}, m)


def print_grids(grids: dict[str, list[tuple]], metric: str):
    """grids: run -> [(layer_evals, score, K, ode_steps)], lower is better."""
    print(f"\nbest {metric} within a layer-eval budget (K x ODE steps in brackets)")
    print(f"{'run':24s}" + "".join(f"{'<=' + str(b):>16s}" for b in BUDGETS))
    for run, pts in grids.items():
        cells = []
        for b in BUDGETS:
            ok = [p for p in pts if p[0] <= b]
            if ok:
                e, m, K, S = min(ok, key=lambda p: p[1])
                cells.append(f"{m:.4f} [{K or '-'}x{S}]")
            else:
                cells.append("-")
        print(f"{run:24s}" + "".join(f"{c:>16s}" for c in cells))
    print(f"\npareto frontier on {metric} (layer_evals: score @ K x ODE steps)")
    for run, pts in grids.items():
        front, best = [], float("inf")
        for e, m, K, S in sorted(pts):
            if m < best:
                best = m
                front.append(f"{e}: {m:.4f} @{K or '-'}x{S}")
        print(f"  {run}: " + ", ".join(front))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
