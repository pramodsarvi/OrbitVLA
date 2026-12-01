"""Tabulate runs/<name>/eval.json into one depth-sweep table.

    python scripts/summarize.py runs/exp1

Prints unique/active params, layer evaluations per chunk (AUDIT.md A1: every
result must be reported next to its compute), and sampled-chunk MSE per K.
If eval.json has a compute_grid (K x ODE steps), also prints the best MSE each
run reaches within fixed layer-evaluation budgets, and each run's Pareto frontier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BUDGETS = (10, 20, 40, 80, 130, 250)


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
            grids[ev_path.parent.name] = [(layer_evals(cfg, g["K"], g["ode_steps"]), g["chunk_mse"], g["K"], g["ode_steps"])
                                          for g in ev["compute_grid"]]
        for key, res in ev["depth_sweep"].items():
            K = None if key == "R0" else key.removeprefix("K=")
            if K == "adaptive":  # mean_loops is averaged over samples and ODE steps
                h = cfg["head"]
                evals = round((h["n_prelude"] + res["mean_loops"] * (h["n_core"] + h["n_coda"])) * cfg["ode_steps"])
            else:
                evals = layer_evals(cfg, None if K is None else int(K))
            rows.append((ev_path.parent.name, K or "-", ev["params"]["unique"], ev["params"]["active_per_token"],
                         evals, res["chunk_mse"]))
    if not rows:
        raise SystemExit(f"no */eval.json under {root}")
    print(f"{'run':24s} {'K':>8s} {'unique':>11s} {'active':>11s} {'layer-evals':>11s} {'chunk_mse':>10s}")
    for r in rows:
        print(f"{r[0]:24s} {r[1]:>8s} {r[2]:>11,d} {r[3]:>11,d} {r[4]:>11d} {r[5]:>10.4f}")
    if grids:
        print_grids(grids)


def print_grids(grids: dict[str, list[tuple]]):
    """grids: run -> [(layer_evals, mse, K, ode_steps)]."""
    print(f"\nbest chunk_mse within a layer-eval budget (K x ODE steps in brackets)")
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
    print("\npareto frontier (layer_evals: mse @ K x ODE steps)")
    for run, pts in grids.items():
        front, best = [], float("inf")
        for e, m, K, S in sorted(pts):
            if m < best:
                best = m
                front.append(f"{e}: {m:.4f} @{K or '-'}x{S}")
        print(f"  {run}: " + ", ".join(front))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
