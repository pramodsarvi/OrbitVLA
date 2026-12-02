"""Training dashboard: one self-contained HTML page from runs/<dir>/*/{config,log,eval}.

    python scripts/report.py runs/exp1            # writes runs/exp1/report.html
    python scripts/report.py runs/exp1 -o x.html

Re-run any time (also mid-training: unfinished runs show their progress so far).
No dependencies beyond the standard library; the page works offline.

Runs are grouped into variants by stripping the `_s<seed>` suffix; each variant is
drawn as its seed mean (thick) over the individual seeds (thin).

Charts
  - train loss: velocity loss of the *final* loop (looped heads) or of the stack (R0).
    Not `loss/flow`: for looped heads that is the k^gamma-weighted deep-supervision
    average over all loops, which isn't comparable with R0. Under `--train-loops-max`
    the final loop's K varies per step, so this curve is noisier for kmax runs.
  - held-out metric vs step, at K=4 for looped heads (the training depth).
  - depth curve: held-out metric vs K at the latest eval (R0 as a reference line).
  - compute: best held-out metric vs layer evaluations per chunk, from the final
    compute_grid (AUDIT.md A1). Rank across ODE steps with `energy`, not chunk_mse.
  - grad norm, learning rate, MoE balance loss.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

METRICS = ("energy", "mean_mse", "best_mse", "chunk_mse")
EVAL_K = "K=4"


def layer_evals(cfg: dict, K, steps: int) -> int:
    h = cfg["head"]
    if h["kind"] == "flow_expert":
        return h["n_layers"] * steps
    return (h["n_prelude"] + K * (h["n_core"] + h["n_coda"])) * steps


def ema_downsample(xs, ys, alpha=0.02, every=25):
    out, m = [], None
    for i, (x, y) in enumerate(zip(xs, ys)):
        if y is None or not math.isfinite(y):
            continue
        m = y if m is None else (1 - alpha) * m + alpha * y
        if i % every == 0 or i == len(xs) - 1:
            out.append([x, round(m, 6)])
    return out


def load_run(d: Path) -> dict | None:
    if not (d / "config.json").exists() or not (d / "log.jsonl").exists():
        return None
    cfg = json.loads((d / "config.json").read_text())
    steps, loss, gn, lr, bal, evals = [], [], [], [], [], []
    for line in (d / "log.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a run still writing its last line
            continue
        if "eval" in r:
            evals.append(r)
            continue
        loops = [int(k[9:]) for k in r if k.startswith("loss/loop")]
        steps.append(r["step"])
        loss.append(r[f"loss/loop{max(loops)}"] if loops else r["loss/flow"])
        gn.append(r.get("grad_norm"))
        lr.append(r.get("lr"))
        bal.append(r.get("loss/moe_balance"))
    ev_path = d / "eval.json"
    final = json.loads(ev_path.read_text()) if ev_path.exists() else None
    if final:  # the final depth sweep is the last point of the eval curve
        evals.append({"step": cfg["optim"]["total_steps"], "eval": final["depth_sweep"]})
    looped = cfg["head"]["kind"] == "looped"
    curve = {m: [] for m in METRICS}
    for e in evals:
        res = e["eval"].get(EVAL_K if looped else "R0")
        for m in METRICS:
            if res and m in res:
                curve[m].append([e["step"], res[m]])
    depth = {}
    if evals:
        last = evals[-1]["eval"]
        for key, res in last.items():
            if key.startswith("K=") and key[2:].isdigit():
                depth.setdefault("K", []).append(int(key[2:]))
                for m in METRICS:
                    depth.setdefault(m, []).append(res.get(m))
            elif key == "R0":
                depth["R0"] = {m: res.get(m) for m in METRICS}
    grid = []
    if final and final.get("compute_grid"):
        for g in final["compute_grid"]:
            grid.append({"evals": layer_evals(cfg, g["K"], g["ode_steps"]), "K": g["K"], "S": g["ode_steps"],
                         **{m: g.get(m) for m in METRICS}})
    m = re.match(r"(.+)_s(\d+)$", d.name)
    return {
        "name": d.name, "variant": m.group(1) if m else d.name, "seed": int(m.group(2)) if m else 0,
        "total": cfg["optim"]["total_steps"], "step": steps[-1] if steps else 0, "done": final is not None,
        "params": final["params"] if final else None,
        "loss": ema_downsample(steps, loss),
        "grad_norm": ema_downsample(steps, gn),
        "lr": [[s, v] for i, (s, v) in enumerate(zip(steps, lr)) if i % 50 == 0],
        "balance": ema_downsample(steps, bal) if any(b is not None for b in bal) else [],
        "curve": curve, "depth": depth, "grid": grid,
        "eval_at": evals[-1]["step"] if evals else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    runs = [r for d in sorted(root.iterdir()) if d.is_dir() and (r := load_run(d))]
    if not runs:
        raise SystemExit(f"no runs with config.json + log.jsonl under {root}")
    order = ["R0", "R1", "R1_k4", "R1_kmax8", "R2", "R2_kmax8", "R3"]
    variants = sorted({r["variant"] for r in runs}, key=lambda v: (order.index(v) if v in order else 99, v))
    data = {"title": root.name, "variants": variants, "runs": runs, "metrics": METRICS,
            "eval_k": EVAL_K}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = Path(args.out) if args.out else root / "report.html"
    out.write_text(TEMPLATE.replace("__DATA__", blob).replace("__TITLE__", root.name))
    done = sum(r["done"] for r in runs)
    print(f"wrote {out} ({len(runs)} runs, {done} finished, variants: {', '.join(variants)})")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OrbitVLA training report: __TITLE__</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f7f7f5;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
  --grid:#ececec;--axis:#c2c2c2;--border:#e2e2e2;
  --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#111111;
  --surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2a2a2a;--axis:#474747;--border:#2e2e2e;
  --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;
  --text-secondary:#9c9c9c;--grid:#2a2a2a;--axis:#474747;--border:#2e2e2e;
  --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);min-height:100vh;
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;padding:24px 28px 48px}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:15px;margin:0 0 2px}
.sub{color:var(--text-secondary);font-size:13px;margin:0 0 10px}
.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:16px 0 18px}
.controls label{color:var(--text-secondary);font-size:13px;display:flex;gap:6px;align-items:center}
select,button{font:inherit;font-size:13px;color:var(--text-primary);background:var(--surface-1);border:1px solid var(--border);
  border-radius:6px;padding:4px 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:16px 16px 10px;position:relative}
.card.small{min-width:0}
.smalls{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;margin-top:16px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:4px 0 6px}
.legend span{display:flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:16px;height:2px;border-radius:1px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
svg .end{fill:var(--text-primary);font-size:11px;font-weight:600}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
  padding:6px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;z-index:5;white-space:nowrap}
.tip .hd{color:var(--text-secondary);margin-bottom:3px}
.tip .row{display:flex;align-items:center;gap:7px}
.tip .row b{font-variant-numeric:tabular-nums;min-width:52px}
.tip .row i{width:12px;height:2px;display:inline-block}
.tip .row span{color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 10px;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:500}
.bar{height:6px;border-radius:3px;background:var(--grid);overflow:hidden;min-width:80px}
.bar div{height:100%;background:var(--text-secondary)}
.note{color:var(--text-secondary);font-size:12px;margin:6px 0 0}
section{margin-top:22px}
</style></head>
<body><div class="viz-root">
<h1>OrbitVLA training report: <span id="ttl"></span></h1>
<p class="sub" id="meta"></p>
<div class="controls">
  <label>Held-out metric <select id="metric"></select></label>
  <label>Seeds <select id="seeds"><option value="both">mean + individual</option><option value="mean">mean only</option></select></label>
  <label>Loss scale <select id="logy"><option value="log">log</option><option value="lin">linear</option></select></label>
  <button id="theme" type="button">Toggle dark</button>
</div>

<section><h2>Progress</h2><p class="sub">Steps per run. Rebuild the page to refresh: <code>python scripts/report.py <span class="rootname"></span></code></p>
<div class="card"><table id="progress"></table></div></section>

<section><div class="grid">
  <div class="card"><h2>Training loss</h2><p class="sub">Velocity loss of the final loop (R0: the stack), EMA-smoothed. Training batches, not held-out.</p><div id="c-loss"></div></div>
  <div class="card"><h2>Held-out <span class="mname"></span> during training</h2><p class="sub">Looped heads at K=4, R0 at its fixed depth; 10 ODE steps. Lower is better.</p><div id="c-curve"></div></div>
  <div class="card"><h2>Does depth help? <span class="mname"></span> vs loops K</h2><p class="sub">Latest eval per run. Dashed line: R0. A useful looped head slopes down to the right.</p><div id="c-depth"></div></div>
  <div class="card"><h2>Quality at equal compute</h2><p class="sub">Best <span class="mname"></span> within a budget of transformer-block evaluations per chunk (K × ODE steps grid, final eval only).</p><div id="c-grid"></div></div>
</div>
<div class="smalls">
  <div class="card small"><h2>Gradient norm</h2><p class="sub">Before clipping at 1.0; EMA-smoothed.</p><div id="c-gn"></div></div>
  <div class="card small"><h2>Learning rate</h2><p class="sub">Warmup + cosine.</p><div id="c-lr"></div></div>
  <div class="card small"><h2>MoE balance loss</h2><p class="sub">R2 only; lower means more even expert use.</p><div id="c-bal"></div></div>
</div></section>

<section><h2>Final results</h2><p class="sub">Finished runs only. Mean ± sd over seeds; n = seeds. Looped heads at K=4.</p>
<div class="card"><table id="final"></table></div>
<p class="note">Offline proxies, not task success (no LIBERO rollouts yet). chunk_mse rewards predicting the mean action; prefer energy (a proper scoring rule) when comparing across ODE steps or K. See experiments/exp1.md.</p></section>

<section><h2>Data table: latest held-out metrics per run</h2>
<div class="card"><table id="table"></table></div></section>
</div>

<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const colorOf = v => `var(--s${(D.variants.indexOf(v) % 8) + 1})`;
const fmt = v => v == null || !isFinite(v) ? "–" : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 0.01 ? v.toPrecision(3) : v.toExponential(2));
const fmtStep = v => v >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + "k" : String(v);
const state = {metric: "energy", seeds: "both", logy: "log"};

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(lo, hi, n, log) {
  if (log) {
    const out = [];
    for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++)
      for (const m of [1, 2, 5]) { const v = m * 10 ** p; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    if (out.length >= 3) return out;  // narrow log range: fall back to linear ticks
  }
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12));
  return out;
}

// series: [{key, label, color, pts:[[x,y]], width, opacity, dash, main, marker}]
function lineChart(host, series, o) {
  host.textContent = "";
  const all = series.flatMap(s => s.pts).filter(p => p[1] != null && isFinite(p[1]) && (!o.logy || p[1] > 0));
  const mains = series.filter(s => s.main);
  const leg = document.createElement("div"); leg.className = "legend"; host.appendChild(leg);
  for (const s of mains) {
    const sp = document.createElement("span"), i = document.createElement("i");
    i.style.background = s.color; if (s.dash) i.style.background = `repeating-linear-gradient(90deg, ${s.color} 0 4px, transparent 4px 7px)`;
    sp.appendChild(i); sp.appendChild(document.createTextNode(s.label)); leg.appendChild(sp);
  }
  if (!all.length) { const p = document.createElement("p"); p.className = "note"; p.textContent = o.empty || "No data yet."; host.appendChild(p); return; }
  const W = o.w || 560, H = o.h || 300, m = {l: 66, r: o.endLabels === false ? 14 : 86, t: 8, b: 38};
  let [x0, x1] = o.xdom || [Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))];
  let y0 = Math.min(...all.map(p => p[1])), y1 = Math.max(...all.map(p => p[1]));
  if (o.ydom) [y0, y1] = o.ydom;
  if (o.logy) { y0 /= 1.08; y1 *= 1.08; } else { const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.05 || 1; y0 = o.zero ? Math.min(0, y0) : y0 - pad; y1 += pad; }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  const tx = o.logx ? v => m.l + (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) * (W - m.l - m.r)
                    : v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const ty = o.logy ? v => m.t + (Math.log(y1) - Math.log(v)) / (Math.log(y1) - Math.log(y0)) * (H - m.t - m.b)
                    : v => m.t + (y1 - v) / (y1 - y0) * (H - m.t - m.b);
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""}, host);
  const yt = niceTicks(y0, y1, 5, o.logy);
  // decimals from the tick spacing, so neighbouring ticks never print the same label
  const gap = Math.min(...yt.slice(1).map((v, i) => Math.abs(v - yt[i]))), dec = isFinite(gap) && gap > 0 ? Math.max(0, Math.ceil(-Math.log10(gap))) : 3;
  const tfmt = v => v === 0 ? "0" : Math.abs(v) < 1e-3 ? v.toExponential(1) : v.toFixed(Math.min(dec, 6));
  for (const v of yt) {
    el("line", {x1: m.l, x2: W - m.r, y1: ty(v), y2: ty(v), style: "stroke:var(--grid)", "stroke-width": 1}, svg);
    el("text", {x: m.l - 8, y: ty(v) + 4, "text-anchor": "end"}, svg).textContent = tfmt(v);
  }
  const xt = o.xticks || niceTicks(x0, x1, 6, o.logx);
  for (const v of xt) {
    if (v < x0 || v > x1) continue;
    el("line", {x1: tx(v), x2: tx(v), y1: H - m.b, y2: H - m.b + 4, style: "stroke:var(--axis)"}, svg);
    el("text", {x: tx(v), y: H - m.b + 16, "text-anchor": "middle"}, svg).textContent = (o.xfmt || fmtStep)(v);
  }
  el("line", {x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: "stroke:var(--axis)"}, svg);
  el("text", {x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle"}, svg).textContent = o.xlabel || "";
  const yl = el("text", {x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`}, svg);
  yl.textContent = o.ylabel || "";
  for (const s of [...series].sort((a, b) => (a.main ? 1 : 0) - (b.main ? 1 : 0))) {
    const pts = s.pts.filter(p => p[1] != null && isFinite(p[1]) && (!o.logy || p[1] > 0));
    if (!pts.length) continue;
    if (pts.length > 1)
      el("path", {d: "M" + pts.map(p => `${tx(p[0]).toFixed(1)},${ty(p[1]).toFixed(1)}`).join("L"), fill: "none",
        style: `stroke:${s.color}`, "stroke-width": s.width || 2, "stroke-opacity": s.opacity ?? 1,
        "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": s.dash || ""}, svg);
    if (s.marker || pts.length === 1)
      for (const p of pts) el("circle", {cx: tx(p[0]), cy: ty(p[1]), r: 4, style: `fill:${s.color};stroke:var(--surface-1)`, "stroke-width": 2, "fill-opacity": s.opacity ?? 1}, svg);
  }
  // direct end labels for main series, nudged apart vertically
  if (o.endLabels !== false) {
    const ends = mains.map(s => { const p = s.pts.filter(q => q[1] != null && isFinite(q[1])).at(-1); return p && {s, y: ty(p[1]), x: tx(p[0])}; }).filter(Boolean).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
    // label sits just right of where its line ends (mid-chart while a run is still training)
    for (const e of ends) el("text", {x: Math.min(e.x + 8, W - m.r + 6), y: e.y + 4, class: "end"}, svg).textContent = e.s.short || e.s.label;
  }
  // hover: crosshair snapping to the nearest x of the main series, one tooltip listing every main series
  const xs = [...new Set(mains.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b);
  if (!xs.length) return;
  const hair = el("line", {y1: m.t, y2: H - m.b, style: "stroke:var(--axis)", "stroke-width": 1, visibility: "hidden"}, svg);
  const dots = mains.map(s => el("circle", {r: 4, style: `fill:${s.color};stroke:var(--surface-1)`, "stroke-width": 2, visibility: "hidden"}, svg));
  const tip = document.createElement("div"); tip.className = "tip"; host.style.position = "relative"; host.appendChild(tip);
  const hit = el("rect", {x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent", tabindex: 0}, svg);
  const show = (px) => {
    let best = xs[0];
    for (const x of xs) if (Math.abs(tx(x) - px) < Math.abs(tx(best) - px)) best = x;
    hair.setAttribute("x1", tx(best)); hair.setAttribute("x2", tx(best)); hair.setAttribute("visibility", "visible");
    tip.textContent = "";
    const hd = document.createElement("div"); hd.className = "hd"; hd.textContent = (o.xname || "") + (o.xfmt || fmtStep)(best); tip.appendChild(hd);
    mains.forEach((s, i) => {
      const p = s.pts.find(q => q[0] === best) || null;
      if (!p || p[1] == null) { dots[i].setAttribute("visibility", "hidden"); return; }
      dots[i].setAttribute("cx", tx(p[0])); dots[i].setAttribute("cy", ty(p[1])); dots[i].setAttribute("visibility", "visible");
      const row = document.createElement("div"); row.className = "row";
      const k = document.createElement("i"); k.style.background = s.color;
      const b = document.createElement("b"); b.textContent = fmt(p[1]);
      const n = document.createElement("span"); n.textContent = s.label + (p[2] ? `  ${p[2]}` : "");
      row.append(k, b, n); tip.appendChild(row);
    });
    const r = svg.getBoundingClientRect(), scale = r.width / W;
    tip.style.display = "block";
    const left = tx(best) * scale + 14, top = 40;
    tip.style.left = (left + tip.offsetWidth > r.width ? tx(best) * scale - tip.offsetWidth - 14 : left) + "px";
    tip.style.top = top + "px";
  };
  const hide = () => { hair.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); tip.style.display = "none"; };
  hit.addEventListener("pointermove", ev => { const r = svg.getBoundingClientRect(); show((ev.clientX - r.left) * W / r.width); });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("focus", () => show(tx(xs.at(-1))));
  hit.addEventListener("blur", hide);
}

const byVariant = v => D.runs.filter(r => r.variant === v);
function meanCurve(curves) {  // mean over seeds at x values present in every seed (up to the shortest)
  curves = curves.filter(c => c.length);
  if (!curves.length) return [];
  const maps = curves.map(c => new Map(c.map(p => [p[0], p[1]])));
  return curves[0].map(p => p[0]).filter(x => maps.every(mp => mp.has(x)))
    .map(x => { const vs = maps.map(mp => mp.get(x)); return [x, vs.reduce((a, b) => a + b, 0) / vs.length]; });
}
function seriesFor(get, opts = {}) {
  const out = [];
  for (const v of D.variants) {
    const runs = byVariant(v), curves = runs.map(get);
    if (!curves.some(c => c.length)) continue;
    const c = colorOf(v), n = curves.filter(x => x.length).length;
    if (state.seeds === "both" && n > 1)
      for (const cu of curves) out.push({pts: cu, color: c, width: 1, opacity: 0.35});
    out.push({pts: n > 1 ? meanCurve(curves) : curves.find(x => x.length), color: c, width: 2, main: true,
              label: v + (n > 1 ? ` (mean of ${n})` : ""), short: v, marker: opts.marker});
  }
  return out;
}

function render() {
  const M = state.metric;
  document.querySelectorAll(".mname").forEach(e => e.textContent = M);
  const logy = state.logy === "log";
  const maxStep = Math.max(...D.runs.map(r => r.total));
  lineChart($("#c-loss"), seriesFor(r => r.loss), {logy, xlabel: "step", ylabel: "velocity loss", xname: "step ", xdom: [0, maxStep], aria: "Training loss by variant"});
  lineChart($("#c-curve"), seriesFor(r => r.curve[M] || [], {marker: true}), {xlabel: "step", ylabel: M, xname: "step ", xdom: [0, maxStep], marker: true, empty: "No eval yet: the first runs at step 1000.", aria: "Held-out metric during training"});

  // depth: x = K, looped variants; R0 as dashed horizontal reference
  const ds = [];
  let r0 = null;
  for (const v of D.variants) {
    const runs = byVariant(v).filter(r => r.depth.K || r.depth.R0);
    if (!runs.length) continue;
    if (runs[0].depth.R0) {
      const vals = runs.map(r => r.depth.R0[M]).filter(x => x != null);
      if (vals.length) r0 = {v, y: vals.reduce((a, b) => a + b, 0) / vals.length};
      continue;
    }
    const curves = runs.map(r => r.depth.K.map((k, i) => [k, r.depth[M][i]]));
    if (state.seeds === "both" && curves.length > 1) for (const cu of curves) ds.push({pts: cu, color: colorOf(v), width: 1, opacity: 0.35});
    ds.push({pts: meanCurve(curves), color: colorOf(v), width: 2, main: true, marker: true, label: v + (curves.length > 1 ? ` (mean of ${curves.length})` : ""), short: v});
  }
  if (r0) ds.push({pts: [[1, r0.y], [8, r0.y]], color: colorOf(r0.v), width: 2, dash: "5 4", main: true, label: `${r0.v} (fixed depth)`, short: r0.v});
  lineChart($("#c-depth"), ds, {logx: true, xticks: [1, 2, 4, 8], xfmt: v => "K=" + v, xname: "", xlabel: "loops at inference (K)", ylabel: M, aria: "Held-out metric vs loop depth"});

  // compute: per variant, best metric within each budget (mean over seeds of per-seed frontier at shared budgets)
  const budgets = [...new Set(D.runs.flatMap(r => r.grid.map(g => g.evals)))].sort((a, b) => a - b);
  const frontier = r => { let best = Infinity; const out = [];
    for (const b of budgets) { for (const g of r.grid) if (g.evals <= b && g[M] != null && g[M] < best) best = g[M];
      if (isFinite(best)) out.push([b, best]); } return out; };
  lineChart($("#c-grid"), seriesFor(r => r.grid.length ? frontier(r) : []), {logx: true, xlabel: "transformer-block evaluations per action chunk (log)", ylabel: "best " + M, xfmt: String, xname: "≤ ", empty: "Appears when runs finish (final compute grid).", aria: "Best metric within compute budget"});

  lineChart($("#c-gn"), seriesFor(r => r.grad_norm), {w: 420, h: 220, logy: true, xlabel: "step", xname: "step ", xdom: [0, maxStep], endLabels: false});
  lineChart($("#c-lr"), seriesFor(r => r.lr), {w: 420, h: 220, xlabel: "step", xname: "step ", xdom: [0, maxStep], endLabels: false, zero: true});
  lineChart($("#c-bal"), seriesFor(r => r.balance), {w: 420, h: 220, xlabel: "step", xname: "step ", xdom: [0, maxStep], endLabels: false, empty: "No MoE runs."});
  tables();
}

function cell(tr, text, tag = "td") { const c = document.createElement(tag); c.textContent = text; tr.appendChild(c); return c; }
function tables() {
  const M = state.metric;
  const p = $("#progress"); p.textContent = "";
  let tr = document.createElement("tr"); ["run", "step", "of", "progress", "status"].forEach(h => cell(tr, h, "th")); p.appendChild(tr);
  for (const r of D.runs) {
    tr = document.createElement("tr");
    cell(tr, r.name); cell(tr, (r.done ? r.total : r.step).toLocaleString()); cell(tr, r.total.toLocaleString());
    const c = cell(tr, ""), bar = document.createElement("div"), fill = document.createElement("div");
    bar.className = "bar"; fill.style.width = Math.min(100, 100 * (r.done ? 1 : r.step / r.total)) + "%";
    fill.style.background = colorOf(r.variant); bar.appendChild(fill); c.appendChild(bar);
    cell(tr, r.done ? "finished" : "training"); p.appendChild(tr);
  }

  const f = $("#final"); f.textContent = "";
  tr = document.createElement("tr"); ["variant", "n", "unique params", "active params", ...D.metrics].forEach(h => cell(tr, h, "th")); f.appendChild(tr);
  for (const v of D.variants) {
    const runs = byVariant(v).filter(r => r.done);
    if (!runs.length) continue;
    tr = document.createElement("tr"); cell(tr, v); cell(tr, runs.length);
    cell(tr, (runs[0].params?.unique / 1e6).toFixed(1) + "M"); cell(tr, (runs[0].params?.active_per_token / 1e6).toFixed(1) + "M");
    for (const m of D.metrics) {
      const vals = runs.map(r => r.curve[m].at(-1)?.[1]).filter(x => x != null);
      const mu = vals.reduce((a, b) => a + b, 0) / vals.length;
      const sd = vals.length > 1 ? Math.sqrt(vals.reduce((a, b) => a + (b - mu) ** 2, 0) / (vals.length - 1)) : null;
      const c = cell(tr, fmt(mu) + (sd != null ? ` ± ${fmt(sd)}` : ""));
      if (m === M) c.style.fontWeight = "600";
    }
    f.appendChild(tr);
  }
  if (f.rows.length === 1) { tr = document.createElement("tr"); const c = cell(tr, "No finished runs yet."); c.colSpan = 4 + D.metrics.length; f.appendChild(tr); }

  const t = $("#table"); t.textContent = "";
  tr = document.createElement("tr"); ["run", "eval step", ...D.metrics].forEach(h => cell(tr, h, "th")); t.appendChild(tr);
  for (const r of D.runs) {
    tr = document.createElement("tr"); cell(tr, r.name); cell(tr, r.eval_at ?? "–");
    for (const m of D.metrics) cell(tr, fmt(r.curve[m].at(-1)?.[1]));
    t.appendChild(tr);
  }
}

$("#ttl").textContent = D.title;
document.querySelectorAll(".rootname").forEach(e => e.textContent = "runs/" + D.title);
$("#meta").textContent = `${D.runs.length} runs · ${D.runs.filter(r => r.done).length} finished · variants: ${D.variants.join(", ")}`;
for (const m of D.metrics) { const o = document.createElement("option"); o.value = o.textContent = m; $("#metric").appendChild(o); }
$("#metric").onchange = e => { state.metric = e.target.value; render(); };
$("#seeds").onchange = e => { state.seeds = e.target.value; render(); };
$("#logy").onchange = e => { state.logy = e.target.value; render(); };
$("#theme").onclick = () => { const r = document.documentElement, dark = r.dataset.theme === "dark" ||
  (!r.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches); r.dataset.theme = dark ? "light" : "dark"; };
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
