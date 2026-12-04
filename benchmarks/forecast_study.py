"""Forecast-quality studies (Phase 4): regularizer, gradient into the latent, variate attention, context, scale.

  OMP_NUM_THREADS=2 python -m benchmarks.forecast_study --study a            # one study (a..e) or 'all'
  OMP_NUM_THREADS=2 python -m benchmarks.forecast_study --report             # rebuild the markdown tables

Each run trains a model on the *passive* ``forecast`` task (reward/value/policy losses are switched off so that
only the JEPA latent loss, regulariser and the quantile forecast head are trained), then evaluates held-out
episodes (env seeds 100+, disjoint from the training data) with ``benchmarks.evaluate.forecast_metrics`` and
the latent collapse statistics of ``zemlya.training.diagnostics``. Results are cached per run in
docs/results/forecast_runs/<name>.json (delete a file to re-run it)."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch

from benchmarks import evaluate as E
from benchmarks.envs import make_env

CACHE = "/tmp/zemlya_cache"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results")
RUNS = os.path.join(ROOT, "forecast_runs")
PASSIVE = dict(w_reward=0.0, w_value=0.0, w_policy=0.0)
EVAL_SEEDS = (100, 101, 102, 103)


def dataset(channels, context_len, size=8000, horizon_patches=4, seed=0):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"fc_C{channels}_n{size}_c{context_len}_h{horizon_patches}_s{seed}.npz")
    if not os.path.exists(path):
        t0 = time.time()
        ds = make_env("forecast", 32, channels).make_dataset(size, context_len, horizon_patches, 32, seed)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **{k: v.numpy() for k, v in ds.d.items()})
        os.replace(tmp, path)
        print(f"[data] {path} {time.time() - t0:.0f}s", flush=True)
    return path


def n_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("target"))


def train(name, channels=1, context_len=128, steps=1500, batch_size=32, preset="nano", seed=0, **overrides):
    from zemlya.config import ZemlyaConfig
    from zemlya.training.loop import main as train_main
    out = os.path.join("/tmp/zemlya_runs", "fc_" + name)
    os.makedirs(out, exist_ok=True)
    cfg = ZemlyaConfig.preset(preset, channels=channels, context_len=context_len, **{**PASSIVE, **overrides})
    cfg.to_json(os.path.join(out, "config_in.json"))
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        train_main(["--config", os.path.join(out, "config_in.json"), "--npz", dataset(channels, context_len),
                    "--steps", str(steps), "--batch-size", str(batch_size), "--horizon-patches", "4", "--out", out,
                    "--val-frac", "0.05", "--eval-every", str(steps), "--log-every", str(max(1, steps // 5)),
                    "--seed", str(seed), "--device", "cpu"])
    log = buf.getvalue()
    open(os.path.join(out, "train.log"), "w").write(log)
    val = {}
    for ln in log.splitlines():
        if ln.startswith("[val]"):
            val = {k: float(v) for k, v in re.findall(r"val_(\w+) (-?[\d.]+(?:e[-+]?\d+)?|nan|inf)", ln.split("|")[0])}
    return os.path.join(out, "zemlya.pt"), time.time() - t0, val


@torch.no_grad()
def collapse(model, ctx):
    from zemlya.training.diagnostics import latent_stats
    z, _ = model.encode(ctx)
    zh = model.imagine(z, ctx.new_zeros(ctx.shape[0], 4, model.cfg.action_dim))
    return {"enc": latent_stats(z), "pred": latent_stats(zh)}


def run(name, episodes=64, force=False, **kw):
    """Train + evaluate one configuration (cached). ``kw`` -> train(); returns the result dict."""
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{name}.json")
    if os.path.exists(path) and not force:
        return json.load(open(path))
    from zemlya.inference import load
    ckpt, tsec, val = train(name, **kw)
    model = load(ckpt)
    cfg = model.cfg
    res = {"name": name, "args": {k: v for k, v in kw.items()}, "params": n_params(model), "train_s": tsec, "val": val,
           "forecast": E.run_forecast(model, EVAL_SEEDS, episodes, 4)}
    ctx, _, _ = E.forecast_batch(cfg, EVAL_SEEDS, episodes, 4)
    res["collapse"] = collapse(model, ctx)
    if cfg.channels > 1:
        perm = [2, 0, 1]
        res["forecast_perm"] = E.run_forecast(model, EVAL_SEEDS, episodes, 4, channel_perm=perm)
    json.dump(res, open(path, "w"), indent=1)
    f = res["forecast"]
    print(f"[run] {name}: params {res['params'] / 1e6:.2f}M train {tsec:.0f}s pinball {f['pinball']:.4f} "
          f"cov10/50/90 {f['cov10']:.3f}/{f['cov50']:.3f}/{f['cov90']:.3f} cov80 {f['cov80']:.3f} "
          f"erank {res['collapse']['enc']['effective_rank']:.1f}", flush=True)
    return res


def long_context_eval(name, ctx_len, episodes=64):
    """Evaluate the model trained as ``name`` at a different context length (same weights, RoPE extrapolation)."""
    from zemlya.inference import load
    path = os.path.join(RUNS, f"{name}_ctx{ctx_len}.json")
    if os.path.exists(path):
        return json.load(open(path))
    model = load(os.path.join("/tmp/zemlya_runs", "fc_" + name, "zemlya.pt"))
    model.cfg.context_len = ctx_len
    res = E.run_forecast(model, EVAL_SEEDS, episodes, 4)
    json.dump(res, open(path, "w"), indent=1)
    return res


# a_vicreg is the shared baseline (nano, C=1, ctx 128, 1500 steps, vicreg, decision_latent "detach").
STUDIES = {
    "a": [("a_vicreg", dict(regularizer="vicreg")), ("a_sigreg", dict(regularizer="sigreg"))],
    "b": [("b_full", dict(decision_latent="full")), ("b_predictor", dict(decision_latent="predictor"))],
    "c": [("c_every1", dict(channels=3, variate_every=1)), ("c_every2", dict(channels=3, variate_every=2)),
          ("c_off", dict(channels=3, variate_every=1000))],
    "d": [("d_ctx128_s600", dict(context_len=128, steps=600)), ("d_ctx512_s600", dict(context_len=512, steps=600))],
    "s": [("s1_vicreg", dict(regularizer="vicreg", seed=1)), ("s1_sigreg", dict(regularizer="sigreg", seed=1)),
          ("s1_full", dict(decision_latent="full", seed=1))],      # second training seed for the key claims
    "e": [("e_micro_s600", dict(preset="micro", steps=600))],
}


def report():
    """Markdown tables of every cached run (printed; docs/results/forecast_study.md embeds them)."""
    rows = [json.load(open(os.path.join(RUNS, f))) for f in sorted(os.listdir(RUNS)) if not re.search(r"_ctx\d+\.json", f)]
    L = ["| run | params | steps | ctx | pinball | CRPS~ | cov10 | cov50 | cov90 | cov80 | width80 | cross | enc std | enc erank | pred erank | train s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f, c = r["forecast"], r["collapse"]
        a = r["args"]
        L.append(f"| {r['name']} | {r['params'] / 1e6:.1f}M | {a.get('steps')} | {a.get('context_len', 128)} | "
                 f"{f['pinball']:.4f} | {f['crps']:.4f} | {f['cov10']:.3f} | {f['cov50']:.3f} | {f['cov90']:.3f} | "
                 f"{f['cov80']:.3f} | {f['width80']:.3f} | {f['crossing']:.3f} | {c['enc']['std_mean']:.3f} | "
                 f"{c['enc']['effective_rank']:.1f} | {c['pred']['effective_rank']:.1f} | {r['train_s']:.0f} |")
    L += ["", "Per-patch pinball (horizon bucket 1..4, 32 steps each):", "", "| run | p1 | p2 | p3 | p4 | cov80 p1..p4 |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        b = r["forecast"]["buckets"]
        L.append(f"| {r['name']} | " + " | ".join(f"{x['pinball']:.4f}" for x in b) + " | "
                 + " / ".join(f"{x['cov80']:.2f}" for x in b) + " |")
    L += ["", "Channel-permutation test (C=3; permute channels [2,0,1] at test time):", "",
          "| run | pinball | pinball permuted | cov80 | cov80 permuted |", "|---|---|---|---|---|"]
    for r in rows:
        if "forecast_perm" in r:
            f, g = r["forecast"], r["forecast_perm"]
            L.append(f"| {r['name']} | {f['pinball']:.4f} | {g['pinball']:.4f} | {f['cov80']:.3f} | {g['cov80']:.3f} |")
    for f in sorted(os.listdir(RUNS)):
        if re.search(r"_ctx\d+\.json", f):
            g = json.load(open(os.path.join(RUNS, f)))
            L.append(f"\n{f[:-5]}: pinball {g['pinball']:.4f}, cov80 {g['cov80']:.3f}, width80 {g['width80']:.3f}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="all")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--only", default=None, help="run only this run name")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        print(report())
        return 0
    torch.set_num_threads(2)
    keys = list(STUDIES) if a.study == "all" else a.study.split(",")
    for k in keys:
        for name, kw in STUDIES[k]:
            if a.only and a.only != name:
                continue
            kw = dict(kw)
            kw["steps"] = kw.get("steps", a.steps)
            run(name, force=a.force, **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
