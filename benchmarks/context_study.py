"""Forecast study part 2 (Phase 4 leftovers): long context, length extrapolation, channel generalisation, `small` preset.

  OMP_NUM_THREADS=2 python -m benchmarks.context_study train --ctx 512     # one matched-token training run (own process)
  OMP_NUM_THREADS=2 python -m benchmarks.context_study extrap              # trained-at-L x eval-at-L' x rope variants
  OMP_NUM_THREADS=2 python -m benchmarks.context_study bench               # forward cost 512..8192 (no training)
  OMP_NUM_THREADS=2 python -m benchmarks.context_study channels            # C=3 models on other channel order/count
  OMP_NUM_THREADS=2 python -m benchmarks.context_study preset --name small # nano/micro/small
  python -m benchmarks.context_study report

Everything is cached as JSON under docs/results/forecast_p2/. Helpers that are default-off utilities (no model change):
``window_context`` (clamp a context to the trained length), ``set_rope_base`` / ``ntk_base`` (inference-time RoPE base
scaling), ``forecast_channels`` (run a C-channel model on any channel count / order)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import resource
import sys
import time

import torch

from benchmarks import evaluate as E
from benchmarks import forecast_study as FS

P2 = os.path.join(FS.ROOT, "forecast_p2")
TOKENS = 1500 * 32 * 128          # matched token budget: the a_vicreg recipe (1500 steps x batch 32 x ctx 128)
CTXS = (128, 512, 1024, 2048)


# --------------------------------------------------------------------------------------- default-off helpers
def window_context(ctx: torch.Tensor, max_len: int, patch_len: int = 32) -> torch.Tensor:
    """Clamp a (B,T,C) context to its most recent ``max_len`` steps (rounded down to whole patches).
    Contexts at or below the limit are returned unchanged."""
    max_len = max(patch_len, (max_len // patch_len) * patch_len)
    return ctx if ctx.shape[1] <= max_len else ctx[:, -max_len:]


def ntk_base(base: float, head_dim: int, scale: float) -> float:
    """NTK-aware RoPE base for a context ``scale`` times longer than trained: base * scale^(d/(d-2))."""
    return base * scale ** (head_dim / (head_dim - 2))


def set_rope_base(model, base: float) -> float:
    """Set the RoPE base of every temporal attention layer (inference-time; returns the previous base)."""
    old = None
    for m in model.modules():
        if hasattr(m, "rope_base") and getattr(m, "use_rope", False):
            old = m.rope_base if old is None else old
            m.rope_base = float(base)
    return old


@torch.no_grad()
def forecast_channels(model, ctx: torch.Tensor, horizon_steps: int, order=None) -> torch.Tensor:
    """Forecast ``ctx`` (B,T,C') with a model trained on C channels, for any C' (and optional channel ``order``).
    C' < C: missing channels are filled by repeating the supplied ones (the model sees C real-looking series);
    C' > C: channels are processed in groups of C (cross-channel attention only inside a group).
    Returns (B,H,C',Q) in the order of ``ctx``. Not part of the model: the encoder's ``chan_embed`` is (C,d)."""
    C = model.cfg.channels
    Cp = ctx.shape[-1]
    idx = list(range(Cp)) if order is None else list(order)
    x = ctx[..., idx]
    outs = []
    for a in range(0, Cp, C):
        grp = list(range(a, min(a + C, Cp)))
        sel = [grp[i % len(grp)] for i in range(C)]
        outs.append(model.forecast(x[..., sel], horizon_steps)[:, :, : len(grp)])
    q = torch.cat(outs, 2)
    return q[:, :, torch.argsort(torch.as_tensor(idx))]


# --------------------------------------------------------------------------------------- shared eval pieces
def paired_batch(cfg, seeds, episodes, horizon_patches=4, long_len=2048):
    """One ``long_len`` context + future per episode; shorter contexts are its suffix (identical truth)."""
    c = dataclasses.replace(cfg, context_len=long_len)
    return E.forecast_batch(c, seeds, episodes, horizon_patches)


def score(model, ctx, truth, H, order=None):
    P = model.cfg.patch_len
    q = forecast_channels(model, ctx, H * P, order) if ctx.shape[-1] != model.cfg.channels or order else model.forecast(ctx, H * P)
    tau = torch.tensor(model.cfg.quantiles).view(-1)
    pin = float(E._pinball_elem(truth, q, tau).mean())
    m = E.forecast_metrics(truth, q, model.cfg.quantiles)
    return {"pinball": pin, "cov10": m["cov10"], "cov50": m["cov50"], "cov90": m["cov90"], "cov80": m["cov80"],
            "width80": m["width80"]}


def ckpt(name):
    return os.path.join("/tmp/zemlya_runs", "fc_" + name, "zemlya.pt")


# --------------------------------------------------------------------------------------- commands
def run_train(L, steps=1500, preset="nano", name=None, batch=None, **kw):
    batch = batch or max(1, TOKENS // (steps * L))
    name = name or f"ctx{L}_b{batch}_s{steps}"
    os.makedirs(P2, exist_ok=True)
    FS.RUNS = P2
    t0 = time.time()
    res = FS.run(name, context_len=L, steps=steps, batch_size=batch, preset=preset, **kw)
    path = os.path.join(P2, f"{name}.json")
    res = json.load(open(path))
    res["args"]["batch_size"] = batch
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["tokens"] = steps * batch * L
    json.dump(res, open(path, "w"), indent=1)
    print(f"[ctx] {name} wall {time.time() - t0:.0f}s rss {res['peak_rss_mb']:.0f}MB", flush=True)
    return name


def run_extrap(episodes=64):
    from zemlya.inference import load
    out = os.path.join(P2, "extrap.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    for name in sorted(os.listdir(P2)):
        if not name.startswith("ctx") or not name.endswith(".json"):
            continue
        name = name[:-5]
        r = json.load(open(os.path.join(P2, name + ".json")))
        Lt = r["args"]["context_len"]
        model = load(ckpt(name))
        hd = model.cfg.d_model // model.cfg.n_heads
        base0 = model.cfg.rope_base
        ctx, truth, H = paired_batch(model.cfg, FS.EVAL_SEEDS, episodes)
        P = model.cfg.patch_len
        for Le in (128, 256, 512, 1024, 2048):
            x = ctx[:, -Le:]
            variants = {"default": (x, base0), "window": (window_context(x, Lt, P), base0)}
            if Le > Lt:
                for tag, b in (("ntk", ntk_base(base0, hd, Le / Lt)), ("base1e6", 1e6), ("base1e5", 1e5)):
                    variants[tag] = (x, b)
            for tag, (xx, b) in variants.items():
                key = f"{name}|{Le}|{tag}"
                if key in res:
                    continue
                set_rope_base(model, b)
                res[key] = score(model, xx, truth, H)
                set_rope_base(model, base0)
                print(key, f"{res[key]['pinball']:.4f} cov80 {res[key]['cov80']:.3f}", flush=True)
                json.dump(res, open(out, "w"), indent=1)
    return res


def run_bench():
    """Cost of one forward (encode+forecast, nano, random weights) and one train-like fwd+bwd, per context length."""
    import subprocess
    out = os.path.join(P2, "bench.json")
    res = {}
    for L in (128, 512, 1024, 2048, 4096, 8192):
        p = subprocess.run([sys.executable, "-m", "benchmarks.context_study", "_bench1", "--ctx", str(L)],
                           capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2"})
        res[str(L)] = json.loads(p.stdout.strip().splitlines()[-1])
        print(L, res[str(L)], flush=True)
    json.dump(res, open(out, "w"), indent=1)


def bench1(L):
    from zemlya.config import ZemlyaConfig
    from zemlya.model import Zemlya
    torch.set_num_threads(2)
    cfg = ZemlyaConfig.preset("nano", channels=1, context_len=L)
    m = Zemlya(cfg).eval()
    out = {}
    for B in (1, 8):
        x = torch.randn(B, L, 1)
        m.forecast(x, 128)
        t0 = time.time()
        n = 3
        for _ in range(n):
            m.forecast(x, 128)
        out[f"fwd_ms_b{B}"] = (time.time() - t0) / n * 1000
    out["rss_fwd_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def run_channels(episodes=64):
    from zemlya.inference import load
    out = os.path.join(P2, "channels.json")
    res = {}
    for name in ("c_every1", "c_every2", "c_off"):
        model = load(ckpt(name))
        P = model.cfg.patch_len
        r = {}
        # what happens with the raw model on a different channel count
        for Cp in (1, 2, 4):
            ctx, truth, H = E.forecast_batch(dataclasses.replace(model.cfg, channels=Cp), FS.EVAL_SEEDS,
                                             episodes, 4)
            try:
                q = model.forecast(ctx, H * P)
                r[f"raw_C{Cp}"] = f"ok shape {tuple(q.shape)}"
            except Exception as e:  # noqa: BLE001 - recording the exact failure is the point
                r[f"raw_C{Cp}"] = f"{type(e).__name__}: {str(e)[:120]}"
            r[f"adapter_C{Cp}"] = score(model, ctx, truth, H, order=list(range(Cp)))
        ctx, truth, H = E.forecast_batch(model.cfg, FS.EVAL_SEEDS, episodes, 4)
        r["same_C3"] = score(model, ctx, truth, H)
        for tag, order in (("perm_201", [2, 0, 1]), ("perm_210", [2, 1, 0])):
            r[tag] = score(model, ctx, truth, H, order=order)
        sub = ctx[..., [2, 0]]                                     # subset + reorder; truth restricted the same way
        r["subset_20"] = score(model, sub, truth[..., [2, 0]], H, order=[0, 1])
        r["pinball_ref_C3_on_same_cols"] = None
        res[name] = r
        print(name, json.dumps({k: (v if isinstance(v, str) else round(v["pinball"], 4)) for k, v in r.items() if v}),
              flush=True)
    json.dump(res, open(out, "w"), indent=1)


def run_preset(name, steps, preset, batch=32):
    os.makedirs(P2, exist_ok=True)
    FS.RUNS = P2
    FS.run(name, context_len=128, steps=steps, batch_size=batch, preset=preset)
    path = os.path.join(P2, f"{name}.json")
    res = json.load(open(path))
    res["args"]["batch_size"] = batch
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump(res, open(path, "w"), indent=1)


def report():
    L = []
    rows = [json.load(open(os.path.join(P2, f))) for f in sorted(os.listdir(P2))
            if f.endswith(".json") and f not in ("extrap.json", "bench.json", "channels.json")]
    L += ["| run | preset | params | ctx | batch | steps | tokens (M steps) | pinball | CRPS~ | cov10 | cov50 | cov90 | cov80 | width80 | train s | peak RSS MB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f, a = r["forecast"], r["args"]
        L.append(f"| {r['name']} | {a.get('preset', 'nano')} | {r['params'] / 1e6:.1f}M | {a['context_len']} | "
                 f"{a.get('batch_size')} | {a['steps']} | {r.get('tokens', a['steps'] * a.get('batch_size', 32) * a['context_len']) / 1e6:.2f} | "
                 f"{f['pinball']:.4f} | {f['crps']:.4f} | {f['cov10']:.3f} | {f['cov50']:.3f} | {f['cov90']:.3f} | "
                 f"{f['cov80']:.3f} | {f['width80']:.3f} | {r['train_s']:.0f} | {r.get('peak_rss_mb', float('nan')):.0f} |")
    for fn, title in (("extrap.json", "extrapolation"), ("bench.json", "bench"), ("channels.json", "channels")):
        p = os.path.join(P2, fn)
        if os.path.exists(p):
            d = json.load(open(p))
            L += ["", f"{title}:", "```", json.dumps(d, indent=1)[:6000], "```"]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--preset", default="nano")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if a.cmd == "train":
        run_train(a.ctx, a.steps, a.preset, a.name, a.batch)
    elif a.cmd == "extrap":
        run_extrap()
    elif a.cmd == "bench":
        run_bench()
    elif a.cmd == "_bench1":
        print(json.dumps(bench1(a.ctx)))
    elif a.cmd == "channels":
        run_channels()
    elif a.cmd == "preset":
        run_preset(a.name, a.steps, a.preset, a.batch or 32)
    elif a.cmd == "report":
        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
