"""Closed-loop + forecasting evaluation with paired seeds and bootstrap CIs.
   python -m benchmarks.evaluate --ckpt runs/zemlya/zemlya.pt --tasks all --seeds 4 --episodes 32 --out-json res.json
Every policy sees the *same* episodes (env process noise is independent of the policy); we report mean cost,
a 95% bootstrap CI over episodes, and the paired difference vs the zero-action policy (negative = better)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from benchmarks.envs import TASKS, make_env

POLICIES = ("zero", "random", "behaviour", "policy", "plan", "auto")


def boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def make_policy(name, model, seed, horizon, pessimism=1.0, action_cost=0.0, num_samples=128, iters=3, unc=0.05):
    """Returns f(env) -> action (n, A); with ``cfg.actions_per_patch`` k > 1: the first patch's k actions (n, k, A)
    (open loop over the patch; 'behaviour' is a closed-loop callable re-evaluated every patch_len/k steps)."""
    rng = np.random.default_rng([seed, 99])
    plan_kw = dict(horizon_patches=horizon, num_samples=num_samples, iters=iters, pessimism=pessimism, action_cost=action_cost)
    T = model.cfg.context_len if model is not None else None
    k = model.cfg.actions_per_patch if model is not None else 1
    ca = (lambda e: {"ctx_actions": e.obs_actions(T)}) if (model is not None and model.cfg.action_in_context) else (lambda e: {})   # noqa: E731
    first = (lambda o: o["action"].numpy()) if k == 1 else (lambda o: o["plan"][:, :k].numpy())   # noqa: E731
    if name == "zero":
        return lambda e: np.zeros((e.n, e.A)) if k == 1 else np.zeros((e.n, k, e.A))
    if name == "random":
        return lambda e: rng.uniform(-1, 1, (e.n, e.A) if k == 1 else (e.n, k, e.A))
    if name == "behaviour":
        return (lambda e: e.behaviour(e.x[-1])) if k == 1 else (lambda e: e.behaviour)
    if name == "policy":
        return lambda e: first(model.decide(e.obs(T), mode="policy", horizon_patches=horizon, **ca(e)))
    if name == "plan":
        return lambda e: first(model.decide(e.obs(T), mode="plan", **plan_kw, **ca(e)))
    if name == "auto":
        return lambda e: first(model.decide(e.obs(T), mode="auto", uncertainty_threshold=unc, **plan_kw, **ca(e)))
    raise KeyError(name)


def run_control(model, task, policies=POLICIES, seeds=(0,), episodes=32, steps=6, shock=2.0, horizon=None, **kw):
    """-> {policy: per-episode mean cost array (len(seeds)*episodes,)}, pairing = same index."""
    cfg, P = model.cfg, model.cfg.patch_len
    out = {}
    for name in policies:
        costs = []
        for s in seeds:
            env = make_env(task, P, k=cfg.actions_per_patch)
            env.reset(episodes, s, cfg.context_len, shock)
            torch.manual_seed(s)                                   # planner sampling is deterministic too
            f = make_policy(name, model, s, horizon or env.horizon, **kw)
            c = np.zeros(episodes)
            for _ in range(steps):
                c += env.step(f(env))
            costs.append(c / steps)
        out[name] = np.concatenate(costs)
    return out


def summarize(costs, ref="zero"):
    rows = {}
    for name, c in costs.items():
        row = {"mean": float(c.mean()), "ci": boot_ci(c), "n": len(c)}
        if ref in costs:
            d = c - costs[ref]
            row.update(diff=float(d.mean()), diff_ci=boot_ci(d))
        rows[name] = row
    return rows


def _pinball_elem(truth, q, tau):
    """truth:(N,T,C) q:(N,T,C,Q) tau:(Q,) -> elementwise pinball (N,T,C,Q)."""
    err = truth.unsqueeze(-1) - q
    return torch.maximum(tau * err, (tau - 1) * err)


def forecast_metrics(truth, q, quantiles, bucket_steps=None):
    """Probabilistic forecast metrics from quantile predictions (all in the units of ``truth``).

    truth:(N,T,C)  q:(N,T,C,Q) at ``quantiles`` (ascending).  Returns a dict with
      pinball      mean pinball loss over all quantile levels;  crps ~= 2 * pinball (the CRPS is
                   2 * integral of the pinball loss over tau, approximated by the mean over the levels)
      cov{10,50,90} fraction of truth <= the 0.1/0.5/0.9 quantile (nominal 0.1/0.5/0.9)
      cov80, width80 empirical coverage and mean width of the central 80% interval [q10, q90]
      crossing     fraction of adjacent quantile pairs with q[i] > q[i+1] (0 for a monotone head)
      buckets      the same pinball/crps/cov/width per ``bucket_steps`` window of the horizon (default: one)
    """
    tau = torch.tensor(quantiles, dtype=q.dtype).view(-1)
    pin_e = _pinball_elem(truth, q, tau)
    qs = list(quantiles)

    def block(sl):
        t, qq, pe = truth[:, sl], q[:, sl], pin_e[:, sl]
        out = {"pinball": float(pe.mean()), "crps": float(2 * pe.mean())}
        for p in (0.1, 0.5, 0.9):
            if p in qs:
                out[f"cov{int(p * 100)}"] = float((t <= qq[..., qs.index(p)]).float().mean())
        if 0.1 in qs and 0.9 in qs:
            lo, hi = qq[..., qs.index(0.1)], qq[..., qs.index(0.9)]
            out["cov80"] = float(((t >= lo) & (t <= hi)).float().mean())
            out["width80"] = float((hi - lo).mean())
        return out

    res = block(slice(None))
    res["crossing"] = float((q[..., 1:] < q[..., :-1]).float().mean()) if q.shape[-1] > 1 else 0.0
    T = truth.shape[1]
    step = bucket_steps or T
    res["buckets"] = [{"steps": [a, min(a + step, T)], **block(slice(a, a + step))} for a in range(0, T, step)]
    return res


def forecast_batch(cfg, seeds=(0,), episodes=32, horizon_patches=4):
    """Context (N,L,C) and ground-truth future (N,H*P,C) of the forecast task (paired across models)."""
    P = cfg.patch_len
    H = min(horizon_patches, cfg.max_horizon_patches)
    ctx_l, truth_l = [], []
    for s in seeds:
        env = make_env("forecast", P, cfg.channels)
        env.reset(episodes, s, cfg.context_len)
        ctx = env.obs(cfg.context_len)
        for _ in range(H):
            env.step(np.zeros((episodes, env.A)))
        ctx_l.append(ctx)
        truth_l.append(torch.tensor(np.stack(env.x[-H * P:], 1), dtype=torch.float32))
    return torch.cat(ctx_l), torch.cat(truth_l), H


def run_forecast(model, seeds=(0,), episodes=32, horizon_patches=4, qs=(0.1, 0.5, 0.9), channel_perm=None):
    """Pinball loss (mean over all model quantiles, original units), coverage at 10/50/90, 80% interval
    coverage/width, CRPS approximation, crossing rate, and per-patch-bucket versions (``buckets``).
    ``channel_perm``: permute the channel order of the context at test time (and un-permute the forecast)."""
    cfg, P = model.cfg, model.cfg.patch_len
    ctx, truth, H = forecast_batch(cfg, seeds, episodes, horizon_patches)
    if channel_perm is not None:
        perm = torch.as_tensor(channel_perm)
        q = model.forecast(ctx[..., perm], H * P)[:, :, torch.argsort(perm)]
    else:
        q = model.forecast(ctx, H * P)                              # (N, H*P, C, Q)
    tau = torch.tensor(cfg.quantiles).view(1, 1, 1, -1)
    pin = _pinball_elem(truth, q, tau.view(-1)).mean((1, 2, 3)).numpy()       # per episode
    m = forecast_metrics(truth, q, cfg.quantiles, bucket_steps=P)
    cov = {f"cov{int(p * 100)}": m[f"cov{int(p * 100)}"] for p in qs if p in cfg.quantiles}
    return {"pinball": float(pin.mean()), "pinball_ci": boot_ci(pin), "n": len(pin), "horizon_steps": H * P,
            **cov, "crps": m["crps"], "cov80": m.get("cov80"), "width80": m.get("width80"),
            "crossing": m["crossing"], "buckets": m["buckets"]}


def to_markdown(results):
    L = []
    for task, res in results.items():
        if task == "forecast":
            L += ["### forecast (pinball loss, lower better; nominal coverage 0.10/0.50/0.90)", "",
                  "| pinball | 95% CI | cov10 | cov50 | cov90 | n |", "|---|---|---|---|---|---|",
                  f"| {res['pinball']:.4f} | [{res['pinball_ci'][0]:.4f}, {res['pinball_ci'][1]:.4f}] | "
                  f"{res.get('cov10', float('nan')):.3f} | {res.get('cov50', float('nan')):.3f} | "
                  f"{res.get('cov90', float('nan')):.3f} | {res['n']} |", "",
                  f"CRPS~{res['crps']:.4f}, cov80 {res['cov80']:.3f}, width80 {res['width80']:.3f}, "
                  f"crossing {res['crossing']:.4f}", ""]
            continue
        L += [f"### {task} (mean cost, lower better)", "",
              "| policy | mean cost | 95% CI | diff vs zero | 95% CI |", "|---|---|---|---|---|"]
        for name, r in res.items():
            d = f"{r['diff']:+.4f} | [{r['diff_ci'][0]:+.4f}, {r['diff_ci'][1]:+.4f}]" if "diff" in r else "- | -"
            L.append(f"| {name} | {r['mean']:.4f} | [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] | {d} |")
        L.append("")
    return "\n".join(L)


def evaluate(model, tasks, policies=POLICIES, seeds=(0,), episodes=32, steps=6, shock=2.0, horizon=None,
             forecast_horizon=4, **kw):
    cfg, res, skipped = model.cfg, {}, {}
    for t in tasks:
        if t == "forecast":
            res[t] = run_forecast(model, seeds, episodes, forecast_horizon)
            continue
        env = make_env(t, cfg.patch_len)
        if (env.C, env.A) != (cfg.channels, cfg.action_dim):
            skipped[t] = f"needs channels={env.C}, action_dim={env.A}; ckpt has {cfg.channels}, {cfg.action_dim}"
            continue
        res[t] = summarize(run_control(model, t, policies, seeds, episodes, steps, shock, horizon, **kw))
    return res, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/zemlya/zemlya.pt")
    ap.add_argument("--tasks", default="all", help="comma list of %s or 'all'" % ",".join(TASKS))
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--episodes", type=int, default=64, help="episodes per seed")
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds (episode batches)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6, help="decision steps (patches) per episode")
    ap.add_argument("--shock", type=float, default=2.0, help="state disturbance at decision time")
    ap.add_argument("--horizon", type=int, default=None, help="planning horizon in patches (default: per task)")
    ap.add_argument("--forecast-horizon", type=int, default=4)
    ap.add_argument("--pessimism", type=float, default=1.0)
    ap.add_argument("--action-cost", type=float, default=0.0)
    ap.add_argument("--num-samples", type=int, default=128)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args(argv)

    from zemlya.inference import load
    model = load(a.ckpt)
    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    seeds = range(a.seed0, a.seed0 + a.seeds)
    res, skipped = evaluate(model, tasks, a.policies.split(","), seeds, a.episodes, a.steps, a.shock, a.horizon,
                            a.forecast_horizon, pessimism=a.pessimism, action_cost=a.action_cost,
                            num_samples=a.num_samples, iters=a.iters)
    md = to_markdown(res) + "".join(f"\n(skipped {t}: {m})" for t, m in skipped.items())
    print(md)
    if a.out_md:
        open(a.out_md, "w").write(md + "\n")
    if a.out_json:
        json.dump({"ckpt": a.ckpt, "args": vars(a), "config": model.cfg.to_dict(), "results": res, "skipped": skipped},
                  open(a.out_json, "w"), indent=2)
    return res


if __name__ == "__main__":
    main()
