"""Planner-only ablation on a trained checkpoint, paired against the stored policy/zero costs of the baseline run.

  OMP_NUM_THREADS=2 python -m benchmarks.sweep_planner --task linear --ckpt /tmp/zemlya_runs/baseline_linear/zemlya.pt \
      --base docs/results/baseline_linear.json --out docs/results/planner_sweep_linear.json --set stage1

Variants are dicts of Zemlya.plan kwargs (merged over horizon_patches=4, num_samples=128, iters=3). Costs of the
non-plan policies are read from the baseline JSON (same eval seeds/episodes -> identical pairing). Results are
appended to --out after every variant so a long sweep can be resumed (finished variants are skipped)."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from benchmarks import evaluate as E
from benchmarks.compare import verdict
from benchmarks.envs import make_env

BASE = dict(horizon_patches=4, num_samples=128, iters=3, pessimism=1.0)
SETS = {
    "stage1": {
        "cem_default": {},
        "pess0": dict(pessimism=0.0), "pess4": dict(pessimism=4.0),
        "h1": dict(horizon_patches=1), "h2": dict(horizon_patches=2),
        "novalue": dict(value_weight=0.0), "novalue_h2": dict(value_weight=0.0, horizon_patches=2),
        "prior1": dict(policy_prior_weight=1.0), "prior10": dict(policy_prior_weight=10.0),
        "dev0.1": dict(max_deviation=0.1), "dev0.3": dict(max_deviation=0.3),
        "safe0.2": dict(safe_margin=0.2), "safe1.0": dict(safe_margin=1.0),
        "light_s16i1": dict(num_samples=16, iters=1),
        "polsamp32": dict(policy_samples=32),
    },
    "stage2": {},
}


def run_variant(model, task, kw, seeds, episodes, steps=6, shock=2.0):
    cfg, P = model.cfg, model.cfg.patch_len
    T, out, n_dev, n_calls = cfg.context_len, [], 0.0, 0
    for s in seeds:
        env = make_env(task, P)
        env.reset(episodes, s, T, shock)
        torch.manual_seed(s)
        c = np.zeros(episodes)
        for _ in range(steps):
            o = env.obs(T)
            d = model.decide(o, mode="plan", **{**BASE, **kw})
            pa = model.decide(o, mode="policy", horizon_patches=BASE["horizon_patches"])["action"]
            n_dev += float((d["action"] - pa).abs().mean())
            n_calls += 1
            c += env.step(d["action"].numpy())
        out.append(c / steps)
    return np.concatenate(out), n_dev / n_calls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="stage1")
    ap.add_argument("--variants", default=None, help="comma list; or JSON file path with {name: kw} via --json")
    ap.add_argument("--json", default=None)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=16)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    from zemlya.inference import load
    model = load(a.ckpt)
    base = json.load(open(a.base))
    if a.episodes == base["eval_episodes"] and a.seeds == base["seeds"]:
        ref = {k: np.array(v) for k, v in base["costs"].items() if k in ("zero", "policy", "random", "behaviour")}
    else:  # different episode count -> different episodes; recompute the cheap reference policies
        ref = E.run_control(model, a.task, ("zero", "policy"), range(a.seeds), a.episodes, steps=6, shock=2.0, horizon=4)
    variants = json.load(open(a.json)) if a.json else SETS[a.set]
    if a.variants:
        variants = {k: v for k, v in variants.items() if k in a.variants.split(",")}
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"task": a.task, "ref_mean": {k: float(v.mean()) for k, v in ref.items()}, "variants": {}}
    for name, kw in variants.items():
        if name in res["variants"]:
            continue
        t0 = time.time()
        c, dev = run_variant(model, a.task, kw, range(a.seeds), a.episodes)
        dz, dp = c - ref["zero"], c - ref["policy"]
        res["variants"][name] = {"kw": kw, "mean": float(c.mean()), "ci": E.boot_ci(c),
                                 "diff_zero": float(dz.mean()), "diff_zero_ci": E.boot_ci(dz),
                                 "diff_policy": float(dp.mean()), "diff_policy_ci": E.boot_ci(dp),
                                 "verdict_vs_policy": verdict(E.boot_ci(dp)), "verdict_vs_zero": verdict(E.boot_ci(dz)),
                                 "mean_abs_dev_from_policy_action": dev, "time_s": time.time() - t0,
                                 "costs": c.tolist()}
        json.dump(res, open(a.out, "w"))
        v = res["variants"][name]
        print(f"[{a.task}] {name:14s} cost {v['mean']:.4f} d_pol {v['diff_policy']:+.4f} [{v['diff_policy_ci'][0]:+.4f},"
              f"{v['diff_policy_ci'][1]:+.4f}] {v['verdict_vs_policy']:8s} d_zero {v['diff_zero']:+.4f} "
              f"{v['verdict_vs_zero']} dev {dev:.3f} {v['time_s']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    main()
