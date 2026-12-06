"""Aggregate the multi-training-seed stepwise-vs-oneshot study into a markdown table.

  python -m benchmarks.seed_study [--glob 'docs/results/stepwise_seeds_*.json'] [--out docs/results/stepwise_seeds_table.md]

Inputs are run_experiment JSONs named ``stepwise_seeds_<model>_s<seed>_vw<value_weight>.json`` whose ``costs[policy]`` are
(eval_seeds, episodes) arrays paired across policies. For every (model, value_weight) arm and contrast (plan-policy,
plan-zero, policy-zero) we report the mean over training seeds and a two-level bootstrap 95% CI: resample training seeds with
replacement, then resample eval episodes (flattened, paired) within each picked seed. We also report the CI of the mean of
per-training-seed means only (seed-level uncertainty), and per-seed means so heterogeneity is visible."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

NAME = re.compile(r"stepwise_seeds_(?P<model>[a-z]+)_s(?P<seed>\d+)_vw(?P<vw>[\d.]+)\.json$")
CONTRASTS = {"plan-policy": ("plan", "policy"), "plan-zero": ("plan", "zero"), "policy-zero": ("policy", "zero")}


def load_runs(pattern):
    runs = {}   # (model, vw) -> {seed: costs dict of flat arrays}
    for p in sorted(glob.glob(pattern)):
        m = NAME.search(os.path.basename(p))
        if not m:
            continue
        with open(p) as f:
            costs = json.load(f)["costs"]
        runs.setdefault((m["model"], m["vw"]), {})[int(m["seed"])] = {k: np.asarray(v, float).ravel() for k, v in costs.items()}
    return runs


def paired_diff(costs, a, b):
    return costs[a] - costs[b]


def two_level_boot(diffs, n_boot=5000, seed=0, level=0.95):
    """diffs: list (one per training seed) of paired per-episode diffs. Returns (mean of seed means, CI over seeds+episodes)."""
    rng = np.random.default_rng(seed)
    S = len(diffs)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, S, S)
        stats[i] = np.mean([rng.choice(diffs[j], len(diffs[j])).mean() for j in pick])
    a = (1 - level) / 2
    return float(np.mean([d.mean() for d in diffs])), (float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a)))


def seed_only_ci(means, n_boot=5000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    means = np.asarray(means)
    st = np.array([rng.choice(means, len(means)).mean() for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(st, a)), float(np.quantile(st, 1 - a))


def summarize(runs, n_boot=5000):
    rows = []
    for (model, vw), per_seed in sorted(runs.items()):
        seeds = sorted(per_seed)
        for cname, (a, b) in CONTRASTS.items():
            diffs = [paired_diff(per_seed[s], a, b) for s in seeds]
            mean, ci = two_level_boot(diffs, n_boot)
            rows.append(dict(model=model, vw=vw, contrast=cname, n_seeds=len(seeds), mean=mean, ci=ci,
                             seed_ci=seed_only_ci([d.mean() for d in diffs], n_boot),
                             per_seed=[float(d.mean()) for d in diffs], seeds=seeds,
                             excludes0=bool(ci[0] > 0 or ci[1] < 0)))
        rows.append(dict(model=model, vw=vw, contrast="abs", n_seeds=len(seeds), seeds=seeds,
                         means={k: float(np.mean([per_seed[s][k].mean() for s in seeds])) for k in per_seed[seeds[0]]}))
    return rows


def to_markdown(rows):
    out = ["| model | value_weight | contrast | n seeds | mean (cost, lower better) | 95% CI seeds+episodes | 95% CI seeds only | per-seed means | CI excludes 0 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["contrast"] == "abs":
            continue
        ps = ", ".join(f"{x:+.3f}" for x in r["per_seed"])
        out.append(f"| {r['model']} | {r['vw']} | {r['contrast']} | {r['n_seeds']} | {r['mean']:+.4f} | "
                   f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | [{r['seed_ci'][0]:+.4f}, {r['seed_ci'][1]:+.4f}] | {ps} | "
                   f"{'yes' if r['excludes0'] else 'no'} |")
    out += ["", "| model | value_weight | " + " | ".join(["zero", "policy", "plan"]) + " (mean abs cost over seeds) |", "|---|---|---|---|---|"]
    for r in rows:
        if r["contrast"] == "abs":
            out.append(f"| {r['model']} | {r['vw']} | " + " | ".join(f"{r['means'][k]:.4f}" for k in ("zero", "policy", "plan")) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results")
    ap.add_argument("--glob", default=os.path.join(root, "stepwise_seeds_*.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args(argv)
    rows = summarize(load_runs(a.glob), a.n_boot)
    md = to_markdown(rows)
    print(md)
    if a.out:
        with open(a.out, "w") as f:
            f.write(md + "\n")
    return rows


if __name__ == "__main__":
    main()
