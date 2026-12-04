"""One ablation run = dataset (cached) -> train -> paired closed-loop evaluation -> results JSON + markdown row.

  OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name baseline_linear --task linear \
      --steps 1500 --batch-size 32 --dataset-size 20000 --seeds 8 --eval-episodes 32 \
      --overrides '{"regularizer": "sigreg", "plan_kw": {"pessimism": 0.5, "iters": 5}}'

`overrides` are passed straight into ZemlyaConfig.preset('nano', ..., **overrides), so new config flags need no code
changes. Reserved keys (popped before that): plan_kw (planner kwargs for evaluate), eval_kw (steps/shock/horizon...)."""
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
_MAKE_POLICY_KW = ("pessimism", "action_cost", "num_samples", "iters", "unc")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results")


def get_dataset(task, size, context_len, horizon_patches, seed=0, patch_len=32, data_kw=None, k=1):
    """Path to a cached .npz (built on first use). ``data_kw`` are extra make_dataset kwargs (e.g. random_frac)."""
    os.makedirs(CACHE, exist_ok=True)
    data_kw = {k: v for k, v in (data_kw or {}).items()}
    tag = "".join(f"_{a}{v}" for a, v in sorted(data_kw.items())) + (f"_k{k}" if k > 1 else "")   # empty for the default -> existing cache names
    path = os.path.join(CACHE, f"{task}_n{size}_c{context_len}_h{horizon_patches}_p{patch_len}_s{seed}{tag}.npz")
    if not os.path.exists(path):
        t0 = time.time()
        ds = make_env(task, patch_len, k=k).make_dataset(size, context_len, horizon_patches, patch_len, seed, **data_kw)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **{k: v.numpy() for k, v in ds.d.items()})
        os.replace(tmp, path)
        print(f"[data] built {path} in {time.time() - t0:.0f}s", flush=True)
    return path


class _Tee(io.TextIOBase):
    def __init__(self, *outs):
        self.outs = outs

    def write(self, s):
        for o in self.outs:
            o.write(s)
        return len(s)

    def flush(self):
        for o in self.outs:
            o.flush()


def _last_val(log):
    lines = [ln for ln in log.splitlines() if ln.startswith("[val]")]
    if not lines:
        return {}
    head = lines[-1].split("|")[0]
    return {k: float(v) for k, v in re.findall(r"val_(\w+) (-?[\d.]+(?:e[-+]?\d+)?|nan|inf)", head)}


def run(name, task, overrides=None, steps=1500, batch_size=32, dataset_size=20000, seeds=8, eval_episodes=32,
        out_dir=None, context_len=128, horizon_patches=4, train_seed=0, preset="nano", eval_horizon=4,
        eval_steps=6, shock=2.0, threads=2, results_dir=RESULTS, data_kw=None, policies=None, reuse=False):
    from zemlya.config import ZemlyaConfig
    from zemlya.inference import load
    from zemlya.training.loop import main as train_main

    torch.set_num_threads(threads)
    overrides = dict(overrides or {})
    plan_kw = overrides.pop("plan_kw", {}) or {}
    eval_kw = overrides.pop("eval_kw", {}) or {}
    out_dir = out_dir or os.path.join("/tmp/zemlya_runs", name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    k = int(overrides.get("actions_per_patch", 1))
    env = make_env(task, 32)
    npz = get_dataset(task, dataset_size, context_len, horizon_patches, 0, env.P, data_kw, k)
    cfg = ZemlyaConfig.preset(preset, channels=env.C, action_dim=env.A, context_len=context_len, **overrides)
    cfg_path = os.path.join(out_dir, "config_in.json")
    cfg.to_json(cfg_path)

    t0 = time.time()
    buf = io.StringIO()
    skip_train = reuse and os.path.exists(os.path.join(out_dir, "zemlya.pt"))   # --reuse: evaluate an existing checkpoint
    train_args = ["--config", cfg_path, "--npz", npz, "--steps", str(steps), "--batch-size", str(batch_size),
                  "--horizon-patches", str(horizon_patches), "--out", out_dir, "--val-frac", "0.05",
                  "--eval-every", str(max(1, steps // 5)), "--log-every", str(max(1, steps // 20)),
                  "--seed", str(train_seed), "--device", "cpu"]
    if not skip_train:
        with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
            train_main(train_args)
    train_time = time.time() - t0
    if skip_train:
        with open(os.path.join(out_dir, "train.log")) as f:
            log = f.read()
    else:
        log = buf.getvalue()
        with open(os.path.join(out_dir, "train.log"), "w") as f:
            f.write(log)

    model = load(os.path.join(out_dir, "zemlya.pt"))
    t1 = time.time()
    ekw = dict(steps=eval_steps, shock=shock, horizon=eval_horizon)
    ekw.update(eval_kw)
    policies = tuple(policies or E.POLICIES)
    from benchmarks.action_sensitivity import action_sensitivity
    # <1 min predictor action-sensitivity metrics (per-patch action probes only: skipped for k > 1)
    sens = action_sensitivity(model, task) if k == 1 else {"skipped": "actions_per_patch > 1"}
    print("[action_sensitivity]", json.dumps(sens), flush=True)
    extra = {k: plan_kw.pop(k) for k in list(plan_kw) if k not in _MAKE_POLICY_KW}   # other cem.plan options (e.g. value_weight)
    if extra:
        _decide = model.decide
        model.decide = lambda ctx, mask=None, **k: _decide(ctx, mask, **({**extra, **k} if k.get("mode") == "plan" else k))
    costs = E.run_control(model, task, policies, range(seeds), eval_episodes, **ekw, **plan_kw)
    eval_time = time.time() - t1
    summ = E.summarize(costs)
    # paired diffs vs 'policy' too
    for k, c in costs.items():
        d = c - costs["policy"]
        summ[k].update(diff_policy=float(d.mean()), diff_policy_ci=E.boot_ci(d))

    res = {"name": name, "task": task, "overrides": overrides, "data_kw": data_kw or {}, "policies": list(policies),
           "action_sensitivity": sens, "plan_kw": {**plan_kw, **extra}, "eval_kw": ekw,
           "steps": steps, "batch_size": batch_size, "dataset_size": dataset_size, "seeds": seeds,
           "eval_episodes": eval_episodes, "context_len": context_len, "train_seed": train_seed,
           "train_time_s": train_time, "eval_time_s": eval_time, "val": _last_val(log),
           "results": summ, "costs": {k: v.tolist() for k, v in costs.items()}, "config": model.cfg.to_dict()}
    with open(os.path.join(results_dir, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    row = markdown_row(res)
    with open(os.path.join(results_dir, f"{name}.md"), "w") as f:
        f.write(row + "\n")
    print(row)
    return res


def markdown_row(res):
    r = res["results"]
    cell = lambda p: f"{r[p]['mean']:.4f}"  # noqa: E731
    return (f"| {res['name']} | {res['task']} | " + " | ".join(cell(p) for p in res['policies']) +
            f" | plan-policy {r['plan']['diff_policy']:+.4f} [{r['plan']['diff_policy_ci'][0]:+.4f}, "
            f"{r['plan']['diff_policy_ci'][1]:+.4f}] | train {res['train_time_s']:.0f}s | "
            f"val {json.dumps({k: round(v, 4) for k, v in res['val'].items()})} |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", default="linear")
    ap.add_argument("--overrides", default="{}", help="JSON dict of ZemlyaConfig overrides (+ plan_kw/eval_kw)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dataset-size", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=8, help="eval seeds")
    ap.add_argument("--eval-episodes", type=int, default=32)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--preset", default="nano")
    ap.add_argument("--data-kw", default="{}", help='JSON dict of make_dataset kwargs, e.g. \'{"random_frac": 0.5}\'')
    ap.add_argument("--reuse", action="store_true", help="skip training if <out-dir>/zemlya.pt exists")
    ap.add_argument("--policies", default=None, help="comma list, default all (e.g. zero,policy,plan)")
    a = ap.parse_args(argv)
    return run(a.name, a.task, json.loads(a.overrides), a.steps, a.batch_size, a.dataset_size, a.seeds,
               a.eval_episodes, a.out_dir, train_seed=a.train_seed, preset=a.preset,
               data_kw=json.loads(a.data_kw), policies=a.policies.split(",") if a.policies else None, reuse=a.reuse)


if __name__ == "__main__":
    main()
