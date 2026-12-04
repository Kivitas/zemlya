"""Calibration of the uncertainty signals that could drive `auto` mode (plan 3.8).

  OMP_NUM_THREADS=2 python -m benchmarks.calibration --ckpt /tmp/zemlya_runs/baseline_linear/zemlya.pt --task linear

Per context (disturbed, unseen, as in diagnose_planner) the policy plan and the CEM plan are both applied in env copies
(common random numbers) and scored by realised discounted return (+ behaviour-controller continuation). Targets:
  model_error   |model return (pessimism 0) - realised| of the policy plan
  benefit       realised(CEM) - realised(policy)           ('plan would be better' = benefit > 0)
Signals: ensemble std, context-perturbation consistency, latent one-step error, policy/CEM disagreement
(mean |plan - policy|) and the model's predicted score gain of CEM over policy. Reports Spearman and AUROC."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from benchmarks.diagnose_planner import apply_plan
from benchmarks.envs import make_env
from zemlya.planning import uncertainty as U


def _rank(x):
    return np.argsort(np.argsort(x)).astype(np.float64)


def spearman(a, b):
    a, b = _rank(a), _rank(b)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def auroc(score, label):
    """P(score of a positive > score of a negative), ties 0.5."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def boot_ci(fn, *arrs, n=500, seed=0):
    r = np.random.default_rng(seed)
    N = len(arrs[0])
    v = [fn(*[a[i] for a in arrs]) for i in (r.integers(0, N, N) for _ in range(n))]
    v = np.array([x for x in v if np.isfinite(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


@torch.no_grad()
def run(model, task, n=128, seed=300, H=4, shock=2.0, cont=48, num_samples=128, iters=3, pessimism=1.0):
    cfg, g = model.cfg, model.cfg.gamma
    env = make_env(task, cfg.patch_len)
    env.reset(n, seed, cfg.context_len, shock)
    ctx = env.obs(cfg.context_len)
    torch.manual_seed(seed)
    pol = model.decide(ctx, mode="policy", horizon_patches=H, pessimism=pessimism)
    cem = model.decide(ctx, mode="plan", horizon_patches=H, num_samples=num_samples, iters=iters, pessimism=pessimism)

    def real(plan):
        costs, cc = apply_plan(env, plan.numpy().astype(np.float64), cont)
        d = g ** np.arange(H)
        cd = g ** (H + np.arange(cont))
        tail = cc[:, -8:].mean(1) * g ** (H + cont) / (1 - g)
        return -(costs * d).sum(1) - ((cc * cd).sum(1) + tail)

    r_pol, r_cem = real(pol["plan"]), real(cem["plan"])
    z, _, pm = model.encode(ctx, None, return_mask=True)
    m_pol = model.score(z, pol["plan"], pessimism=0.0, ctx_mask=pm).numpy()
    s_cem = model.score(z, cem["plan"], pessimism=0.0, ctx_mask=pm).numpy()
    sig = {"ensemble": pol["uncertainty"].numpy(),
           "consistency": U.consistency(model, ctx, None, pol["plan"]).numpy(),
           "latent_error": U.latent_error(model, ctx, None, pol["plan"]).numpy(),
           "disagreement": (cem["plan"] - pol["plan"]).abs().mean((1, 2)).numpy(),
           "pred_gain(cem-policy)": (s_cem - m_pol)}
    err, ben = np.abs(m_pol - r_pol), r_cem - r_pol
    out = {"task": task, "n": n, "seed": seed, "H": H,
           "realised_policy": float(r_pol.mean()), "realised_cem": float(r_cem.mean()),
           "benefit_mean": float(ben.mean()), "frac_plan_better": float((ben > 0).mean()),
           "model_error_mean": float(err.mean()), "signals": {}}
    for k, v in sig.items():
        out["signals"][k] = {
            "spearman_vs_model_error": spearman(v, err),
            "spearman_vs_benefit": spearman(v, ben),
            "auroc_plan_better": auroc(v, ben > 0),
            "auroc_ci95": boot_ci(lambda a, b: auroc(a, b > 0), v, ben),
            "spearman_vs_error_ci95": boot_ci(spearman, v, err)}
        # realised gain of searching only the top-30% rows under this signal vs the bottom 70%
        top = v >= np.quantile(v, 0.7)
        out["signals"][k]["benefit_top30"] = float(ben[top].mean())
        out["signals"][k]["benefit_rest"] = float(ben[~top].mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="linear")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    from zemlya.inference import load
    res = run(load(a.ckpt), a.task, a.n, a.seed)
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        open(a.out, "w").write(s)
    return res


if __name__ == "__main__":
    main()
