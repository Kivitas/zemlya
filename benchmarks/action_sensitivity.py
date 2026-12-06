"""Fast (<1 min) predictor action-sensitivity metrics on a trained checkpoint (no CEM, no closed loop).

  OMP_NUM_THREADS=2 python -m benchmarks.action_sensitivity --ckpt /tmp/zemlya_runs/<run>/zemlya.pt --task linear

For n disturbed contexts and K candidate plans per context (zero, policy, policy+noise, uniform random) every plan is
applied in a deep copy of the env (common random numbers). Reports
  action_effect_cosine   cosine between the predicted and the true (EMA-encoder) action-induced latent deviation
                         (deviation = latent minus its mean over the K plans of the same context), mean over (ctx, plan)
  action_effect_var_ratio  pred / true variance of that deviation (1 = right magnitude; <1 = action under-used)
  spearman_score         per-context rank correlation of model.score (pessimism 0) with the realised discounted return
  spearman_reward_head   same for the reward-head sum only vs realised reward sum
  spearman_value_head    same for the terminal value vs realised continuation
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from benchmarks.diagnose_planner import _latent_stats, _latents, apply_plan, mean_sd, spearman_rows
from benchmarks.envs import make_env
from zemlya.objectives.rl import symexp


@torch.no_grad()
def action_sensitivity(model, task, n=48, seed=100, H=4, shock=2.0, n_noise=12, n_rand=12, noise=0.3, cont=24):
    import copy
    cfg, P = model.cfg, model.cfg.patch_len
    g = cfg.gamma
    env = make_env(task, P)
    env.reset(n, seed, cfg.context_len, shock)
    ctx = env.obs(cfg.context_len)
    torch.manual_seed(seed)
    ca = env.obs_actions(cfg.context_len) if cfg.action_in_context else None   # action history (opt-in models only)
    z, _, pm = model.encode(ctx, None, return_mask=True, ctx_actions=ca)
    pol = model.decide(ctx, mode="policy", horizon_patches=H, ctx_actions=ca)["plan"]
    plans = [pol, torch.zeros_like(pol)]
    plans += [(pol + noise * torch.randn_like(pol)).clamp(-1, 1) for _ in range(n_noise)]
    plans += [torch.rand(n, H, env.A) * 2 - 1 for _ in range(n_rand)]
    disc = g ** np.arange(H)
    S, R, V, REAL, RR, VV, ZH, ZT = [], [], [], [], [], [], [], []
    for pl in plans:
        zh = model.imagine(z, pl, pm)
        S.append(model.score(z, pl, pessimism=0.0, ctx_mask=pm).numpy())
        R.append(symexp(model.critic.reward(zh, pl)).mean(0).numpy())
        V.append(symexp(model.critic.value(zh[:, -1:]))[..., 0].mean(0).numpy())
        costs, cc = apply_plan(env, pl.numpy().astype(np.float64), cont)
        tail = cc[:, -8:].mean(1) * g ** (H + cont) / (1 - g)
        real_v = -((cc * g ** (H + np.arange(cont))).sum(1) + tail) / g ** H
        REAL.append(-(costs * disc).sum(1) + g ** H * real_v)
        RR.append(-costs)
        VV.append(real_v)
        e = copy.deepcopy(env)
        for h in range(H):
            e.step(pl[:, h].numpy().astype(np.float64))
        full = torch.cat([ctx, torch.tensor(np.stack(e.x[-H * P:], 1), dtype=torch.float32)], 1)
        a, b = _latents(model, ctx, full, pl, z, pm, H, model._ctx_act(ca))
        ZH.append(a)
        ZT.append(b)
    S, R, V, REAL, RR, VV = (np.stack(a, 1) for a in (S, R, V, REAL, RR, VV))
    lat = _latent_stats(torch.stack(ZH, 1), torch.stack(ZT, 1))
    return {"task": task, "n": n, "K": len(plans), "H": H,
            "action_effect_cosine": lat["action_effect_cosine"],
            "action_effect_var_ratio": lat["action_effect_pred_var"] / max(lat["action_effect_true_var"], 1e-12),
            "action_effect_pred_var": lat["action_effect_pred_var"], "action_effect_true_var": lat["action_effect_true_var"],
            "spearman_score": mean_sd(spearman_rows(S, REAL)),
            "spearman_reward_head": mean_sd(spearman_rows((R * disc).sum(-1), (RR * disc).sum(-1))),
            "spearman_value_head": mean_sd(spearman_rows(V, VV))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="linear")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    from zemlya.inference import load
    res = action_sensitivity(load(a.ckpt), a.task, a.n, a.seed)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
