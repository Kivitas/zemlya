"""Planner diagnostics: model.score() vs the realised discounted return of the same plan in the env.

  OMP_NUM_THREADS=2 python -m benchmarks.diagnose_planner --ckpt /tmp/zemlya_runs/baseline_linear/zemlya.pt \
      --task linear --out docs/results/planner_diag_linear.json

For n sampled contexts (disturbed, as in evaluate) and K candidate plans per context (policy plan, zero, CEM plan,
policy+noise, random) we deep-copy the env (identical future process noise = common random numbers) and apply each plan.
Realised return = sum_h gamma^h * (-cost_h) (+ gamma^H * continuation value under the behaviour controller, over
`--cont` extra patches, to give the value head a target). We report, per context, the Spearman rank correlation of
score vs realised, and split the error into reward head / value head / predictor latent error."""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch

from benchmarks.envs import make_env
from zemlya.objectives.rl import symexp


def _rank(x):
    return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float64)


def spearman_rows(a, b):
    """a,b (n,K) -> (n,) rank correlation (nan for constant rows)."""
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    return np.where(den > 0, (ra * rb).sum(1) / np.maximum(den, 1e-12), np.nan)


def apply_plan(env, plan, cont=0):
    """Apply plan (n,H,A) on a copy of env. Returns per-patch costs (n,H) and continuation costs (n,cont) under the
    behaviour controller."""
    e = copy.deepcopy(env)
    costs = np.stack([e.step(plan[:, h]) for h in range(plan.shape[1])], 1)
    cc = np.stack([e.step(e.behaviour(e.x[-1])) for _ in range(cont)], 1) if cont else np.zeros((env.n, 0))
    return costs, cc


def mean_sd(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()), float(x.std() / np.sqrt(max(len(x), 1)))


@torch.no_grad()
def diagnose(model, task, n=64, seed=100, H=4, shock=2.0, n_rand=24, n_noise=24, noise=0.3, cont=48, pessimism=1.0,
             num_samples=128, iters=3, pre_steps=0, plan_kw=None):
    cfg, P = model.cfg, model.cfg.patch_len
    g = cfg.gamma
    env = make_env(task, P)
    env.reset(n, seed, cfg.context_len, shock)
    for _ in range(pre_steps):  # evaluate contexts the closed loop actually visits (policy-controlled)
        env.step(model.decide(env.obs(cfg.context_len), mode="policy", horizon_patches=H)["action"].numpy())
    ctx = env.obs(cfg.context_len)
    A = env.A
    torch.manual_seed(seed)
    z, _, pm = model.encode(ctx, None, return_mask=True)
    pol = model.decide(ctx, mode="policy", horizon_patches=H)
    cem = model.decide(ctx, mode="plan", horizon_patches=H, num_samples=num_samples, iters=iters,
                       pessimism=pessimism, **(plan_kw or {}))
    pol_plan, cem_plan = pol["plan"], cem["plan"]
    cands = {"policy": pol_plan, "zero": torch.zeros_like(pol_plan), "cem": cem_plan}
    rnd = [torch.rand(n, H, A) * 2 - 1 for _ in range(n_rand)]
    nz = [(pol_plan + noise * torch.randn(n, H, A)).clamp(-1, 1) for _ in range(n_noise)]
    plans = list(cands.values()) + nz + rnd
    names = list(cands) + ["noise"] * n_noise + ["random"] * n_rand
    K = len(plans)

    disc = g ** torch.arange(H, dtype=torch.float32)
    S, R, V, REAL, RR, VV, ZH, ZT = [], [], [], [], [], [], [], []
    # latent error: predicted latent vs EMA-encoded latent of the actual realised future
    for pl in plans:
        zh = model.imagine(z, pl, pm)
        r = symexp(model.critic.reward(zh, pl))  # (E,n,H)
        v = symexp(model.critic.value(zh[:, -1:]))[..., 0]  # (E,n)
        s = model.score(z, pl, pessimism=pessimism, ctx_mask=pm)
        costs, cc = apply_plan(env, pl.numpy().astype(np.float64), cont)
        d = (g ** np.arange(H))
        real_r = -(costs * d).sum(1)
        cdisc = g ** (H + np.arange(cont))
        tail = cc[:, -8:].mean(1) * g ** (H + cont) / (1 - g)  # geometric tail beyond the simulated continuation
        real_v = -((cc * cdisc).sum(1) + tail) / (g ** H)  # discounted continuation as seen from step H
        S.append(s.numpy())
        R.append(r.mean(0).numpy())
        V.append(v.mean(0).numpy())
        REAL.append(real_r + g ** H * real_v)
        RR.append(-costs)
        VV.append(real_v)
        # latent error via the env copy's final observation
        e = copy.deepcopy(env)
        for h in range(H):
            e.step(pl[:, h].numpy().astype(np.float64))
        full = torch.cat([ctx, torch.tensor(np.stack(e.x[-H * P:], 1), dtype=torch.float32)], 1)
        mu_, sd_ = ctx.mean(1, keepdim=True), ctx.std(1, keepdim=True).clamp(min=1e-5)
        del mu_, sd_
        ZH_, ZT_ = _latents(model, ctx, full, pl, z, pm, H)
        ZH.append(ZH_)
        ZT.append(ZT_)
    S, R, V, REAL, RR, VV = (np.stack(a, 1) for a in (S, R, V, REAL, RR, VV))  # (n,K,...)
    ZH, ZT = torch.stack(ZH, 1), torch.stack(ZT, 1)  # (n,K,H,D)

    # model return without pessimism, so it is comparable in units
    pred_ret = np.stack([(R[:, k] * disc.numpy()).sum(-1) + g ** H * V[:, k] for k in range(K)], 1)
    rho_score = spearman_rows(S, REAL)
    rho_pred = spearman_rows(pred_ret, REAL)
    rho_rew = spearman_rows((R * disc.numpy()).sum(-1), (RR * disc.numpy()).sum(-1))
    rho_val = spearman_rows(V, VV)
    ix = {k: [i for i, nm in enumerate(names) if nm == k] for k in set(names)}
    out = {"task": task, "n": n, "K": K, "H": H, "pre_steps": pre_steps,
           "spearman_score_vs_realised": mean_sd(rho_score), "spearman_noerr_pessimism0": mean_sd(rho_pred),
           "spearman_reward_head": mean_sd(rho_rew), "spearman_value_head": mean_sd(rho_val),
           "reward_head_mae_per_patch": float(np.abs(R - RR).mean()), "reward_scale_real_std": float(RR.std()),
           "reward_head_bias": float((R - RR).mean()),
           "value_head_mae": float(np.abs(V - VV).mean()), "value_real_std": float(VV.std()),
           "value_head_bias": float((V - VV).mean()),
           "latent": _latent_stats(ZH, ZT)}
    # decomposition of the within-context std of score: reward part vs value part
    out["within_ctx_std"] = {"pred_reward_sum": float((R * disc.numpy()).sum(-1).std(1).mean()),
                             "pred_terminal_value": float((g ** H * V).std(1).mean()),
                             "real_reward_sum": float((RR * disc.numpy()).sum(-1).std(1).mean()),
                             "real_terminal": float((g ** H * VV).std(1).mean())}
    # CEM exploitation
    i_pol, i_zero, i_cem = 0, 1, 2
    out["cem"] = {"model_score_cem": float(S[:, i_cem].mean()), "model_score_policy": float(S[:, i_pol].mean()),
                  "model_score_zero": float(S[:, i_zero].mean()),
                  "realised_cem": float(REAL[:, i_cem].mean()), "realised_policy": float(REAL[:, i_pol].mean()),
                  "realised_zero": float(REAL[:, i_zero].mean()),
                  "overestimate_cem(score-real)": float((S[:, i_cem] - REAL[:, i_cem]).mean()),
                  "overestimate_policy(score-real)": float((S[:, i_pol] - REAL[:, i_pol]).mean()),
                  "overestimate_zero(score-real)": float((S[:, i_zero] - REAL[:, i_zero]).mean()),
                  "realised_cem_minus_policy": mean_sd(REAL[:, i_cem] - REAL[:, i_pol]),
                  "frac_contexts_cem_beats_policy_realised": float((REAL[:, i_cem] > REAL[:, i_pol]).mean()),
                  "score_gain_cem_minus_policy": float((S[:, i_cem] - S[:, i_pol]).mean()),
                  "uncertainty_cem": float(cem["uncertainty"].mean()), "uncertainty_policy": float(pol["uncertainty"].mean())}
    # oracle: best realised among candidates vs what the model would pick
    pick = S.argmax(1)
    out["pick"] = {"realised_of_model_argmax": float(REAL[np.arange(n), pick].mean()),
                   "realised_best_candidate": float(REAL.max(1).mean()),
                   "realised_mean_candidate": float(REAL.mean()),
                   "realised_policy": float(REAL[:, 0].mean()), "realised_zero": float(REAL[:, 1].mean())}
    # action magnitude / deviation
    out["actions"] = {"abs_policy": float(pol_plan.abs().mean()), "abs_cem": float(cem_plan.abs().mean()),
                      "abs_dev_cem_vs_policy": float((cem_plan - pol_plan).abs().mean()),
                      "frac_cem_saturated(|a|>=0.99)": float((cem_plan.abs() >= 0.99).float().mean()),
                      "frac_policy_saturated": float((pol_plan.abs() >= 0.99).float().mean()),
                      "abs_first_action_cem": float(cem_plan[:, 0].abs().mean()),
                      "abs_first_action_policy": float(pol_plan[:, 0].abs().mean())}
    # spearman only among noise / random groups
    for grp in ("noise", "random"):
        j = ix[grp]
        out[f"spearman_{grp}"] = mean_sd(spearman_rows(S[:, j], REAL[:, j]))
    # sign check: real return correlation with model score of zero-vs-policy gap
    out["sign_check_corr_all(score,real)_pooled"] = float(np.corrcoef(S.ravel(), REAL.ravel())[0, 1])
    # dependence of the score on actions: does the model see a difference between plans at all?
    out["score_within_ctx_std"] = float(S.std(1).mean())
    out["real_within_ctx_std"] = float(REAL.std(1).mean())
    return out


def _ln(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp(min=1e-5)


def _latents(model, ctx, full, plan, z, pm, H, ctx_act=None):
    """Predicted latents and EMA-target latents of the realised future: both (n,H,D), layer-normed."""
    from zemlya.encoding import normalize, patchify
    P = model.cfg.patch_len
    n = ctx.shape[0]
    _, stats, _ = normalize(ctx, None)
    x_full = (full - stats.mean) / stats.std
    N = ctx.shape[1] // P
    enc = model.ema if model.ema is not None else model.encoder
    zt = enc(patchify(x_full, torch.ones(n, full.shape[1], dtype=torch.bool), P), stats, None, ctx_act)[:, N:N + H]
    return _ln(model.imagine(z, plan, pm)), _ln(zt)


def _latent_stats(ZH, ZT):
    """Predictor error split: absolute error vs between-context variance (should be << 1), and how well the
    *action-induced* within-context deviation of the latent is predicted (cosine, variance ratio)."""
    err = (ZH - ZT).pow(2).mean(-1)  # (n,K,H)
    between = ZT.mean(1).var(0, unbiased=False).mean(-1)  # (H,)  variance across contexts of the mean latent
    dh, dt = ZH - ZH.mean(1, keepdim=True), ZT - ZT.mean(1, keepdim=True)
    cos = torch.nn.functional.cosine_similarity(dh.flatten(2), dt.flatten(2), dim=-1)  # (n,K)
    return {"rel_mse_vs_between_ctx_var_by_h": (err.mean((0, 1)) / between.clamp(min=1e-8)).tolist(),
            "action_effect_true_var": float(dt.pow(2).mean()), "action_effect_pred_var": float(dh.pow(2).mean()),
            "action_effect_cosine": float(cos.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="linear")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--pre-steps", type=int, default=0)
    ap.add_argument("--pessimism", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    from zemlya.inference import load
    model = load(a.ckpt)
    res = diagnose(model, a.task, a.n, a.seed, a.horizon, pre_steps=a.pre_steps, pessimism=a.pessimism)
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        open(a.out, "w").write(s)
    return res


if __name__ == "__main__":
    main()
