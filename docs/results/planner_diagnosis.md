# Planner diagnosis (baseline checkpoints)

Tool: `python -m benchmarks.diagnose_planner --ckpt /tmp/zemlya_runs/baseline_<task>/zemlya.pt --task <task>`
(raw numbers: `planner_diag_linear.json`, `planner_diag_nonlinear.json`). Setup: 64 disturbed contexts (seed 100, shock 2.0,
unseen by training), K=51 candidate plans per context (policy plan, zero plan, CEM plan, 24 policy+N(0,0.3) plans,
24 uniform random plans), horizon 4, gamma 0.97. Every plan is applied in a deep copy of the env (identical future process
noise = common random numbers). Realised return = sum_h gamma^h (-cost_h) + gamma^4 * (discounted behaviour-controller
continuation, 48 patches + geometric tail), i.e. the quantity `score()` estimates (imagined discounted rewards + terminal value).
Rho = per-context Spearman rank correlation between `model.score` and realised return, averaged over contexts (+- s.e.).

## Headline numbers

| metric | linear | nonlinear |
|---|---|---|
| Spearman score vs realised (pessimism 1) | **0.235 +- 0.029** | **0.058 +- 0.031** |
| Spearman, pessimism 0 | 0.253 | 0.072 |
| Spearman among policy+noise plans only | 0.141 | -0.001 |
| Spearman among random plans only | 0.075 | 0.031 |
| reward head only (sum_h gamma^h r_h vs real) | 0.324 | 0.301 |
| value head only (terminal value vs real continuation) | 0.111 | -0.029 |
| within-context std: predicted reward-sum / predicted terminal value | 0.054 / 0.291 | 0.104 / 0.154 |
| within-context std: real reward-sum / real terminal | 0.382 / 0.034 | 0.493 / 0.297 |
| reward head per-patch MAE (real reward std 0.89 / 0.32) | 0.353 | 0.272 |
| reward head bias (pred - real) | +0.33 | +0.23 |
| value head MAE / real std | 0.79 / 0.94 | 3.09 / 4.07 |
| predictor: cosine of predicted vs true *action-induced* latent deviation | 0.19 | **0.014** |
| predictor: pred / true variance of action-induced latent deviation | 0.389 / 0.383 | 0.096 / 0.570 |
| CEM chosen plan: model score vs realised | -0.65 vs -2.50 (over-estimate +1.86) | -6.05 vs -8.59 (+2.53) |
| policy plan: over-estimate | +1.36 | +1.79 |
| zero plan: over-estimate | +1.45 | +1.77 |
| realised(CEM) - realised(policy) per context | -0.049 [s.e. 0.085] | -0.206 [s.e. 0.109] |
| contexts where CEM beats policy (realised) | 34% | 39% |
| model score gain CEM - policy | +0.44 | +0.54 |
| best realised among 51 candidates / realised of model argmax | -2.15 / -2.50 | -7.16 / -8.59 |

## Findings

1. **The ranking signal is weak even on linear and absent on nonlinear.** Within-context rank correlation is 0.24 (linear) and
   0.06 (nonlinear); among the plans CEM actually considers (policy + noise) it is 0.14 / 0.00. Maximising a score whose
   within-context correlation with reality is ~0 is optimisation of noise; the measured model-score gain of the CEM plan over the
   policy plan (+0.44 / +0.54) is not realised (-0.05 / -0.21).
2. **Error split.** Reward head is the best component (rho 0.32 / 0.30; real return variation is mostly reward-sum, std 0.38 / 0.49)
   but its predicted spread is 4-7x too small (std 0.05 / 0.10 vs 0.38 / 0.49) and it is biased optimistic (+0.33 / +0.23 per patch).
   Value head is the worst: rho 0.11 / -0.03, MAE about equal to the real std on linear and 3.1 vs 4.1 on nonlinear. Because of
   gamma^H*V with a high-variance terminal value, predicted terminal-value variation (0.29 / 0.15) dominates the predicted
   reward variation (0.05 / 0.10) in `score()`, while the real variation sits in the reward sum. So the score is mostly the
   noisy value head. The predictor is the root cause upstream: the latent change induced by actions is predicted with cosine
   0.19 (linear) and 0.014 (nonlinear, with 6x too little predicted action effect) - the nonlinear predictor essentially ignores
   the action, so no head on top of it can rank actions.
3. **CEM exploits model error.** Score of the chosen plan is over-optimistic by +1.86 / +2.53 vs +1.36 / +1.79 for the policy
   plan (extra 0.5 / 0.75 of pure optimiser's curse), uncertainty (critic ensemble std) of the CEM plan is lower than the policy
   plan (0.077 vs 0.177; 0.059 vs 0.124), i.e. CEM moves to regions where the critic ensemble members agree, not where the
   model is right: pessimism 1.0 selects for ensemble agreement, which does not correlate with truth.
4. **Sign and units are consistent.** Reward-head output is in the same units as real `-cost` per patch (mean pred-real bias
   +0.33 / +0.23, same order as real std; no sign flip: pooled corr(score, realised) +0.24 / +0.59, driven by between-context
   level, not by action ranking). Dataset rewards are `-cost` per patch and the score uses `sum gamma^h r_h + gamma^H V`
   with gamma = 0.97 = cfg.gamma, consistent with the diagnostic target. The evaluation planning horizon is 4 patches; the
   default planner horizon is cfg.max_horizon_patches = 8 if `horizon_patches` is not passed (evaluate passes 4).
5. **The plan deviates far from the policy.** Policy mean |a| is 0.085 / 0.023 (it is almost the zero action), CEM mean |a| is
   0.256 / 0.334 (3x / 14x), mean |plan - policy| 0.26 / 0.33. The policy head std is wide (mean 0.34 / 0.64), so CEM's initial
   distribution is wide, and 3 iterations with 12 elites out of 128 fit elite *noise*; 1.6% / 3.5% of CEM actions are saturated.
   On nonlinear the policy is ~0 (~ zero action, matching the baseline "policy == zero" result) while CEM picks a 0.33-magnitude
   plan that the env punishes (act_pen 0.05*u^2 plus nonlinear saturation, neither of which the reward head resolves).
   `action_cost` is 0 by default (no regulariser); the CEM std only narrows (elite std, floor 0.02), never widens.
6. **Closed-loop corroboration** (planner_ablation.md): any variant that stays close to the policy plan is ~policy; variants that
   leave it lose, roughly in proportion to the deviation.

Conclusion: the bottleneck is the model, specifically (a) the predictor's action sensitivity (cosine 0.19 / 0.01), (b) the
value head (rho 0.11 / -0.03, MAE ~ real std) which dominates the score, and (c) an under-dispersed, optimistic reward head.
A planner cannot recover from that; see planner_ablation.md for the planner-only mitigations and their limits.
