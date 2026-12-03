# Planner-only ablation (no retraining)

Checkpoints: `/tmp/zemlya_runs/baseline_{linear,nonlinear}/zemlya.pt`. 8 eval seeds x 16 episodes = 128 paired episodes, 6 decision steps,
shock 2.0, horizon 4 (CEM defaults 128 samples / 3 iters / pessimism 1 unless the variant says otherwise). `zero` and `policy` are recomputed on the
same 128 episodes. Diffs are variant minus reference (negative = better); CIs are 95% bootstrap over episodes; verdicts via
`benchmarks.compare.verdict`. `dev` = mean |executed action - policy action|. Sweep tool: `benchmarks/sweep_planner.py`;
raw: `planner_sweep_{linear,nonlinear}.json`. Cost: lower is better.

## linear  (zero 0.3397, policy 0.2907)

| variant | kwargs | cost | diff vs policy [95% CI] | verdict | diff vs zero [95% CI] | verdict | dev |
|---|---|---|---|---|---|---|---|
| cem_default | `{}` | 0.3446 | +0.0540 [+0.0320, +0.0790] | worse | +0.0050 [-0.0314, +0.0328] | unclear | 0.320 |
| pess0 | `{"pessimism": 0.0}` | 0.3565 | +0.0659 [+0.0379, +0.0996] | worse | +0.0169 [-0.0116, +0.0462] | unclear | 0.317 |
| pess4 | `{"pessimism": 4.0}` | 0.3540 | +0.0633 [+0.0426, +0.0882] | worse | +0.0143 [-0.0157, +0.0382] | unclear | 0.375 |
| h1 | `{"horizon_patches": 1}` | 0.5756 | +0.2850 [+0.1721, +0.4400] | worse | +0.2360 [+0.1439, +0.3598] | worse | 0.693 |
| h2 | `{"horizon_patches": 2}` | 0.4646 | +0.1739 [+0.1109, +0.2481] | worse | +0.1249 [+0.0744, +0.1825] | worse | 0.509 |
| novalue | `{"value_weight": 0.0}` | 0.3629 | +0.0722 [+0.0382, +0.1173] | worse | +0.0233 [+0.0122, +0.0362] | worse | 0.198 |
| novalue_h2 | `{"value_weight": 0.0, "horizon_patches": 2}` | 0.3695 | +0.0788 [+0.0399, +0.1299] | worse | +0.0298 [+0.0148, +0.0487] | worse | 0.206 |
| prior1 | `{"policy_prior_weight": 1.0}` | 0.3116 | +0.0209 [+0.0024, +0.0440] | worse | -0.0280 [-0.0587, -0.0080] | better | 0.141 |
| prior10 | `{"policy_prior_weight": 10.0}` | 0.2874 | -0.0033 [-0.0096, +0.0010] | unclear | -0.0522 [-0.0918, -0.0240] | better | 0.038 |
| dev0.1 | `{"max_deviation": 0.1}` | 0.2876 | -0.0031 [-0.0105, +0.0022] | unclear | -0.0520 [-0.0924, -0.0231] | better | 0.088 |
| dev0.3 | `{"max_deviation": 0.3}` | 0.2953 | +0.0046 [-0.0148, +0.0182] | unclear | -0.0444 [-0.0959, -0.0102] | better | 0.209 |
| safe0.2 | `{"safe_margin": 0.2}` | 0.3380 | +0.0473 [+0.0256, +0.0717] | worse | -0.0017 [-0.0375, +0.0258] | unclear | 0.248 |
| safe1.0 | `{"safe_margin": 1.0}` | 0.3097 | +0.0190 [-0.0018, +0.0398] | unclear | -0.0299 [-0.0699, -0.0001] | better | 0.102 |
| light_s16i1 | `{"num_samples": 16, "iters": 1}` | 0.3117 | +0.0210 [+0.0090, +0.0342] | worse | -0.0280 [-0.0658, -0.0017] | better | 0.224 |
| polsamp32 | `{"policy_samples": 32}` | 0.3294 | +0.0387 [+0.0175, +0.0603] | worse | -0.0103 [-0.0555, +0.0212] | unclear | 0.302 |
| dev0.05 | `{"max_deviation": 0.05}` | 0.2882 | -0.0025 [-0.0063, +0.0003] | unclear | -0.0515 [-0.0883, -0.0244] | better | 0.047 |
| dev0.1_grad | `{"max_deviation": 0.1, "grad_steps": 5}` | 0.2876 | -0.0031 [-0.0106, +0.0021] | unclear | -0.0521 [-0.0924, -0.0232] | better | 0.089 |
| dev0.1_novalue | `{"max_deviation": 0.1, "value_weight": 0.0}` | 0.3068 | +0.0161 [+0.0091, +0.0252] | worse | -0.0328 [-0.0573, -0.0148] | better | 0.083 |

## nonlinear  (zero 0.3014, policy 0.3019)

| variant | kwargs | cost | diff vs policy [95% CI] | verdict | diff vs zero [95% CI] | verdict | dev |
|---|---|---|---|---|---|---|---|
| cem_default | `{}` | 0.4481 | +0.1463 [+0.1122, +0.1828] | worse | +0.1467 [+0.1127, +0.1837] | worse | 0.342 |
| pess0 | `{"pessimism": 0.0}` | 0.4251 | +0.1232 [+0.0912, +0.1591] | worse | +0.1237 [+0.0915, +0.1598] | worse | 0.357 |
| pess4 | `{"pessimism": 4.0}` | 0.4230 | +0.1211 [+0.0882, +0.1582] | worse | +0.1216 [+0.0881, +0.1588] | worse | 0.362 |
| h1 | `{"horizon_patches": 1}` | 0.3950 | +0.0932 [+0.0613, +0.1251] | worse | +0.0936 [+0.0637, +0.1239] | worse | 0.317 |
| h2 | `{"horizon_patches": 2}` | 0.3548 | +0.0529 [+0.0287, +0.0786] | worse | +0.0534 [+0.0307, +0.0781] | worse | 0.249 |
| novalue | `{"value_weight": 0.0}` | 0.3781 | +0.0762 [+0.0439, +0.1106] | worse | +0.0767 [+0.0434, +0.1122] | worse | 0.235 |
| novalue_h2 | `{"value_weight": 0.0, "horizon_patches": 2}` | 0.3303 | +0.0284 [+0.0063, +0.0494] | worse | +0.0289 [+0.0077, +0.0491] | worse | 0.172 |
| prior1 | `{"policy_prior_weight": 1.0}` | 0.3945 | +0.0927 [+0.0584, +0.1282] | worse | +0.0931 [+0.0588, +0.1290] | worse | 0.254 |
| prior10 | `{"policy_prior_weight": 10.0}` | 0.3097 | +0.0079 [-0.0103, +0.0270] | unclear | +0.0083 [-0.0094, +0.0272] | unclear | 0.093 |
| dev0.1 | `{"max_deviation": 0.1}` | 0.3123 | +0.0104 [-0.0040, +0.0249] | unclear | +0.0108 [-0.0033, +0.0249] | unclear | 0.093 |
| dev0.3 | `{"max_deviation": 0.3}` | 0.3742 | +0.0724 [+0.0453, +0.1001] | worse | +0.0728 [+0.0447, +0.1011] | worse | 0.234 |
| safe0.2 | `{"safe_margin": 0.2}` | 0.4449 | +0.1431 [+0.1093, +0.1797] | worse | +0.1435 [+0.1095, +0.1803] | worse | 0.338 |
| safe1.0 | `{"safe_margin": 1.0}` | 0.3024 | +0.0005 [-0.0063, +0.0084] | unclear | +0.0010 [-0.0067, +0.0093] | unclear | 0.017 |
| light_s16i1 | `{"num_samples": 16, "iters": 1}` | 0.3831 | +0.0812 [+0.0526, +0.1106] | worse | +0.0817 [+0.0531, +0.1105] | worse | 0.367 |
| polsamp32 | `{"policy_samples": 32}` | 0.4269 | +0.1251 [+0.0919, +0.1605] | worse | +0.1255 [+0.0921, +0.1621] | worse | 0.345 |

## Verdict

**No planner-only variant significantly beats the policy on either task.** The best, `max_deviation` 0.05-0.1 / `policy_prior_weight` 10
on linear, are -0.003 vs policy (CIs include 0, e.g. [-0.0105, +0.0022]); they work only by collapsing the plan onto the policy
(mean |action - policy action| 0.04-0.09). All of them beat `zero` on linear (about -0.052, CI excludes 0), but that is the
policy's gain, not the planner's. On nonlinear everything that moves materially away from the policy is significantly worse
than both policy and zero; the only "unclear" variants (`prior10`, `dev0.1`, `safe1.0`) are those that barely move (dev 0.02-0.09).
Deviation from the policy is almost monotone in loss on both tasks (e.g. linear: dev 0.05 -> -0.003, 0.1 -> -0.003, 0.3 -> +0.005,
unconstrained 0.32 -> +0.054).

What each knob showed:
- pessimism 0/1/4: no effect on linear (all +0.05..+0.07 worse); mild gain 0.1463 -> 0.1211 on nonlinear, still much worse.
  Ensemble disagreement is not the model's error (diagnosis: CEM plan has *lower* ensemble uncertainty than the policy plan).
- Shorter horizon (1, 2): worse on linear (terminal value then dominates: +0.285 / +0.174), better on nonlinear
  (+0.093 / +0.053) but still worse than policy.
- `value_weight=0` (reward-only score, +horizon 2 on nonlinear: +0.028 [+0.006, +0.049]) helps nonlinear the most among
  unconstrained variants, consistent with the value head being the worst component (rho -0.03), but is worse than policy on both.
- Fewer samples/iters (16 x 1): helps (less exploitation: linear +0.054 -> +0.021, nonlinear +0.146 -> +0.081) but still worse; the
  least-optimised plan is the closest to the policy.
- policy-prior / trust-region: the only things that remove the harm; equal to policy within CI.
- Safe-improvement fallback (margin 0.2): ineffective, because the model's score gain of the CEM plan (+0.44 / +0.54 on average) is
  not a reliable signal (diagnosis rho 0.24 / 0.06); margin 1.0 just reverts to the policy (nonlinear dev 0.017).
- `grad_steps` on top of the trust region: no change. `policy_samples=32`: worse (+0.039 / +0.125).

## Recommended defaults / options (planner-only)

| task | recommendation |
|---|---|
| linear | Use `policy` (0.2907). If planning must stay on, `plan(max_deviation=0.1)` (or `policy_prior_weight=10`) is indistinguishable from policy and never worse; do not use unconstrained CEM (+0.054, significantly worse than policy). |
| nonlinear | Use `policy`/`zero` (equivalent, 0.302). Unconstrained CEM is +0.146 worse; the only safe planner is one pinned to the policy (`safe_margin=1.0` or `max_deviation<=0.1`), which equals the policy. |
| code defaults | New options are all default-off (golden test unchanged), so the baseline `plan` behaviour is unchanged. Until the model improves, evaluation `plan` should be configured with `max_deviation=0.1` as a safeguard; do not make it default in `cem.plan` without a model that passes the ranking diagnostic. |

## Bottleneck

The bottleneck is the model, not the search. `planner_diagnosis.md`: within-context rank correlation of `score()` with realised return is
0.235 (linear) / 0.058 (nonlinear), the predictor's action-induced latent change has cosine 0.19 / 0.014 with the truth (the
nonlinear predictor essentially ignores actions), the value head has rho 0.11 / -0.03 and dominates the score, and the reward head is
optimistic and 4-7x under-dispersed. Requests for the model owner: (1) action-sensitivity of the predictor (e.g. an action-
counterfactual / inverse-dynamics auxiliary loss, more action-diverse data than the single behaviour controller -- logged actions
are a noisy feedback of the state, so action and state are confounded), (2) reward head trained on realised returns with higher
dispersion or an explicit per-plan `-cost` calibration, (3) value head calibration (or lower terminal weight), (4) re-run
`python -m benchmarks.diagnose_planner` on each new checkpoint: the target is a within-context Spearman >= 0.5 on policy+noise plans,
at which point unconstrained CEM becomes worth re-testing.
