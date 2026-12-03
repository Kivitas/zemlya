# Action-sensitivity ablation (nano, 1500 steps, policies zero/policy/plan, 8 eval seeds x 32 episodes)

Command: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name asens_<id> --task <task> --policies zero,policy,plan
[--overrides '{...}'] [--data-kw '{"random_frac": r}'] [--train-seed s]`. Cost, lower is better; paired 95% bootstrap CIs
(`python -m benchmarks.compare docs/results/asens_*.json`). Raw JSONs `docs/results/asens_*.json` record overrides, data_kw and
the sensitivity metrics. The sensitivity columns come from `benchmarks/action_sensitivity.py` (<10 s on a checkpoint; also run
automatically at the end of training by `run_experiment`): cosine of predicted vs true action-induced latent deviation,
pred/true variance ratio of that deviation, per-context Spearman of `score` (pessimism 0) / reward head vs realised return
(26 plans/context, 48 contexts, no CEM). Baseline sensitivity was measured on the existing baseline checkpoint (cos 0.158,
var ratio 1.16, rho_score 0.17, rho_reward 0.27).

| run | task | flags | zero | policy | plan | plan - policy [CI] | cos | var ratio | rho score | rho reward |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | linear | - | 0.2975 | 0.2610 | 0.3272 | +0.0661 [+0.0444, +0.0919] | 0.158 | 1.16 | 0.17 | 0.27 |
| asens_film | linear | action_cond=film | 0.2975 | 0.2640 | 0.3391 | +0.0751 [+0.0467, +0.1113] | 0.135 | 0.51 | 0.30 | 0.28 |
| asens_inv | linear | w_inverse=1 | 0.2975 | 0.2660 | 0.3079 | +0.0419 [+0.0274, +0.0628] | 0.152 | 0.63 | 0.29 | 0.31 |
| asens_contrast | linear | w_contrast=1, margin 0.05 | 0.2975 | 0.2630 | 0.2998 | +0.0368 [+0.0225, +0.0558] | 0.157 | 0.68 | 0.31 | 0.34 |
| asens_data50 | linear | random_frac=0.5 | 0.2975 | 0.2763 | 0.2930 | +0.0166 [+0.0070, +0.0287] | 0.176 | 0.65 | 0.36 | 0.44 |
| asens_combo50 | linear | rf=0.5 + inv + contrast | 0.2975 | 0.2802 | 0.2768 | -0.0033 [-0.0116, +0.0031] | 0.184 | 1.06 | 0.34 | 0.43 |
| asens_data100 | linear | random_frac=1.0 | 0.2975 | 0.2935 | **0.2687** | **-0.0248 [-0.0439, -0.0107]** | 0.195 | 1.05 | 0.42 | 0.52 |
| asens_data100_seed1 | linear, train seed 1 | random_frac=1.0 | 0.2975 | 0.2964 | **0.2832** | **-0.0132 [-0.0191, -0.0077]** | 0.188 | 0.98 | 0.15 | 0.52 |
| asens_combo100 | linear | rf=1.0 + inv + contrast | 0.2975 | 0.2975 | 0.3837 | +0.0862 [+0.0519, +0.1259] | 0.186 | 0.97 | 0.17 | 0.54 |
| baseline | nonlinear | - | 0.3032 | 0.3038 | 0.4423 | +0.1386 [+0.1155, +0.1631] | 0.014* | 0.17* | 0.06* | 0.30* |
| asens_data100_nonlinear | nonlinear | random_frac=1.0 | 0.3032 | 0.3024 | 0.3802 | +0.0778 [+0.0598, +0.0959] | 0.017 | 0.11 | 0.24 | 0.42 |
| asens_combo100_nonlinear | nonlinear | rf=1.0 + inv + contrast + film_token | 0.3032 | 0.3029 | 0.4101 | +0.1072 [+0.0870, +0.1281] | 0.028 | 0.29 | 0.31 | 0.44 |

(* from planner_diagnosis.md, different plan set and n, so only roughly comparable.)

## Interpretation

- **Gate (plan beats policy, paired CI): reached on linear only, and with a caveat; NOT reached on nonlinear.**
  `random_frac=1.0` gives plan < policy on linear for both training seeds (-0.025, -0.013; CIs exclude 0) and plan < zero.
  The caveat: with fully random logged actions the amortized policy head is behaviour cloning of noise and degrades to
  the zero policy (0.2935 / 0.2964 vs baseline policy 0.261), so plan (0.269 / 0.283) beats this degraded policy but is
  *worse* than the baseline-data policy (0.261) and far from the behaviour controller (0.219). The gain is that planning
  became a net-positive operator, not that the system got better in absolute terms.
- **Data is the only lever that clearly mattered.** Removing the state-action confounding in the logs raises the
  within-context ranking of the reward head from 0.27 to 0.52 and plan - policy monotonically with random fraction
  (+0.066 -> +0.017 -> -0.025 for 0 / 0.5 / 1.0). Reward-head ranking is now fine; the value head (rho 0.02-0.16, negative on
  seed 1) remains the weak link and explains the seed-to-seed spread in score rho (0.42 vs 0.15).
- **Architecture/loss flags alone do little.** FiLM did not raise cosine (0.135) or help planning. Inverse dynamics and
  action-contrast each shrank the plan-policy gap on confounded data (+0.066 -> +0.042 / +0.037, single seed, not
  significant vs baseline), but did not raise the cosine metric. On random-action data they were neutral-to-harmful
  (combo50 ~ data50 improvement, combo100 clearly worse: plan 0.384, driven by the value head, rho_value -0.10).
- **The cosine metric barely moves** (0.14-0.20 everywhere on linear, 0.02-0.03 on nonlinear) although the pred/true
  variance ratio reaches ~1 on linear. So the predictor now has the right action effect magnitude but not direction;
  the cosine is a noisy, pessimistic proxy, and rho(score, realised) / plan-policy track closed-loop results better.
- **Nonlinear remains unsolved.** Predicted action effect is still ~10-30% of the true variance with cosine ~0.02 for every
  variant. Plan improves vs baseline (+0.139 -> +0.078) but is still worse than policy and zero. The saturating
  tanh actuator plus act_pen is not captured by the predictor/reward head; more exploration alone does not fix it.

## Recommended overrides

- Keep all new flags default-off (golden tests unchanged; no change to default init RNG or checkpoints).
- For planning experiments on logged data: log with `random_frac` in 0.5-1.0 (or a real exploration mix) and keep the
  amortized policy trained on the behaviour-only subset (not implemented: the policy is currently trained on the same
  mixed log; a separate behaviour-only policy dataset is the obvious next step to recover the 0.26 policy cost).
- `--data-kw '{"random_frac": 1.0}'` for linear; w_inverse / w_contrast / action_cond only help on confounded data and
  should not be combined with fully random data. Not yet tried: down-weighting the value term in `score()`
  (planning module, not owned here), mixed-policy training, nonlinear-specific actuator features.
- Caveats: 1-2 training seeds, single seed for most arms; asens_data50/inv/contrast differences from baseline are not
  independently confirmed.
