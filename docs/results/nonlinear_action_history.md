# Nonlinear task: action history in the encoder context (`action_in_context`)

Setup as `rollout_ablation.md`: nano, stepwise world model + `value_slow_target`, `random_frac=0.5` logs (20000 episodes), 1500 steps,
planner `value_weight=0` unless noted, 8 eval seeds x 32 paired episodes, cost lower is better, paired 95% bootstrap CIs.
Training seeds 0 and 1 for every arm. Raw: `nonlinear_*.json`, `rollout_step_vs_rf50_vw0_nonlinear.json` (control seed 0).

## Hypothesis check (a)
The hypothesis "actuator sign is not recoverable from a state-only context" is exact, not only plausible:
`tests/test_nonlinear_identifiability.py` builds the same episodes with `B` and `-B` (exploration noise sign flipped, which has
the same distribution): the state histories are **bit-identical** while the logged actions flip sign. Any state-only
context therefore carries no information about the sign of an action's effect, and the best state-only predictor must
average the action effect to ~0 (measured pred/true action-effect variance 0.02, cosine 0.03).

## What was added (all default off)
* `action_in_context` (config): `ContextEncoder.act_embed` (MLP of the k*A actions that produced each context patch, added to
  that patch's token; the EMA target encoder gets the same context actions, future positions get none, so no target leak).
  `encode/decide/act/plan(..., ctx_actions=(B,N*k,A))`; batch key `context_actions`.
* Benchmark plumbing: `Env` records executed actions (`obs_actions`), `make_dataset(..., context_actions=True)`
  (default data bit-identical, tested), `evaluate.make_policy` and `action_sensitivity` pass the history.
  `ArrayDataset` accepts `context_actions`. Not covered: the auto-mode uncertainty signals `consistency`/`latent_error`
  (they re-encode without history), `diagnose_planner`.
* Tests: `tests/test_action_in_context.py`, `tests/test_nonlinear_identifiability.py`; `tests/test_golden.py` unchanged and passing.

## Results (nonlinear; zero 0.3032, behaviour controller 0.2642)

| arm (train seed) | policy | plan | plan - zero [CI] | plan - policy [CI] | action-effect cos | var ratio | rho(score) |
|---|---|---|---|---|---|---|---|
| control, state-only (0) | 0.3052 | 0.3589 | +0.056 [+0.037, +0.075] | +0.054 [+0.034, +0.073] | 0.03 | 0.02 | 0.24 |
| control, state-only (1) | 0.3050 | 0.3853 | +0.082 [+0.061, +0.103] | +0.080 [+0.059, +0.101] | 0.03 | 0.02 | 0.20 |
| (c) `w_inverse=1, w_contrast=1`, state-only (0) | 0.3053 | 0.3983 | +0.095 [+0.070, +0.122] | +0.093 [+0.067, +0.120] | 0.03 | 0.04 | 0.16 |
| (c) same (1) | 0.3053 | 0.3384 | +0.035 [+0.018, +0.055] | +0.033 [+0.017, +0.051] | 0.03 | 0.04 | 0.12 |
| **(b) `action_in_context` (0)** | 0.2937 | **0.2360** | **-0.067 [-0.085, -0.050]** | -0.058 [-0.075, -0.042] | 0.17 | 0.09 | 0.34 |
| **(b) `action_in_context` (1)** | 0.2948 | **0.2098** | **-0.093 [-0.112, -0.075]** | -0.085 [-0.102, -0.069] | 0.18 | 0.11 | 0.40 |
| (b) seed 0, planner `value_weight=1` (default) | 0.2937 | 0.2774 | -0.026 [-0.044, -0.007] | -0.016 [-0.034, +0.001] | same ckpt | | |

Plan - behaviour controller: -0.028 (seed 0), -0.054 (seed 1) (behaviour 0.2642; CIs not computed, difference of means over the same 256 episodes).

## Conclusions
* **(b) fixes the nonlinear planning gate on both training seeds**: plan is below zero, policy and even the logged feedback
  controller, with CIs excluding 0 against zero/policy. The stepwise state-only arms stay worse than zero on both seeds (+0.056, +0.082).
  The mechanism matches the hypothesis: with history the predicted action effect rises from 2% to ~10% of the true variance
  (cos 0.03 -> 0.17) and the score-vs-realised rank correlation from 0.2 to 0.34-0.40.
* **(c) stronger inverse-dynamics/contrast loss does not help** (plan worse than zero on both seeds, cos unchanged at 0.03): consistent with
  non-identifiability, no auxiliary loss can create information that is absent from the input.
* **The policy gains little** (0.294 vs zero 0.303); the improvement is in the planner. Policy still ~zero-like.
* **Planner setting matters**: with default `value_weight=1` the same checkpoint only reaches 0.277 (plan - policy CI includes 0).
  The `value_weight=0` choice was inherited from the linear study, not tuned on these eval seeds, but the eval seeds are the
  ones used throughout (8 seeds x 32 episodes shared across arms), and the value head is still poor (rho 0.34-0.40, reward-head rho ~0.5).
* **Caveats**: only two training seeds; one planner configuration reported for the winner besides the default-vw check; absolute cost
  remains an open question vs a better controller (behaviour is a simple feedback law, plan beats it by 0.03-0.05 only); the
  history comes from the behaviour policy in training and from the learned policy/planner in closed loop (a distribution shift
  that evidently does not break it here); not tested on linear/delayed tasks; latency of stepwise planning unchanged.
* **(d) longer free-run rollout curriculum: not attempted** (the identifiability result says it cannot fix the sign problem; the
  datasets here have horizon 4 and free-run training already covers all 4 steps).

Reproduce: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name nonlinear_aic_s0 --task nonlinear --policies zero,policy,plan,behaviour
--train-seed 0 --overrides '{"world_model":"stepwise","value_slow_target":true,"action_in_context":true,"plan_kw":{"value_weight":0.0}}'
--data-kw '{"random_frac":0.5,"context_actions":true}'`.
