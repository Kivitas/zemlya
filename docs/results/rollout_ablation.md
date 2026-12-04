# Step-wise latent dynamics (`world_model="stepwise"`) ablation

Setup identical to BASELINE.md (nano, 1500 steps, batch 32, 20000 logged episodes, 8 eval seeds x 32 paired episodes, horizon 4,
1 training seed; cost lower is better; paired 95% bootstrap CIs; raw JSONs `docs/results/rollout_*.json`).
Reproduce: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name rollout_<id> --task <t> --policies zero,policy,plan
--overrides '{"world_model":"stepwise","value_slow_target":true,"plan_kw":{"value_weight":0.0}}' [--data-kw '{"random_frac":0.5}']`.

## What was implemented

* `zemlya/world/dynamics.py::LatentDynamics`: causal transformer over `[context latents | step tokens]`; step token h =
  `Linear([z_{h-1}, action_emb(a_h)])`, every block FiLM-modulated by `action_emb(a_h)`, residual output `z_h = z_{h-1} + out`.
  Same call signature as `LatentPredictor` (`(B,N,D),(B,H,A) -> (B,H,D)`), so `imagine/score/forecast/plan` are untouched; it has
  no horizon cap, so `rollout_latents` calls it directly for long horizons. Deployable nano params 6.6M (one-shot 6.3M).
* Training (`world_model="stepwise"`): `z_hat` is the free-running rollout (own predictions fed back, BPTT) and drives every
  downstream loss/regulariser; `LatentObjective` weight is `w_latent * w_free`; new `TeacherForcedObjective` (`w_tf`, EMA-target
  previous latents, one parallel causal pass). Defaults `w_tf = w_free = 1`. `"oneshot"` stays the default; golden test bit-identical.
* `value_slow_target` (default off): the hindsight lambda-return bootstraps from the slow EMA value copy. Added because the
  bootstrapped value loss diverged in the first stepwise run (val_value 4.6 vs 0.003 with the flag) and the value head dominates `score()`.
* `benchmarks/run_experiment.py`: `--reuse` (evaluate an existing checkpoint) and extra `plan_kw` keys (e.g. `value_weight`) forwarded to `decide(mode="plan")`.
* Tests: `tests/test_rollout_model.py`.

## Results

Linear (zero 0.2975, baseline policy 0.2610, baseline plan 0.3272):

| run | data | flags | policy | plan | plan - policy [CI] | plan - zero [CI] | cos | var ratio | rho score |
|---|---|---|---|---|---|---|---|---|---|
| baseline (one-shot) | confounded | - | 0.2610 | 0.3272 | +0.066 [+0.044, +0.092] | +0.030 [+0.010, +0.051] | 0.16 | 1.16 | 0.17 |
| step_linear | confounded | stepwise | 0.2622 | 0.2803 | +0.018 [-0.000, +0.037] | -0.017 [-0.047, +0.007] | 0.24 | 0.50 | 0.09 |
| step_vs_linear | confounded | + slow value | 0.2629 | 0.2973 | +0.034 [+0.023, +0.048] | -0.000 [-0.008, +0.007] | 0.25 | 0.51 | 0.43 |
| step_vs_rf100_linear | random_frac 1.0 | + slow value | 0.2969 | 0.3108 | +0.014 [-0.003, +0.029] | +0.013 [-0.004, +0.029] | 0.26 | 0.39 | 0.41 |
| step_vs_rf50_linear (4 seeds) | random_frac 0.5 | + slow value | 0.2635 | 0.2582 | -0.005 [-0.012, +0.002] | -0.024 [-0.033, -0.015] | 0.25 | 0.41 | 0.51 |
| **step_vs_rf50_vw0_linear** | random_frac 0.5 | + slow value, planner `value_weight=0` | 0.2746 | **0.2432** | **-0.031 [-0.051, -0.017]** | **-0.054 [-0.081, -0.033]** | 0.25 | 0.41 | 0.51 |
| oneshot_rf50_vw0_linear (control) | random_frac 0.5 | one-shot, `value_weight=0` | 0.2763 | 0.2878 | +0.012 [+0.005, +0.020] | -0.010 [-0.014, -0.006] | 0.18 | 0.65 | 0.36 |

Best arm vs the *baseline* policy (same 256 paired episodes): plan - baseline_policy = **-0.018 [-0.029, -0.009]**; vs
behaviour controller (0.219) still +0.024 [+0.016, +0.034].

Nonlinear (zero 0.3032, baseline policy 0.3038, baseline plan 0.4423):

| run | data | policy | plan | plan - policy [CI] | cos | var ratio |
|---|---|---|---|---|---|---|
| step_vs_rf50_vw0_nonlinear | random_frac 0.5, `value_weight=0` | 0.3052 | 0.3589 | +0.054 [+0.034, +0.073] | 0.03 | 0.02 |

## Interpretation

* **Gate reached on linear, one training seed:** stepwise + slow value target + `random_frac=0.5` logs + planner `value_weight=0`
  gives plan 0.2432, below zero (-0.054) and below both the same-run policy (-0.031) and the baseline-data policy 0.2610
  (-0.018), with paired CIs excluding 0. **Not reached on nonlinear**: plan 0.359 is better than the baseline plan (0.442)
  but still worse than zero/policy.
* **The step-wise model does help, but it is not a standalone fix.** Same planner setting (`value_weight=0`) and data: one-shot
  plan 0.2878 (worse than its policy), stepwise 0.2432. On 4-seed checks with the baseline planner settings and confounded data, one-shot
  plan with `value_weight=0` was 0.2965 vs zero 0.2820 (worse), stepwise 0.2631 (-0.019 vs zero, CI excludes 0). The control is not
  perfectly clean (the one-shot checkpoint has no slow value target; checkpoints differ in training run).
* **Action-sensitivity moved modestly**: cosine 0.16-0.19 -> 0.24-0.26, reward-head rho 0.27-0.44 -> 0.45-0.60. The predicted
  action effect is still 40-50% of the true variance (one-shot reached ~1.0 on some arms), so "ignores actions" is only partially fixed
  and the cosine metric remains a poor predictor of closed-loop results (stepwise + confounded data: cos 0.25, plan = zero).
* **Value head is the binding constraint on linear.** The score is dominated by the bootstrapped value (real return variation is in the reward
  sum). The slow value target removed the divergence and lifted rho(score) 0.09 -> 0.43-0.51, but plan still only wins when the terminal value is
  switched off in the planner (`value_weight=0`; planning module option, not a model change).
* **Data matters as before**: confounded logs (plan ~ zero), fully random logs (policy collapses to zero, plan 0.311 worse), mixed 0.5 works best.
* **Nonlinear fails for an identifiability reason, not (only) the predictor**: the actuator sign per episode is random (`B ~ +-`) and the behaviour
  policy `u = -gain*B x/|B|` makes the closed-loop state dynamics independent of that sign; the context contains states only, no past actions,
  so the direction of an action's effect cannot be inferred. Predicted action-effect variance is 2% of the true one (cos 0.03).
  Fixing this needs action history in the context (model input change), not a different rollout.
* Costs: step-wise forward is H sequential passes (O(H^2) tokens, no KV cache); training ~1.5-2x one-shot predictor cost in these runs;
  planning latency grows with H (not benchmarked here). Parameters +0.3M (6.6M vs 6.3M deployable nano).
* Caveats: single training seed per arm; the winning arm is one of 7 variants; the planner option `value_weight=0` was chosen after seeing
  the 4-seed result on a stepwise checkpoint (not independently confirmed on a second training seed or on unseen eval seeds); 8 eval seeds are
  shared across arms.

## Recommendation

Keep `world_model="oneshot"` as default. For decision tasks with state-only contexts and exploratory logs, use
`world_model="stepwise"`, `value_slow_target=true`, `random_frac ~0.5` data and plan with `value_weight=0` (or a down-weighted value);
confirm on a second training seed before adopting. Next steps: action history in the encoder context (nonlinear), a calibrated
value/uncertainty term replacing `value_weight=0`, KV-cached step-wise rollout for latency.
