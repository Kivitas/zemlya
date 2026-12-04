# Action granularity (plan item 3.5): `actions_per_patch` k = 1 vs 4, linear task

Setup: `python -m benchmarks.run_experiment --task linear --steps 1000 --batch-size 32 --dataset-size 10000 --seeds 4
--eval-episodes 32 --overrides '{"actions_per_patch": K}'` (nano preset, one training seed, 4 eval seeds x 32 episodes,
6 control patches per episode, mean cost per step, lower is better). Raw results: `action_gran_k1.{json,md}`,
`action_gran_k4.{json,md}`.

| k | zero | random | behaviour | policy | plan (CEM) | auto | plan - policy (95% CI) | plan - zero (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.2820 | 0.3417 | 0.2224 | 0.2603 | 0.2844 | 0.2640 | +0.0241 [+0.0155, +0.0353] | +0.0024 [-0.0022, +0.0086] |
| 4 | 0.2775 | 0.3011 | 0.2114 | 0.2720 | 0.2745 | 0.2720 | +0.0025 [-0.0012, +0.0060] | -0.0030 [-0.0071, +0.0005] |

Validation losses at step 1000 were similar (val_latent 0.489 vs 0.523, val_forecast 0.236 vs 0.234).

## What the benchmark supports

- Nothing here shows finer action granularity helps. Neither k reaches the Phase 3 gate: planning does not beat the
  amortised policy, and both stay far from the logged feedback `behaviour` policy (0.222 / 0.211).
- The k=4 `plan - policy` gap is smaller (+0.0025, CI includes 0, vs +0.024), but that comes mostly from the k=4 *policy*
  being slightly worse (0.2720 vs 0.2603), not from planning improving. `plan - zero` is indistinguishable from 0 for both.
- k=4 `auto` equals `policy` exactly, i.e. no row crossed the uncertainty threshold, so it adds nothing.

## Caveats

- One training seed, 1000 steps, nano model, 10k windows: differences of a few thousandths between k=1 and k=4 are within
  what training-seed noise could produce. The CIs only cover evaluation episodes, not training variance.
- k=1 and k=4 are **not paired** with each other: the k=4 environment draws a different number of behaviour-policy
  random numbers during the warm-up history, so the two settings see different episodes (note `zero` differs: 0.2820 vs
  0.2775). Only comparisons within a row (policy vs plan vs zero) are paired.
- The linear plant has a constant gain and a patch-constant optimum, so there is little to gain from within-patch action
  profiles; this task is a poor test of the benefit. The plan was motivated by tasks needing control faster than 32 steps.
- The env was extended for this experiment (`make_env(..., k=4)`): the logged behaviour policy re-decides every
  patch_len/k steps (closed loop, so the data really contain sub-patch variation) and datasets have actions `(N, H*k, A)`.
  The learned policy/planner is executed *open loop* for the whole first patch (its k actions), while the `behaviour`
  baseline is closed loop at sub-step rate, which favours `behaviour` more at k=4 than at k=1. Replanning every sub-step is
  not possible without patch-misaligned contexts and was not tried.
- The action-sensitivity probe (`benchmarks/action_sensitivity.py`) only builds per-patch plans and is skipped for k>1.
- Cost of k: the action embedding input grows to k*A (flatten + MLP), the policy head output to 2*H*k*A, and CEM searches
  an H*k*A-dimensional space with the same sample budget, which makes the search harder.
