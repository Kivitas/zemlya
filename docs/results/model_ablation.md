# Model-flag ablation (linear task, nano, 1500 steps, 1 training seed)

Command per run: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name abl_<id> --task linear --overrides '<json>'`
(script: `benchmarks/ablate_models.sh`). 8 eval seeds x 32 paired episodes; cost, lower is better; 95% bootstrap CIs.

| run | overrides | policy | plan | plan - zero [CI] | plan - policy [CI] |
|---|---|---|---|---|---|
| baseline | none | 0.2610 | 0.3272 | +0.030 [+0.010, +0.051] | +0.066 [+0.044, +0.092] |
| twohot | critic_dist=twohot | 0.2672 | 0.3318 | +0.034 [+0.006, +0.062] | +0.065 [+0.042, +0.090] |
| predictor | decision_latent=predictor | 0.2683 | 0.4895 | +0.192 [+0.133, +0.262] | +0.221 [+0.154, +0.303] |
| branch03 | decision_latent=branch, decision_grad_scale=0.3 | 0.2617 | 0.3024 | +0.005 [-0.002, +0.012] | +0.041 [+0.024, +0.063] |
| imag05 | imagination_weight=0.5, start 300 | 0.2629 | 0.3108 | +0.013 [-0.003, +0.030] | +0.048 [+0.033, +0.066] |

## Interpretation

- **No flag makes planning beat the policy.** Every `plan - policy` interval is entirely above zero (plan is worse).
- Two flags shrink the gap: `branch` (0.041) and `imagination` (0.048) bring plan to statistically zero-action level
  (CI includes 0) but not below it. They are real but small improvements over baseline (0.066); with one training seed
  they are not confirmed.
- `twohot` changes nothing. `decision_latent=predictor` hurts plan strongly (0.49): letting reward/value gradients reshape
  the predictor without a separate branch makes the model easier for CEM to exploit.
- Policy cost is flat across runs (0.261-0.268), so these flags do not change the amortized policy.
- The planner diagnosis (`planner_diagnosis.md`) explains why: the predictor's action-induced latent change has cosine
  0.19 (linear) / 0.014 (nonlinear) with the truth, and the noisy value head dominates the score. Heads on top of an
  action-insensitive predictor cannot rank actions, so head-side changes (twohot, imagination) cannot fix it.

## Decision

Keep all flags default-off (no evidence for changing defaults). Next step (Phase 3b): make the predictor action-sensitive
(per-layer action conditioning, inverse-dynamics auxiliary loss, more exploratory logged actions) and down-weight the value
term in `score()`. Not run: seed-1 confirmation and nonlinear runs, because no linear improvement reached the policy.
