# Stepwise world model: multi-training-seed confirmation (linear task)

Question: does `world_model="stepwise"` (+ `value_slow_target`, `random_frac=0.5` logs) make CEM plan beat the policy on the
linear task, beyond the single training seed in `rollout_ablation.md`?

## Setup
* nano, 1500 steps, batch 32, 20000 logged episodes with `random_frac=0.5`, linear task, horizon 4, 8 eval seeds x 32 episodes
  (256 paired episodes per run; same eval episodes for every training seed). Eval seeds are fixed, so `zero` is identical across runs.
* **Training seeds 1, 2, 3, 4** (independent initialisation/batches; dataset seed 0 shared) for each arm:
  `stepwise` (`world_model=stepwise, value_slow_target=true`) and `oneshot` (defaults; as in the earlier control, no slow value target).
  Checkpoint trained once per (arm, seed); only the planner `value_weight` differs between eval runs (`--reuse`).
* `value_weight` in {0, 0.25} chosen a priori, both reported. (The extra 1.0 = current planner default is a post-hoc robustness check, stepwise only.)
* Aggregation `benchmarks/seed_study.py`: mean over training seeds of paired per-episode differences; 95% CI from a two-level
  bootstrap (resample training seeds, then episodes within each chosen seed; 5000 reps). A seeds-only CI (bootstrap of the 4 seed
  means) is also shown; with n=4 seeds both are coarse (the seeds-only CI of 4 points is at best a descriptive range).
* Raw: `docs/results/stepwise_seeds_<arm>_s<seed>_vw<vw>.json`; table: `stepwise_seeds_table.md`.
  Reproduce: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name stepwise_seeds_stepwise_s1_vw0.0 --task linear --policies zero,policy,plan --overrides '{"world_model":"stepwise","value_slow_target":true,"plan_kw":{"value_weight":0.0}}' --data-kw '{"random_frac":0.5}' --train-seed 1 --out-dir /tmp/zemlya_runs/stepwise_seeds_stepwise_s1 --reuse`, then `python -m benchmarks.seed_study`.

## Results (cost, lower is better)

| model | value_weight | contrast | n seeds | mean (cost, lower better) | 95% CI seeds+episodes | 95% CI seeds only | per-seed means | CI excludes 0 |
|---|---|---|---|---|---|---|---|---|
| oneshot | 0.0 | plan-policy | 4 | +0.0043 | [-0.0042, +0.0124] | [-0.0031, +0.0113] | +0.002, +0.009, -0.007, +0.014 | no |
| oneshot | 0.0 | plan-zero | 4 | -0.0147 | [-0.0237, -0.0070] | [-0.0220, -0.0074] | -0.018, -0.009, -0.026, -0.006 | yes |
| oneshot | 0.0 | policy-zero | 4 | -0.0190 | [-0.0231, -0.0155] | [-0.0197, -0.0184] | -0.020, -0.018, -0.018, -0.019 | yes |
| oneshot | 0.25 | plan-policy | 4 | +0.0323 | [+0.0198, +0.0455] | [+0.0228, +0.0417] | +0.029, +0.039, +0.044, +0.017 | yes |
| oneshot | 0.25 | plan-zero | 4 | +0.0133 | [-0.0003, +0.0275] | [+0.0032, +0.0233] | +0.008, +0.021, +0.026, -0.002 | no |
| oneshot | 0.25 | policy-zero | 4 | -0.0190 | [-0.0231, -0.0155] | [-0.0197, -0.0184] | -0.020, -0.018, -0.018, -0.019 | yes |
| stepwise | 0.0 | plan-policy | 4 | -0.0375 | [-0.0474, -0.0279] | [-0.0419, -0.0324] | -0.037, -0.044, -0.030, -0.040 | yes |
| stepwise | 0.0 | plan-zero | 4 | -0.0565 | [-0.0698, -0.0440] | [-0.0616, -0.0511] | -0.055, -0.063, -0.048, -0.060 | yes |
| stepwise | 0.0 | policy-zero | 4 | -0.0190 | [-0.0227, -0.0157] | [-0.0199, -0.0181] | -0.018, -0.020, -0.018, -0.020 | yes |
| stepwise | 0.25 | plan-policy | 4 | -0.0367 | [-0.0470, -0.0267] | [-0.0414, -0.0297] | -0.039, -0.042, -0.027, -0.039 | yes |
| stepwise | 0.25 | plan-zero | 4 | -0.0557 | [-0.0695, -0.0429] | [-0.0607, -0.0484] | -0.057, -0.062, -0.045, -0.059 | yes |
| stepwise | 0.25 | policy-zero | 4 | -0.0190 | [-0.0227, -0.0157] | [-0.0199, -0.0181] | -0.018, -0.020, -0.018, -0.020 | yes |
| stepwise | 1.0 | plan-policy | 4 | -0.0252 | [-0.0402, -0.0075] | [-0.0360, -0.0083] | -0.038, -0.030, -0.000, -0.033 | yes |
| stepwise | 1.0 | plan-zero | 4 | -0.0442 | [-0.0618, -0.0252] | [-0.0545, -0.0270] | -0.056, -0.050, -0.018, -0.053 | yes |
| stepwise | 1.0 | policy-zero | 4 | -0.0190 | [-0.0227, -0.0157] | [-0.0199, -0.0181] | -0.018, -0.020, -0.018, -0.020 | yes |

| model | value_weight | zero | policy | plan (mean abs cost over seeds) |
|---|---|---|---|---|
| oneshot | 0.0 | 0.2975 | 0.2785 | 0.2828 |
| oneshot | 0.25 | 0.2975 | 0.2785 | 0.3108 |
| stepwise | 0.0 | 0.2975 | 0.2785 | 0.2409 |
| stepwise | 0.25 | 0.2975 | 0.2785 | 0.2418 |
| stepwise | 1.0 | 0.2975 | 0.2785 | 0.2533 |

## Conclusion

* **Confirmed.** For stepwise, plan beats the same-checkpoint policy in all 4 of 4 training seeds, for both a-priori value weights:
  plan-policy = -0.0375 [-0.047, -0.028] (vw 0) and -0.0367 [-0.047, -0.027] (vw 0.25); plan-zero about -0.056 [-0.07, -0.044].
  CIs exclude 0 over training seeds AND episodes, and the seeds-only CIs do too. The effect is highly consistent (per-seed
  -0.030 to -0.044). Mean plan cost 0.241 vs policy 0.2785 vs zero 0.2975.
* **The effect is the stepwise model, not the planner setting.** One-shot with `value_weight=0` shows plan-policy +0.004
  [-0.004, +0.012] (no difference; plan beats zero by -0.015 but not the policy), and with `value_weight=0.25` plan is *worse*
  than policy (+0.032 [+0.020, +0.046]) and not better than zero. So value weighting matters for one-shot but not for stepwise
  (0 vs 0.25 differ by <0.002).
* The policy itself is essentially unchanged across arms/seeds (0.2785 average, only ~-0.019 vs zero); plan quality is where stepwise helps.
* Caveats: one task (linear), nano, one dataset; nonlinear was not re-tested (earlier single-seed stepwise plan was still worse
  than zero there). 4 seeds is a small number for seed-level inference. The one-shot control lacks the slow value target, so
  "stepwise vs one-shot" bundles that flag. Runs were done under heavy CPU contention and, for part of the time, while the
  working tree had concurrent uncommitted edits to `zemlya/` and `benchmarks/` by other work (this study's first
  `vw0.0` evals for seed 1 crashed on a transient `action_in_context` attribute error and were re-run unchanged); I did not
  verify bit-identity of planner code between early and late runs, but results are homogeneous across seeds run at different times.
* Action sensitivity (cos at `vw0` runs): stepwise 0.24-0.27, one-shot 0.19 in all seeds (consistent with the earlier ablation).

## Planner default check (post-hoc, because the criterion was met)

Current planner default is `value_weight=1.0`. Stepwise with `value_weight=1.0` (same 4 checkpoints):
plan-policy -0.0252 [-0.040, -0.008], plan-zero -0.0442 [-0.062, -0.025]; one seed (s3) is near 0 vs policy (-0.000).
Still beats policy but ~0.012 worse in plan cost (0.2533) than vw 0 / 0.25 (0.241 / 0.242) and less consistent.
**Recommendation (no config change made):** for `world_model="stepwise"` use planner `value_weight` in [0, 0.25] (0.25 keeps
a value signal at no measurable cost on this task); leave the one-shot default alone. Do not extrapolate to nonlinear tasks.
