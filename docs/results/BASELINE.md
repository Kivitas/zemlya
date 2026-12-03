# Baseline (current defaults, no overrides)

Setup: preset `nano` (6.3M deployable params), context 128 (4 patches of 32), dataset horizon 4 patches, 20000 logged
episodes, 1500 steps, batch 32, 1 training seed (0), 5% val split. Evaluation: 8 eval seeds x 32 episodes = 256 paired
episodes, 6 decision steps, shock 2.0, planning horizon 4, CEM defaults (128 samples, 3 iters, pessimism 1.0).
Cost: lower is better. CIs are 95% bootstrap over episodes; diffs are paired (policy minus reference).
Reproduce: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name baseline_linear --task linear`
(and `--task nonlinear`).

| run | task | policy | cost | 95% CI | diff vs zero | diff vs policy | verdict vs policy |
|---|---|---|---|---|---|---|---|
| baseline_linear | linear | zero | 0.2975 | [0.2259, 0.3819] | +0.0000 [+0.0000, +0.0000] | +0.0365 [+0.0233, +0.0531] | worse |
| baseline_linear | linear | random | 0.3491 | [0.2733, 0.4424] | +0.0516 [+0.0334, +0.0715] | +0.0881 [+0.0651, +0.1179] | worse |
| baseline_linear | linear | behaviour | 0.2188 | [0.1722, 0.2713] | -0.0787 [-0.1129, -0.0510] | -0.0422 [-0.0604, -0.0271] | better |
| baseline_linear | linear | policy | 0.2610 | [0.2012, 0.3301] | -0.0365 [-0.0531, -0.0233] | +0.0000 [+0.0000, +0.0000] | - |
| baseline_linear | linear | plan | 0.3272 | [0.2566, 0.4112] | +0.0297 [+0.0096, +0.0513] | +0.0661 [+0.0444, +0.0919] | worse |
| baseline_linear | linear | auto | 0.3250 | [0.2567, 0.4052] | +0.0275 [+0.0082, +0.0494] | +0.0639 [+0.0440, +0.0878] | worse |
| baseline_nonlinear | nonlinear | zero | 0.3032 | [0.2797, 0.3281] | +0.0000 [+0.0000, +0.0000] | -0.0005 [-0.0044, +0.0031] | unclear |
| baseline_nonlinear | nonlinear | random | 0.4101 | [0.3877, 0.4347] | +0.1069 [+0.0859, +0.1291] | +0.1064 [+0.0855, +0.1279] | worse |
| baseline_nonlinear | nonlinear | behaviour | 0.2642 | [0.2499, 0.2787] | -0.0390 [-0.0607, -0.0186] | -0.0396 [-0.0620, -0.0188] | better |
| baseline_nonlinear | nonlinear | policy | 0.3038 | [0.2806, 0.3283] | +0.0005 [-0.0031, +0.0044] | +0.0000 [+0.0000, +0.0000] | - |
| baseline_nonlinear | nonlinear | plan | 0.4423 | [0.4135, 0.4752] | +0.1391 [+0.1163, +0.1646] | +0.1386 [+0.1155, +0.1631] | worse |
| baseline_nonlinear | nonlinear | auto | 0.4253 | [0.3962, 0.4585] | +0.1221 [+0.0997, +0.1467] | +0.1216 [+0.0996, +0.1457] | worse |

## Interpretation

- **Planning does not work at baseline.** On linear, `plan` is significantly worse than both `zero` (+0.030, CI
  [+0.010, +0.051]) and `policy` (+0.066). On nonlinear it is far worse than zero and policy (+0.139, CI excludes 0),
  and even worse than random. `auto` (uncertainty-gated planning) inherits the same failure on both tasks.
- **The policy head helps only on linear.** `policy` beats `zero` (-0.037, CI excludes 0) but stays well short of the
  `behaviour` data-generating controller (0.219). On nonlinear, `policy` is indistinguishable from `zero`.
- The `behaviour` policy beats everything, so a learnable signal exists and headroom is large (nonlinear: 0.264 vs 0.303).
- Phase 3 exit gate (plan beats zero and policy on linear, plan beats policy on nonlinear) is **not met**.
- Caveats: single training seed, so between-run variance is not captured (CIs cover eval episodes only); a Phase 3
  change should be confirmed on a second training seed (`--train-seed 1`).
- Val losses at end (linear): reward 0.0013, value 0.316, policy -0.679; (nonlinear): reward 0.0059, value 0.0022, policy -0.0003.

## Timings (4 shared cores, 2 torch threads, other agents running concurrently)

| stage | linear | nonlinear |
|---|---|---|
| dataset build (20000 eps, cached in /tmp/zemlya_cache) | ~1 s | ~1 s |
| training 1500 steps | 246 s | 432 s |
| evaluation (6 policies x 256 episodes; plan/auto dominate) | 388 s | 327 s |
| total per run | ~11 min | ~13 min |
