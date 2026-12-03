# Policy head: attention pooling over context latents and FiLM return conditioning

Flags (all default off): `policy_pool: "attn"` (learned-query cross-attention over ALL context latents, `policy_attn_layers`
layers, zero-init output projection so it starts equal to `"last"`; padded patches are masked) and `policy_film: true`
(zero-init FiLM scale/shift from the return embedding instead of adding the embedding to the latent; the return is
therefore ignored at init and has to be learned). Deploy size, nano: 6.30M (default) -> 6.57M (attn, +4.2%) -> 6.70M
(attn+film, +6.2%).

Setup identical to BASELINE.md (nano, 1500 steps, batch 32, 20k episodes, train seed 0, 8 x 32 paired eval episodes,
policies zero/policy/behaviour). Cost: lower is better. Differences are paired over episodes, 95% bootstrap CI.
Baseline is `baseline_{linear,nonlinear}.json` (same data, seed, eval episodes). Single training seed per arm.

| task | arm | zero | policy | behaviour | policy - zero | policy - behaviour | policy - baseline policy |
|---|---|---|---|---|---|---|---|
| linear | baseline (last) | 0.2975 | 0.2610 | 0.2188 | -0.0365 [-0.0531, -0.0233] | +0.0422 [+0.0271, +0.0604] | 0 |
| linear | attn | 0.2975 | 0.2653 | 0.2188 | -0.0322 [-0.0471, -0.0202] | +0.0465 [+0.0301, +0.0665] | +0.0043 [+0.0026, +0.0063] |
| linear | film | 0.2975 | 0.2690 | 0.2188 | -0.0285 [-0.0418, -0.0186] | +0.0502 [+0.0320, +0.0723] | +0.0079 [+0.0042, +0.0125] |
| linear | attn+film | 0.2975 | 0.2672 | 0.2188 | -0.0303 [-0.0435, -0.0201] | +0.0483 [+0.0303, +0.0701] | +0.0061 [+0.0026, +0.0107] |
| nonlinear | baseline (last) | 0.3032 | 0.3038 | 0.2642 | +0.0005 [-0.0031, +0.0044] | +0.0396 [+0.0188, +0.0620] | 0 |
| nonlinear | attn | 0.3032 | 0.3055 | 0.2642 | +0.0023 [-0.0007, +0.0055] | +0.0413 [+0.0211, +0.0635] | +0.0018 [-0.0021, +0.0057] |
| nonlinear | film | 0.3032 | 0.3026 | 0.2642 | -0.0006 [-0.0038, +0.0025] | +0.0384 [+0.0176, +0.0596] | -0.0012 [-0.0056, +0.0030] |
| nonlinear | attn+film | 0.3032 | 0.3029 | 0.2642 | -0.0004 [-0.0038, +0.0030] | +0.0387 [+0.0177, +0.0608] | -0.0009 [-0.0060, +0.0042] |

Validation policy NLL (train log, lower better): linear -0.679 baseline, -0.682 attn, -0.693 film, -0.690 attn+film;
nonlinear about 0 for every arm (-0.0003 / +0.006 / -0.003 / -0.018).

## Interpretation

- **No arm closes the gap to `behaviour`.** The policy stays 0.038-0.050 above behaviour on both tasks, with CIs that
  exclude zero. On linear, every variant is slightly *worse* than the baseline head in closed-loop cost (+0.004 to +0.008,
  CIs exclude 0), even though validation NLL improves marginally (-0.679 -> -0.68..-0.69). A better imitation fit does
  not translate into lower control cost, and the differences are small relative to what a second training seed would
  likely move (not measured).
- **Nonlinear: no effect.** All arms are indistinguishable from `zero` (and from the baseline policy); the policy NLL is
  ~0, i.e. the head learns almost nothing beyond a roughly constant action whatever the pooling or conditioning. The
  bottleneck is not which latents the head can read.
- Hypothesis (untested): the behaviour policy is a function of the *current state / recent error*, which the last latent
  already encodes; the gap to behaviour comes from the encoder representation (the policy loss is stop-grad into the
  encoder in `decision_latent="detach"`) or from model/data size, not from the head's access to history.
- FiLM zero-init makes the return conditioning start inert; with 1500 steps it did not help (and `film` alone was the
  worst linear arm).

## Recommendation

Keep `policy_pool="last"` and `policy_film=False` as defaults; the flags are kept (default off, tested) for larger
models/longer training. Next steps likelier to matter than head architecture: let the policy loss reach the encoder
(`decision_latent="full"` for the policy only) or train a behaviour-only policy on the behaviour subset of the log,
and multi-seed confirmation before drawing finer conclusions.

Reproduce: `OMP_NUM_THREADS=2 python -m benchmarks.run_experiment --name policyhead_attn_linear --task linear
--policies zero,policy,behaviour --overrides '{"policy_pool":"attn"}'` (JSONs in this directory).
