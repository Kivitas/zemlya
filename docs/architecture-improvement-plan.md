# Zemlya architecture improvement plan

Date: 2026-12-03. Status: draft for approval. Scope: the whole repo (about 1,200 lines at commit 4e5e503).

## 1. Goals, non-goals

**Goals (all three, in this priority order)**
1. Decision-making that works: CEM plan and auto modes beat the policy, the zero action and random on a closed-loop benchmark.
2. A codebase that is easy to extend: clear module boundaries, tested training, reproducible runs.
3. A better architecture: fix known modelling weaknesses (latent used for rewards, critic never sees imagined data, fixed horizon, attention padding).

**Non-goals**: shipping pretrained weights, matching TimesFM on public forecasting benchmarks, exceeding 500M deployable parameters, adding image/video modalities.

**Anti-goals**: changes that raise the deployable size past the budget, or that make a result look better by changing the benchmark instead of the model.

## 2. Findings (what the current code does)

| # | Finding | Where | Impact |
|---|---|---|---|
| F1 | CEM plan (0.444) is worse than zero action (0.418); only policy helps (0.376) | README eval | The headline feature does not work |
| F2 | Reward/value/forecast heads read **detached** JEPA latents (`decode_detach=True`) | model.py forward | Latent may drop reward-relevant detail; heads cannot shape it |
| F3 | Critic trained on logged hindsight returns only, never on imagined rollouts | model.py forward | No DreamerV3-style improvement loop; value is coarse |
| F4 | Planner scores with a single predictor pass over H patches (no rollout) and caps at `max_horizon_patches` | model.score, predictor | Long horizons impossible; errors not compounded or corrected |
| F5 | Actions are one per patch (32 steps) | data/predictor | Control resolution is coarse |
| F6 | Padding masked in normalization but not in attention | encoder/layers | Padded contexts leak garbage |
| F7 | `forward()` silently substitutes zero actions when none are given, then trains reward/forecast on them | model.py | Wrong supervision for action-conditioned heads |
| F8 | `model.py` mixes loss, inference, scoring, mode dispatch, `auto` index bookkeeping | model.py (242 lines) | Hard to test or change one piece |
| F9 | Training loop: no validation, no resume, no collapse metrics, no EMA check, no tests, bf16 autocast only on CUDA | train.py | Cannot tell if a run is healthy |
| F10 | Only a 1-D linear synthetic task; no held-out real data | data.py, eval_control.py | Cannot measure any improvement honestly |
| F11 | `RoPE` tables recomputed every attention call; `repeat_interleave` for GQA; no KV cache | layers.py | Wasted inference compute, matters for planning loops |
| F12 | `target_encoder` is `Optional` and mutated by `strip_for_inference` | model.py | Type-unsafe state; `encode_goal` branches on it |
| F13 | Presets duplicated in `config.py` and `configs/*.json` | config.py, configs/ | Drift risk |
| F14 | Return-conditioned policy reads one latent; return embedding added to `z_last` | heads.py | Weak conditioning |

## 3. Approaches considered

| Option | Idea | Trade-off |
|---|---|---|
| A. Evaluation first, then fix planner, then refactor (**recommended**) | Build a benchmark and diagnostics before touching the model | Slower first deliverable, but every later change is measurable |
| B. Refactor first | Clean structure, then model changes | Safe, but no evidence the refactor helps the real problem |
| C. Rewrite as a Dreamer-style recurrent world model | Replace the one-shot predictor with an RSSM-like rollout | Highest ceiling, breaks the "all horizons in parallel, cheap planning" selling point |

I recommend A. Option C stays as a stretch item (Phase 6) behind a flag, only if Phase 3 results show one-shot prediction is the bottleneck.

## 4. Phased plan

Each phase ends with a measurable exit gate. Do not start the next phase before the gate passes, except where noted as parallel.

### Phase 0: Safety net and measurement (about 2 to 3 days)
Purpose: make every later change provable.
- 0.1 Add a **benchmark suite** under `benchmarks/`:
  - existing linear regulation task (baseline, kept for continuity)
  - nonlinear task (e.g. cart-pole-like state, saturating actuator) with C>1, A>1
  - delayed-reward task (reward only visible after several patches) to test the value head
  - a forecasting-only task with seasonality, for the forecast head
- 0.2 `eval_control.py` becomes a library plus CLI: multiple seeds, mean and 95% CI, paired comparisons, fixed shocks, saves JSON.
- 0.3 Add training **diagnostics**: latent std and effective rank of `z_ctx`/`z_hat`, EMA-vs-online latent cosine, per-head losses, gradient norms, planner score vs realised return correlation.
- 0.4 Add train/val split, periodic eval, checkpoint with optimizer state and step (resume), deterministic seeding.
- 0.5 Tests: `train.py` end-to-end smoke, config round-trip, padding-mask test (expected to fail until F6 fixed, marked `xfail`), forward-without-actions test.
- 0.6 CI (GitHub Actions): `pytest`, `ruff`, `mypy` (non-blocking at first).
- **Exit gate**: one command reproduces the current README numbers within CI, and a table of baselines exists for all four tasks.

### Phase 1: Correctness fixes (about 2 days, can run parallel to Phase 0 after 0.5)
- 1.1 F7: require `actions` for training reward/forecast heads, or train the action-free forecast with a learned "no-action" token, never zeros.
- 1.2 F6: pass the key-padding mask into attention (SDPA `attn_mask`, combined with causal); mask pooled latents.
- 1.3 F12: split `Zemlya` into an online model and a separate `EMATarget` wrapper; remove `Optional` and `strip_for_inference` mutation (replace with `export_for_inference()` returning a new module).
- 1.4 F13: single source of truth for presets (JSON files generated from, or loaded into, `PRESETS`); test that they match.
- 1.5 F11: cache RoPE tables per (T, device, dtype); replace `repeat_interleave` GQA expansion with `enable_gqa` or `expand`.
- **Exit gate**: all tests pass including the un-`xfail`ed padding test; numerical outputs on the benchmark unchanged where the bug did not apply.

### Phase 2: Restructure (about 3 days)
Target layout:
```
zemlya/
  config.py             config + preset registry
  nn/                   layers.py, attention.py, norms.py
  encoding/             normalize.py, patchify.py, encoder.py
  world/                predictor.py, ema.py, rollout.py
  heads/                forecast.py, critic.py, policy.py
  objectives/           jepa.py, regularizers.py, rl.py, forecast.py
  planning/             score.py, cem.py, modes.py (policy/plan/auto)
  training/             loop.py, schedule.py, diagnostics.py, checkpoint.py
  data/                 synthetic.py, arrays.py
  model.py              thin composition + public API (forecast, act, decide)
```
- 2.1 Move code without changing behaviour; keep `from zemlya import Zemlya` and current method names as the public API.
- 2.2 `Zemlya.forward` becomes: encode, predict, call a list of `Objective` objects, each returning loss and metrics. Weights live in config. New losses become new classes, not edits to `forward`.
- 2.3 Extract `auto` mode into `planning/modes.py` with a small `Selector` (uncertainty threshold, optional budget).
- 2.4 Type hints and docstrings on the public API; `py.typed`.
- **Exit gate**: golden-output test (fixed seed, fixed weights) is bit-identical before and after the move.

### Phase 3: Make the planner work (about 1 to 2 weeks; the core of the project)
Hypotheses from F1 to F4, each tested as an ablation on the Phase 0 benchmark. Keep a change only if it improves planner return with a paired CI that excludes zero.

- 3.1 **Latent shaped by the decision signal** (F2). Ablate `decode_detach`: (a) full detach, (b) reward/value gradient into predictor only, (c) small-weight gradient into encoder, (d) separate stop-grad "decision latent" branch added to the predictor output so JEPA stays pure while rewards get a trainable path. Expect (d) to be the best compromise.
- 3.2 **Imagination training for the critic** (F3). After warm-up, roll the predictor from real contexts using the policy's actions, train value on lambda-returns of imagined latents (the DreamerV3 loop), with the target value network and return normalization. Keep the hindsight-return loss as an auxiliary.
- 3.3 **Reward head resolution**. Replace scalar symlog MSE with a two-hot categorical distribution over symlog bins (DreamerV3), for both reward and value. This directly targets "too coarse to rank nearby plans".
- 3.4 **Planner fixes**: score with a distributional return (mean minus penalties), use more elites and a decaying std, add policy-sampled candidates to the CEM population, and compare CEM against gradient-based action optimisation through the predictor (the predictor is differentiable, so a few Adam steps on actions from the policy plan are nearly free).
- 3.5 **Action granularity** (F5). Add `actions_per_patch` (k) with a learned upsampling of the action embedding, so control is finer than 32 steps. Default k=1 keeps current behaviour.
  *Implemented (flag `actions_per_patch`, default 1):* actions are `(B, H*k, A)`; each patch's k actions are concatenated and embedded by one linear/MLP into the predictor's per-patch embedding (one-shot predictor and stepwise dynamics), the critic reward head and the inverse head use the same flattened view, the policy head emits k actions per patch, and CEM/`plan`/`action` use the finer shape (`plan` is `(B, H*k, A)`, `action` is its first sub-step). See `docs/results/action_granularity.md`.
- 3.6 **Horizon extension** (F4). Add `rollout(z_ctx, actions, extra_patches)` that feeds predicted latents back as context in chunks of `max_horizon_patches` (no retraining first, then fine-tune with a multi-step loss).
- 3.7 **Policy head** (F14). Condition the policy on the full latent sequence (small cross-attention pooling) instead of only the last token; FiLM for the return conditioning.
- 3.8 **Model-error calibration**: check that critic-ensemble disagreement actually correlates with realised error; if not, add dropout-ensemble or a latent-prediction-error head and use that for `auto` mode.
- **Exit gate**: on the linear task, plan beats zero action and policy with a paired 95% CI; on the nonlinear task, plan beats policy. If the gate is missed after 3.1 to 3.4, execute the Phase 6 stretch.

### Phase 4: Forecasting and encoder quality (about 1 week, parallel with Phase 3 from 3.3)
- 4.1 Forecast head: add a decoder from the **non-detached** online latent path option, compare pinball loss and CRPS; add quantile-crossing and calibration (coverage at 10/50/90) metrics.
- 4.2 Longer context via patch-level KV cache and chunked attention; test at 2k and 4k steps.
- 4.3 Variate attention: ablate `variate_every`, add a channel-count generalisation test (train C=3, test C=3 with a different channel order).
- 4.4 Regulariser study: VICReg vs SIGReg on collapse metrics and downstream reward; pick a default from data, not defaults in the README.
- 4.5 Scale study: nano, micro, small on the same tasks, report the compute-vs-return curve to justify preset sizes.
- **Exit gate**: calibrated quantile coverage within 5 points of nominal on the forecasting task.

### Phase 5: Production readiness (about 1 week)
- 5.1 Inference path: `torch.compile` option, bf16/fp16 export, ONNX export test for nano, latency benchmark (ms per `decide` at B=1, 128 samples), planner with fused candidate batching.
- 5.2 Real-data adapters: CSV/Parquet loader with windowing, missing-value masks, and a documented schema; one public dataset example (e.g. a building-energy or inventory control log) with a README section.
- 5.3 Model card style docs: training recipe, known limits, and the honest-evaluation table kept in sync by a script that regenerates it from benchmark JSON.
- 5.4 Packaging: version 0.2.0, changelog, `pip install zemlya[dev]`, pre-commit.

### Phase 6: Stretch (only if the Phase 3 gate fails)
Recurrent or autoregressive latent rollout (RSSM-like), behind `world_model="oneshot" | "rollout"`. Cost: planning latency grows with H; benefit: error correction per step and variable horizons. Decide by the Phase 3 diagnostic on whether the error comes from one-shot prediction at long H.

## 5. Risks

| Risk | Mitigation |
|---|---|
| Benchmarks too easy or too tied to the training generator | Hold-out dynamics families; a task never used for tuning |
| Planner gains vanish at larger presets | Run every Phase 3 ablation on nano and micro |
| Gradient into the latent breaks JEPA (collapse) | Collapse diagnostics from 0.3 gate every change; fall back to option (d) in 3.1 |
| Refactor silently changes numerics | Golden-output test in Phase 2 |
| Imagination training diverges (earlier NaN with symexp) | Keep the clamp, add return normalization and a value target network; NaN guard in the loop |
| Scope creep | Each phase has an exit gate; Phase 6 is conditional |

## 6. Suggested order and effort

Phase 0 and Phase 1 first (about 1 week together), then Phase 2, then Phase 3 with Phase 4 in parallel, then Phase 5. Roughly 5 to 7 weeks for one engineer; Phase 3 carries most of the uncertainty.

## 7. Decisions I made for you (change any of these)

- Measure first (Approach A) rather than refactor first.
- Public API names (`forecast`, `act`, `decide`, `plan`) stay stable through the refactor.
- The 500M deployable budget is a hard constraint on every change.
- New benchmarks are added alongside the existing one; the old table in the README stays as a historical baseline.

## 8. First concrete step

Phase 0.1 and 0.2: the benchmark suite and multi-seed evaluator. Nothing else should change until the baseline table exists.

## 9. Outcome (2026-12-04)

| Phase | Status |
|---|---|
| 0 measurement | Done: 4 benchmark tasks, paired multi-seed evaluator, diagnostics, validation/resume, tests, CI |
| 1 correctness | Done: missing-actions fix, EMATarget split, attention padding mask, RoPE cache, single-source presets |
| 2 restructure | Done: subpackages, pluggable objectives, golden-output and legacy-checkpoint tests |
| 3 planner | **Gate not met.** Diagnosed (action-insensitive predictor, noisy value head, CEM exploitation); flags and planner options added default-off; plan beats policy only with fully random logged actions on linear |
| 3 deferred | 3.8 uncertainty calibration done (no signal predicts plan benefit); 3.5 `actions_per_patch` implemented, default 1; k=4 gave no measurable gain on linear (`docs/results/action_granularity.md`) |
| 4 forecasting | Done incl. 2k context, channel generalisation and `small` preset study (`forecast_study.md` Part 2); calibration gate met |
| 5 production | Done: ONNX/int8/compile export, latency benchmark, tabular adapter, docs, changelog, version 0.2.0; planner half precision supported (bf16 about 1.7-2x faster) |
| 6 stretch | Done and confirmed on linear: opt-in `world_model="stepwise"`; over 4 training seeds plan beats policy by -0.037 [-0.047, -0.028] (`docs/results/stepwise_seeds.md`), best with planner `value_weight` in [0, 0.25]; one-shot plan never beats policy. Nonlinear fixed by `action_in_context` (previous actions in encoder context): plan 0.21-0.24 vs zero 0.303, 2 seeds (`nonlinear_action_history.md`). Defaults unchanged |

Caveat on all results: single training seed per arm, nano preset, synthetic tasks.
