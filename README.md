# Zemlya

A **JEPA-style latent decision & prediction architecture** for small models (**< 500M parameters**).
Architecture only: no pretrained weights are shipped. It is *inspired by* Google's TimesFM
(patched decoder-only transformer, quantile outputs) -- it is not a TimesFM port.

### Design lineage (what was borrowed from where)
| idea | from | in Zemlya |
|---|---|---|
| Latent prediction, EMA target, anti-collapse | JEPA family ([V-JEPA 2](https://arxiv.org/html/2506.09985v1), [LeWorldModel](https://arxiv.org/html/2603.19312)) | `ContextEncoder` + `LatentPredictor`; `regularizer = vicreg \| sigreg` |
| Goal-conditioned latent planning, MPC warm start | [JEPA-WM study](https://arxiv.org/html/2512.24497v2), DINO-WM | `decide(goal_future=..., init_plan=...)` |
| Patched causal transformer, cross-series attention, 9 monotone quantiles | Google [TimesFM-3](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) / [TimesFM](https://github.com/google-research/timesfm) | channel x patch grid, `VariateBlock`, `ForecastHead` |
| One model = world model *and* behavior policy | Microsoft [WHAM / Muse](https://www.microsoft.com/en-us/research/?p=1122837) | `imagine()` (world) + `act()` (policy) + `decide()` (both) |
| Symlog targets, critic trained on imagined latents, lambda-returns | Google/DeepMind [DreamerV3](https://arxiv.org/html/2301.04104v2) | `CriticHead`, `losses.symlog/lambda_returns` |
| Search with value + policy prior | DeepMind MuZero (secondary source only) | CEM warm-started by policy, terminal value in `score()` |
| Return-conditioned policy | Decision Transformer (from memory; not found in my searches) | `PolicyHead(ret=...)`, hindsight return, conditioning dropout |
| Forecaster as a component of offline decision-making | [FORL](https://arxiv.org/abs/2512.01987) | forecast head shares the latent used for planning |

Extras: critic **ensemble disagreement** = epistemic-uncertainty penalty (`pessimism`), forecast quantile spread = risk penalty
(`risk_aversion`), and **adaptive compute** (`mode="auto"`: cheap policy first, CEM search only where uncertainty is high).

## Idea

Predict in **latent space**, not in signal space, then decide by searching over imagined futures.

```
context (B,T,C) --instance-norm--> patches --> [Online causal encoder] --> z_ctx
                                                                              |
candidate actions (B,H,A) -------------------------------> [Latent predictor] --> z_hat (B,H,D)
                                                                              |         |
future --> [EMA target encoder, stop-grad] --> z_tgt  ---- latent loss -------+         +--> forecast head (quantiles)
                                                                                          +--> reward head
z_ctx[:, -1] (+ desired return) --> policy head (action prior, warm-starts planner)
decision = policy | CEM | auto; score = sum gamma^h r_h + gamma^H V(z_H) - pessimism*ensemble_std - risk*quantile_spread
```

Why this suits small models:
- **One encoder pass per decision**; candidates only touch the narrow predictor (~15-20% of params).
- **No autoregressive decoding** -- all H future latents are predicted in parallel.
- **Heads read stop-grad latents** by default (`decision_latent="detach"`; legacy `decode_detach=False` maps to `"full"`), so the JEPA objective stays pure.

| Config flag (default) | Effect |
|---|---|
| `decision_latent` (`"detach"`) | `"predictor"`: reward/value/forecast grads reach the predictor, not the encoder; `"full"`: everywhere; `"branch"`: zero-init residual adapter on z for reward/value, grads reach the predictor only through it, scaled by `decision_grad_scale` (1.0) |
| `critic_dist` (`"scalar"`) | `"twohot"`: reward/value as two-hot categorical over `critic_bins` (41) symlog bins in [-8, 8]; `reward()`/`value()` still return scalar symlog expectations |
| `imagination_weight` (`0.0`) | >0: imagined lambda-return value loss with EMA value target (`critic_ema` 0.98) and return-scale normalization, active from `imagination_start_step` (call `model.set_step(n)`; the train loop does) |
- **Anti-collapse**: EMA target + VICReg variance/covariance terms.
- **Risk-aware**: forecast quantile spread penalizes uncertain plans (`risk_aversion`).
- GQA, RoPE, RMSNorm, SwiGLU; instance norm with level/scale fed back as a token bias.

## Presets (deployable = encoder + predictor + heads)

| preset | deployable (C=1) | C=8 | + EMA copy while training (C=1) |
|-------|---:|---:|---:|
| nano  | 6.3M   | ~7.1M  | 10.8M  |
| micro | 32.6M  | ~36.3M | 56.5M  |
| small | 98.6M  | ~108.8M| 174.7M |
| base  | 222.9M | ~245M  | 401.3M |
| max   | 408.8M | ~449M  | 754.6M |

The EMA target encoder is training-only (`model.export_for_inference()` returns a copy without it; `strip_for_inference()` is a deprecated in-place alias). `python scripts/count_params.py` reprints this.

## Usage

```bash
pip install -e .
pytest -q
python -m zemlya.train --preset nano --steps 300          # synthetic control task
```

```python
import torch
from zemlya import Zemlya, ZemlyaConfig
from zemlya.inference import load

model = load("runs/zemlya/zemlya.pt")
ctx = torch.randn(1, 512, 1)                              # (B, T, C), T multiple of patch_len
q = model.forecast(ctx, horizon_steps=96)                 # (B, 96, C, n_quantiles)
d = model.decide(ctx, mode="policy", target_return=-0.5)      # fast, amortized
d = model.decide(ctx, mode="plan", horizon_patches=4, risk_aversion=0.5)
d = model.decide(ctx, mode="auto", uncertainty_threshold=0.05)  # search only when unsure
setpoint = torch.zeros(1, 4 * 32, 1)                      # desired future trajectory
d = model.decide(ctx, horizon_patches=4, goal_future=setpoint, goal_weight=1.0)
d["action"], d["plan"], d["score"]
```

Own data: `.npz` with `context (N,T,C)`, `future (N,H*P,C)`, optional `actions (N,H,A)` (one per future patch),
`rewards (N,H)`, `context_mask (N,T)` -> `--npz file.npz`. Discrete actions: one-hot them into `action_dim`.

## Layout

```
zemlya/config.py      config + presets            zemlya/model.py      Zemlya: thin composition + public API
zemlya/nn/            RMSNorm/RoPE/SwiGLU/MLP (layers), GQA + blocks (attention)
zemlya/encoding/      normalize/patchify, ContextEncoder
zemlya/world/         LatentPredictor, EMATarget (+ legacy key remap)
zemlya/heads/         forecast, critic (reward/value), policy
zemlya/objectives/    Objective + ForwardContext; jepa, regularizers (VICReg/SIGReg), forecast, rl
zemlya/planning/      score, cem (planner), modes (policy/plan/auto + Selector)
zemlya/training/      loop (`python -m zemlya.train`), diagnostics
zemlya/data/          synthetic + array datasets   zemlya/inference.py  checkpoint loading
zemlya/{layers,losses,planner,encoder,predictor,diagnostics}.py   deprecated shims, removed in 0.3
configs/*.json presets    benchmarks/ scripts/ tests/ (tests/test_golden.py pins numerics)
```

## Limits

Reference architecture, validated only on small synthetic tasks (`benchmarks/`). Horizon beyond `max_horizon_patches`
is available through chunked rollout (`forecast`, `score(long=True)`) but was not trained for it. Padding is now masked
in attention (contexts must be left-padded). The planner supports bf16 (fp16 is not faster).

## Evaluation so far (honest)
Closed-loop results from `python -m benchmarks.run_experiment` (nano, context 128, 1500 steps, 1 training seed,
8 eval seeds x 32 paired episodes, cost lower is better; full tables and caveats in `docs/results/`):

| task | zero | policy | CEM plan | behaviour (data) |
|---|---:|---:|---:|---:|
| linear | 0.298 | **0.261** | 0.327 | 0.219 |
| nonlinear | 0.303 | 0.304 | 0.442 | 0.264 |

**The planner is still unproven.** Diagnosis (`docs/results/planner_diagnosis.md`): the predictor barely responds to the
action (cosine with the true action-induced latent change 0.19 linear / 0.01 nonlinear), the value head is noisy and
dominates the score, and CEM exploits the resulting errors. What was tried:

- Model flags (two-hot critic, decision-latent branch, imagination training, attention policy head): none beats the policy.
- Planner-only options (pessimism, horizon, gradient refinement, trust region): only trust-region variants match the
  policy, by staying close to it.
- Action-sensitivity fixes: with fully random logged actions plan beats the policy on linear (-0.013 to -0.025), but that
  policy itself degrades, so absolute cost is still no better than the baseline policy. Nonlinear stays unsolved.

Forecasting (`docs/results/forecast_study.md`): quantile coverage is within 5 points of nominal on the synthetic forecast
task; `decision_latent="full"` gave a lower pinball loss than the default `"detach"` on two seeds; VICReg stays the default.
Deployment numbers (CPU, nano, B=1): forecast ~5 ms, policy ~5 ms, CEM plan (128x3) ~130 ms; see `docs/DEPLOY.md`.

**Stepwise world model (opt-in, `world_model="stepwise"`)**: a causal latent-dynamics rollout trained free-running plus teacher-forced. On linear it is the first setup where plan beats the policy (over 4 training seeds plan beats the policy by 0.037 [0.028, 0.047] cost, best with planner `value_weight` 0 to 0.25; one-shot never does, `docs/results/stepwise_seeds.md`); nonlinear needs action history in the encoder context: with `action_in_context=true` (plus `context_actions` in the data) plan reaches 0.236 / 0.210 (2 training seeds) vs zero 0.303, while state-only stays worse than zero (0.359 / 0.385); see `docs/results/nonlinear_action_history.md`. Finer action granularity (`actions_per_patch`) is implemented but gave no measurable gain. See `docs/results/rollout_ablation.md`, `action_granularity.md`.

All new options (`world_model`, `actions_per_patch`, `action_cond`, `action_in_context`, `w_inverse`, `w_contrast`, `critic_dist`, `decision_latent`, `imagination_weight`,
`policy_pool`, planner trust-region options) default to the previous behaviour; a golden-output test guards that.

## Sources consulted
- [Microsoft WHAM/Muse](https://www.microsoft.com/en-us/research/?p=1122837), [DreamerV3](https://arxiv.org/html/2301.04104v2), [FORL](https://arxiv.org/abs/2512.01987)
- [TimesFM-3 blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) (the Hugging Face model card describes its architecture differently; unverified against the paper)
- [TimesFM repo](https://github.com/google-research/timesfm) (2.5: ~200M params, up to 16k context, optional quantile head, covariates)
- [LeWorldModel](https://arxiv.org/html/2603.19312), [JEPA-WM planning study](https://arxiv.org/html/2512.24497v2), [V-JEPA 2](https://arxiv.org/html/2506.09985v1)

## License

MIT, Copyright (c) 2026 kivitas. See [LICENSE](LICENSE).
