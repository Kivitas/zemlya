# Uncertainty calibration for `auto` mode (plan 3.8)

Tool: `python -m benchmarks.calibration --ckpt /tmp/zemlya_runs/baseline_<task>/zemlya.pt --task <task>`
(raw: `uncertainty_linear.json`, `uncertainty_nonlinear.json`). Policy and CEM plans (128 samples x 3 iters, pessimism 1) are
both applied in env copies with common random numbers; realised return = discounted reward over 4 patches plus the
behaviour-controller continuation (as in `planner_diagnosis.md`). Targets: *model error* = |model return (pessimism 0) -
realised| of the policy plan; *benefit* = realised(CEM) - realised(policy). Signals (all computed at decision time, except
the last two which need the plan):

* `ensemble`: critic-ensemble std of the policy plan (current `auto` default)
* `consistency`: std of the policy plan's score under 8 context perturbations (5% of context std; dropout-free)
* `latent_error`: one-step latent prediction error on the observed past (last patch predicted from the preceding context
  with the policy action vs encoded; online encoder, since deployment checkpoints drop the EMA)
* `disagreement`: mean |CEM plan - policy plan| (needs the search, so cannot gate it)
* `pred_gain(cem-policy)`: model-predicted score gain of CEM over the policy (also needs the search; this is the quantity
  a safe-improvement gate thresholds)

### linear

n=128 unseen disturbed contexts (seed 300, shock 2), H=4. Realised return policy -2.34, CEM -2.55 (CEM minus policy -0.21); plan beats policy on 33% of contexts; mean |model return - realised| of the policy plan 1.49.

| signal | Spearman vs model error [95% CI] | Spearman vs benefit | AUROC plan-better [95% CI] | realised benefit, top-30% signal / rest |
|---|---|---|---|---|
| ensemble | -0.06 [-0.25, +0.13] | -0.19 | 0.42 [0.32, 0.53] | -0.33 / -0.16 |
| consistency | +0.17 [-0.02, +0.36] | -0.07 | 0.56 [0.45, 0.65] | -0.42 / -0.12 |
| latent_error | +0.34 [+0.18, +0.49] | -0.17 | 0.42 [0.32, 0.53] | -0.17 / -0.23 |
| disagreement | +0.16 [-0.04, +0.35] | -0.12 | 0.55 [0.44, 0.64] | -0.39 / -0.13 |
| pred_gain(cem-policy) | +0.26 [+0.08, +0.43] | -0.01 | 0.62 [0.51, 0.72] | -0.42 / -0.12 |

### nonlinear

n=128 unseen disturbed contexts (seed 300, shock 2), H=4. Realised return policy -7.32, CEM -7.82 (CEM minus policy -0.50); plan beats policy on 25% of contexts; mean |model return - realised| of the policy plan 2.78.

| signal | Spearman vs model error [95% CI] | Spearman vs benefit | AUROC plan-better [95% CI] | realised benefit, top-30% signal / rest |
|---|---|---|---|---|
| ensemble | -0.09 [-0.26, +0.09] | -0.04 | 0.48 [0.37, 0.60] | -0.40 / -0.54 |
| consistency | +0.06 [-0.11, +0.22] | +0.17 | 0.62 [0.51, 0.73] | -0.61 / -0.45 |
| latent_error | -0.01 [-0.16, +0.17] | -0.20 | 0.37 [0.27, 0.47] | -0.74 / -0.39 |
| disagreement | +0.15 [-0.01, +0.31] | -0.17 | 0.53 [0.42, 0.65] | -0.63 / -0.44 |
| pred_gain(cem-policy) | +0.21 [+0.04, +0.38] | +0.19 | 0.66 [0.53, 0.77] | -0.30 / -0.58 |

## Conclusion

* **The current critic-ensemble signal is not calibrated.** Correlation with realised model error is -0.06 / -0.09 (CI includes
  0) and AUROC for "plan beats policy" is 0.42 / 0.48, i.e. at or below chance. Using it to route search is no better than
  random routing on these checkpoints (consistent with the planner diagnosis: the ensemble agrees where the model is wrong).
* **No signal predicts whether search pays off.** The best AUROCs (0.62-0.66, `consistency` on nonlinear and the
  predicted gain) have CIs that barely clear 0.5 and are not consistent across tasks; `consistency` is 0.56 [0.45, 0.65] on
  linear. Rows in the top 30% of every signal still have negative realised benefit (CEM is on average worse than the policy
  here: -0.21 linear, -0.50 nonlinear), so no threshold gives a net gain. Plan beats policy on only 33% / 25% of contexts,
  so the honest best auto strategy on these checkpoints is "policy".
* `latent_error` is the only signal that tracks *model error* (Spearman +0.34 [0.18, 0.49] on linear), but it does not
  transfer to nonlinear (-0.01) and does not predict benefit (AUROC 0.42 / 0.37). Model error is not the same as plan benefit:
  when the model is wrong the policy plan is also mis-scored.
* **Safe-improvement gate**: the existing `safe_margin` option (return the policy plan unless the model score of the CEM
  plan beats the policy's by more than the margin) is the natural gate, available through `decide(mode='auto', safe_margin=..)`.
  The data do not support recommending a margin: `pred_gain` has AUROC 0.62 / 0.66 for plan-better and its top-30% rows
  still realise -0.42 / -0.30. It stays default-off.
* Implemented: `decide(..., mode="auto", uncertainty="ensemble"|"consistency"|"latent_error")`, default `"ensemble"`
  (unchanged outputs; non-default signals add a `selection_signal` key). Offered for experimentation on better-trained models
  (e.g. after a predictor with real action sensitivity), not because it helped here.

Caveats: single checkpoint per task, n=128 contexts (wide CIs), nano preset, synthetic tasks; planner itself loses to the policy
here, which limits what any gate can gain.
