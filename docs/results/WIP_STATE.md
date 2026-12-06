# WIP state (paused at session limit; NOT verified, NOT merged to main)

Two agents were stopped mid-run. Everything here is unreviewed work in progress.

1. Stepwise multi-seed confirmation (`benchmarks/seed_study.py`, `docs/results/stepwise_seeds_*`).
   Done: seed 1 (vw 0.25) and seed 2 (vw 0.0) for stepwise and oneshot. Interrupted: seed 3 (vw 0.0).
   Run checkpoints live in /tmp/zemlya_runs/ (ephemeral; `--reuse` resumes if still present, else retrain).
   Remaining: >=4 training seeds per arm, vw in {0, 0.25}, aggregate to `docs/results/stepwise_seeds.md`.
2. Nonlinear planning (`action_in_context` flag in encoder/model/config, `tests/test_action_in_context.py`,
   `tests/test_nonlinear_identifiability.py`, `docs/results/nonlinear_aic_s*`). Done: seeds 0 and 1 of one arm.
   Interrupted mid-training. Remaining: >=2 training seeds for each variant, write `docs/results/nonlinear_*.md`.

To resume: run ruff + pytest + tests/test_golden.py first (WIP code may be incomplete), then continue each item.
