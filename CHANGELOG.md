# Changelog

## 0.2.0

Built from the phase commits on the way to the architecture plan in `docs/architecture-improvement-plan.md`.

### Phase 0: benchmarks and training hygiene
- Benchmark suite, training diagnostics and checkpoint resume; tests and CI (`3647815`).

### Phase 1: model fixes
- Action-less training fix, EMA target split into its own module, RoPE cache, single-source presets (`7025d99`).
- Attention padding mask threaded through the encoder, predictor and planner (`ae16ff9`).

### Phase 2: structure
- Restructure into subpackages, pluggable objectives, golden-output tests (`bb46b14`).

### Phase 3: planning and action sensitivity
- Decision-latent, two-hot and imagination flags; planner refinement options; long-horizon rollout (`063be7b`).
- Experiment harness and baseline results; the plan does not yet beat the policy (`ad99a42`).
- Planner diagnosis and ablations; default-off trust-region options (`bb765ed`).
- Action-sensitive predictor options (FiLM, inverse, contrast), exploratory data option, action-sensitivity
  metric (`9a1b78f`).

### Data
- `zemlya.data.tabular`: window logged tables (CSV, Parquet or DataFrame) into `WindowedDataset`, an
  `ArrayDataset` that trains with `zemlya.train --npz`. Supports episode ids, time sorting, stride, left padding
  with a context mask, NaN handling, per-patch action and reward aggregation, optional standardization, and
  `to_npz`. See `docs/DATA.md`.
- Optional extra `parquet` (pandas + pyarrow). Pandas is needed for `from_csv` as well.

### Tooling
- `.pre-commit-config.yaml` with ruff and ruff-format hooks.

## 0.1.0

- First commit: model, training loop, synthetic control task, architecture notes.
