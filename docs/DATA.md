# Bringing your own data

Zemlya trains on windows of logged trajectories. The model takes a context of `T` steps, a future of `H` patches,
and (optionally) the actions and rewards that were logged over that future. There are two ways in:

1. **Arrays**: build `.npz` (or dicts of arrays) yourself and load them with `ArrayDataset`.
2. **Tables**: point `zemlya.data.tabular` at a CSV, Parquet file or DataFrame that holds one row per time step.
   It windows the table for you and returns a `WindowedDataset` (an `ArrayDataset` subclass).

## Array schema (`--npz`)

| key            | shape       | required | meaning                                                              |
|----------------|-------------|----------|----------------------------------------------------------------------|
| `context`      | `(N, T, C)` | yes      | observed channels before the window; `T` a multiple of `patch_len`   |
| `future`       | `(N, H*P, C)` | yes    | observed channels over the next `H*P` steps; `P` = `patch_len`        |
| `actions`      | `(N, H, A)` | no       | one action per future patch (`A` = `action_dim`)                      |
| `rewards`      | `(N, H)`    | no       | reward per future patch; needed for reward/value/policy heads         |
| `context_mask` | `(N, T)`    | no       | 1 = observed step, 0 = padding or missing                             |

Without `actions` the model learns only forecasting and representation (the action is zero-filled). Reward, value
and policy need real actions and rewards. Discrete actions: one-hot them into `action_dim` columns.

`python -m zemlya.train` does **not** infer `channels` or `action_dim` from the file. The default `nano` preset
has `channels=1, action_dim=1`. For anything else, write a config and pass it with `--config`:

```python
from zemlya import ZemlyaConfig
ZemlyaConfig.preset("nano", channels=2, action_dim=1, context_len=64).to_json("config.json")
```

```bash
python -m zemlya.train --config config.json --npz windows.npz --steps 300 --batch-size 32 --horizon-patches 2
```

`--context-len` is only applied with a preset, so the config must carry the context length too.

## Tables (`zemlya.data.tabular`)

```python
from zemlya.data import from_csv, from_parquet, from_dataframe

ds = from_csv(
    "logs.csv",
    obs_cols=["temp", "humidity"],     # C = 2 observed channels
    action_cols="heater",             # A = 1; optional
    reward_col="reward",               # or reward_fn=lambda df: ...  (one value per row)
    time_col="t",                      # sort by this within each episode (default: file order)
    id_col="episode",                  # one episode per id; windows never cross episodes (default: one)
    context_len=64,                    # T, multiple of patch_len
    horizon_patches=2,                 # H
    patch_len=32,                      # P; must match the model's preset (default 32)
    stride=32,                         # distance between window ends (default patch_len)
    min_context=32,                    # fewest real steps before the future (default patch_len)
    action_agg="mean",                 # per future patch: "mean" | "last"
    reward_agg="sum",                  # per future patch: "sum" | "mean"
    standardize=False,                 # z-score obs columns over the whole table (stats in ds.stats)
)
ds.to_npz("windows.npz")               # then: python -m zemlya.train --npz windows.npz ...
print(ds.meta)                         # window / episode / padding / NaN-drop counts
```

`from_csv` and `from_parquet` take `csv_kwargs=` / `parquet_kwargs=` for the pandas reader (for example
`{"parse_dates": ["time"]}`). `from_dataframe` takes an already loaded frame. Pandas is required for all three;
Parquet also needs pyarrow (`pip install 'zemlya[parquet]'`).

### How windows are built

For each episode (rows sorted by `time_col`), each window end `e` in `range(min_context, L - H*P + 1, stride)` gives:

- `future` = rows `e .. e+H*P-1` of `obs_cols`;
- `context` = the `T` rows before `e`. If fewer than `T` rows exist (`e < T`), the start is left-padded with zeros
  and `context_mask` is 0 on the padding. `min_context` sets how early a window may start. Set it to
  `context_len` to disable padding;
- `actions[h]` = aggregate of the actions over future patch `h` (`mean` or the `last` row);
- `rewards[h]` = `sum` or `mean` of the per-row rewards over future patch `h`.

Patch `h` covers rows `e + h*P .. e + (h+1)*P - 1`. The action at row `t` is the one logged at `t`.

### Missing values

- A NaN observation inside the context is set to 0 and that time step gets `context_mask` 0. A time step is masked
  if any observed channel is missing at that step.
- A window whose **future** observations, actions or rewards contain a NaN is dropped. Long futures drop more
  windows: with `H*P = 64` and 0.3% of rows missing, about 17% of windows are lost. Check `ds.meta["n_dropped_nan"]`.
- A window whose context has no observed step is dropped.

### Standardization

`standardize=True` z-scores each observed column over the whole table before windowing. The model already
instance-normalizes each context, so this is optional. Store `ds.stats` if you need to map raw values to and from the
trained model's space. Actions and rewards are never standardized.

## Worked example

`examples/tabular_control.py` builds a toy thermostat log, windows it, trains for a few steps and checks the policy
against the logged heater:

```bash
OMP_NUM_THREADS=2 python examples/tabular_control.py --out runs/tabular_example --steps 3
```

The steps behind it:

```python
import numpy as np, pandas as pd
from zemlya.data import from_csv

rows = [{"episode": ep, "t": t, "temp": temp, "humidity": hum, "heater": u, "reward": -abs(temp - 21)}
        for ep in range(8) for t, (temp, hum, u) in enumerate(my_trajectories[ep])]   # your logs
pd.DataFrame(rows).to_csv("logs.csv", index=False)

ds = from_csv("logs.csv", ["temp", "humidity"], action_cols="heater", reward_col="reward",
              time_col="t", id_col="episode", context_len=64, horizon_patches=2, patch_len=32)
ds.to_npz("windows.npz")
```

Then train with the config from the previous section, and evaluate with
`zemlya.inference.load(".../zemlya.pt")` and `model.decide(ctx, mask, mode="policy", horizon_patches=2)`, where
`ctx` is a `(B, T, C)` tensor (for example `ds[i]["context"]`) and `mask` is `ds[i]["context_mask"]`.

## Checklist

- `patch_len` in `from_csv` matches the preset's `patch_len` (32 by default); `context_len` is a multiple of it.
- `channels` and `action_dim` in the config match `len(obs_cols)` and `len(action_cols)`.
- Logged actions cover the same rows as the observations. Rows without an action should be NaN, not 0, so the window
  is dropped rather than trained on a fake action.
- Rewards are per row. If your reward is only known per episode, compute per-row values first and pass them with `reward_fn`.
