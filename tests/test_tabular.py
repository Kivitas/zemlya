import sys

import numpy as np
import pandas as pd
import pytest

from zemlya.data import ArrayDataset, WindowedDataset, from_csv, from_dataframe, from_parquet
from zemlya.train import main


def _write_csv(path, df):
    df.to_csv(path, index=False)
    return str(path)


def _series_df(n=200):
    t = np.arange(n, dtype=float)
    return pd.DataFrame({"t": t, "x": t, "y": 1000 + t, "a": t * 0.1, "r": np.ones(n)})


def test_shapes_and_values(tmp_path):
    path = _write_csv(tmp_path / "s.csv", _series_df())
    ds = from_csv(
        path,
        ["x", "y"],
        action_cols="a",
        reward_col="r",
        time_col="t",
        context_len=64,
        horizon_patches=2,
        patch_len=32,
        stride=32,
        min_context=64,
    )
    assert isinstance(ds, WindowedDataset) and isinstance(ds, ArrayDataset)
    # window ends e in range(64, 200 - 64 + 1, 32) -> 64, 96, 128
    assert len(ds) == 3
    assert ds.d["context"].shape == (3, 64, 2)
    assert ds.d["future"].shape == (3, 64, 2)
    assert ds.d["actions"].shape == (3, 2, 1)
    assert ds.d["rewards"].shape == (3, 2)
    assert ds.d["context_mask"].shape == (3, 64)
    assert ds.d["context_mask"].min() == 1
    b = ds[1]
    np.testing.assert_allclose(b["context"][:, 0].numpy(), np.arange(32, 96))  # e=96
    np.testing.assert_allclose(b["future"][:, 1].numpy(), 1000 + np.arange(96, 160))


def test_action_and_reward_aggregation(tmp_path):
    df = _series_df()
    df["r"] = np.arange(200, dtype=float)
    kw = dict(context_len=64, horizon_patches=2, patch_len=32, stride=32, min_context=64)
    mean_ds = from_dataframe(df, "x", action_cols="a", reward_col="r", **kw)
    last_ds = from_dataframe(df, "x", action_cols="a", action_agg="last", reward_col="r", reward_agg="mean", **kw)
    first = mean_ds[0]
    # future steps 64..127 -> patch 0 = rows 64..95, patch 1 = rows 96..127
    np.testing.assert_allclose(first["actions"][0].item(), np.mean(np.arange(64, 96)) * 0.1, rtol=1e-5)
    np.testing.assert_allclose(first["rewards"].numpy(), [np.arange(64, 96).sum(), np.arange(96, 128).sum()])
    last = last_ds[0]
    np.testing.assert_allclose(last["actions"][:, 0].numpy(), [95 * 0.1, 127 * 0.1], rtol=1e-5)
    np.testing.assert_allclose(last["rewards"].numpy(), [np.arange(64, 96).mean(), np.arange(96, 128).mean()])


def test_reward_fn(tmp_path):
    df = _series_df()
    ds = from_dataframe(df, "x", reward_fn=lambda d: d["x"] * 0 + 2.0, context_len=32, horizon_patches=1, patch_len=32)
    np.testing.assert_allclose(ds.d["rewards"].numpy(), np.full((len(ds), 1), 64.0))


def test_left_padding_mask(tmp_path):
    df = _series_df(120)
    ds = from_dataframe(df, "x", context_len=64, horizon_patches=1, patch_len=32, stride=32)
    # default min_context = patch_len = 32: window ends e = 32, 64 (future must fit in 120 rows)
    assert len(ds) == 2
    first = ds[0]
    mask = first["context_mask"].numpy()
    np.testing.assert_array_equal(mask[:32], 0)  # series starts at row 0 -> pad 32
    np.testing.assert_array_equal(mask[32:], 1)
    np.testing.assert_allclose(first["context"][:32, 0].numpy(), 0.0)
    np.testing.assert_allclose(first["context"][32:, 0].numpy(), np.arange(0, 32))
    np.testing.assert_allclose(first["future"][:, 0].numpy(), np.arange(32, 64))
    assert ds.meta["n_padded"] == 1  # only e=32 has a start before the series


def test_no_padding_when_min_context_equals_context_len(tmp_path):
    ds = from_dataframe(_series_df(120), "x", context_len=64, horizon_patches=1, patch_len=32, min_context=64)
    assert len(ds) == 1  # e=64 only
    assert ds.meta["n_padded"] == 0
    assert ds.d["context_mask"].min() == 1


def test_nan_handling(tmp_path):
    df = _series_df()
    df.loc[70, "x"] = np.nan  # inside future of window e=64 (rows 64..127) and context of e=96 (rows 32..95)
    ds = from_dataframe(df, "x", context_len=64, horizon_patches=2, patch_len=32, stride=32, min_context=64)
    assert ds.meta["n_dropped_nan"] == 1
    assert len(ds) == 2  # windows e=96 and e=128 survive
    assert not np.isnan(ds.d["context"].numpy()).any()
    assert not np.isnan(ds.d["future"].numpy()).any()
    w = ds[0]  # e=96: context rows 32..95, NaN at row 70
    mask = w["context_mask"].numpy()
    assert mask[70 - 32] == 0 and mask.sum() == 63
    assert w["context"][70 - 32, 0].item() == 0.0


def test_nan_in_future_actions_and_rewards_drop_window(tmp_path):
    df = _series_df()
    df.loc[100, "a"] = np.nan  # future of e=64 (rows 64..127) and e=96 (rows 96..159)
    ds = from_dataframe(
        df, "x", action_cols="a", context_len=64, horizon_patches=2, patch_len=32, stride=32, min_context=64
    )
    assert len(ds) == 1 and ds.meta["n_dropped_nan"] == 2


def test_groupby_ids_and_time_sorting(tmp_path):
    a = pd.DataFrame({"id": "a", "t": np.arange(100), "x": np.arange(100.0)})
    b = pd.DataFrame({"id": "b", "t": np.arange(150), "x": 1000 + np.arange(150.0)})
    df = pd.concat([a, b]).sample(frac=1.0, random_state=0)  # shuffled rows
    ds = from_dataframe(df, "x", id_col="id", time_col="t", context_len=32, horizon_patches=1, patch_len=32, stride=32)
    # episode a: e in range(32, 69, 32) -> 2 windows; episode b: e in range(32, 119, 32) -> 3 windows
    assert len(ds) == 5 and ds.meta["n_episodes"] == 2
    for i in range(len(ds)):
        ctx = ds[i]["context"][:, 0].numpy()
        fut = ds[i]["future"][:, 0].numpy()
        seq = np.concatenate([ctx, fut])
        assert np.all(np.diff(seq) == 1)  # contiguous, sorted by time
        assert (seq < 1000).all() or (seq >= 1000).all()  # never crosses episodes


def test_stride(tmp_path):
    df = _series_df()
    kw = dict(context_len=64, horizon_patches=2, patch_len=32, min_context=64)
    assert len(from_dataframe(df, "x", stride=16, **kw)) == 5  # e = 64, 80, 96, 112, 128
    assert len(from_dataframe(df, "x", stride=32, **kw)) == 3
    assert len(from_dataframe(df, "x", **kw)) == 3  # default stride = patch_len


def test_standardize_stats(tmp_path):
    df = _series_df()
    ds = from_dataframe(df, "x", context_len=64, horizon_patches=1, patch_len=32, min_context=64, standardize=True)
    np.testing.assert_allclose(ds.stats["mean"], [df["x"].mean()], rtol=1e-6)
    np.testing.assert_allclose(ds.stats["std"], [df["x"].std(ddof=0)], rtol=1e-6)
    z = (np.arange(0, 64) - df["x"].mean()) / df["x"].std(ddof=0)
    np.testing.assert_allclose(ds[0]["context"][:, 0].numpy(), z, rtol=1e-5, atol=1e-6)


def test_validation_errors(tmp_path):
    df = _series_df()
    with pytest.raises(ValueError, match="multiple of patch_len"):
        from_dataframe(df, "x", context_len=50, patch_len=32)
    with pytest.raises(ValueError, match="not both"):
        from_dataframe(df, "x", reward_col="r", reward_fn=lambda d: d["r"])
    with pytest.raises(ValueError, match="not found"):
        from_dataframe(df, ["x", "nope"], context_len=64, patch_len=32)
    with pytest.raises(ValueError, match="no usable windows"):
        from_dataframe(df.iloc[:40], "x", context_len=64, horizon_patches=2, patch_len=32)


def test_missing_pandas_clear_error(tmp_path, monkeypatch):
    path = _write_csv(tmp_path / "s.csv", _series_df())
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pip install pandas"):
        from_csv(path, "x", context_len=64, patch_len=32)


def test_parquet_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    path = str(tmp_path / "s.parquet")
    _series_df().to_parquet(path)
    ds = from_parquet(path, "x", context_len=64, horizon_patches=2, patch_len=32, stride=32, min_context=64)
    assert len(ds) == 3


def test_npz_round_trip_and_train(tmp_path):
    df = _series_df(400)
    ds = from_dataframe(df, "x", action_cols="a", reward_col="r", context_len=64, horizon_patches=2, patch_len=32)
    npz = ds.to_npz(str(tmp_path / "logs.npz"))
    loaded = ArrayDataset.from_npz(npz)
    assert len(loaded) == len(ds)
    assert set(loaded.d) == {"context", "future", "actions", "rewards", "context_mask"}
    for k in ds.d:
        np.testing.assert_array_equal(loaded.d[k].numpy(), ds.d[k].numpy())

    out = tmp_path / "run"
    main(
        [
            "--preset",
            "nano",
            "--context-len",
            "64",
            "--steps",
            "2",
            "--batch-size",
            "4",
            "--npz",
            npz,
            "--out",
            str(out),
            "--log-every",
            "1",
            "--horizon-patches",
            "2",
        ]
    )
    assert (out / "zemlya.pt").exists()
