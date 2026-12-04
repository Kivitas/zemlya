"""Tabular logs (CSV / Parquet / DataFrame) -> windowed datasets for ``zemlya.training``.

A logged table is one long series per episode (``id_col``) ordered by ``time_col`` (or file order). Each window
has the layout expected by :class:`~zemlya.data.arrays.ArrayDataset`:

    context      (N, T, C)   observed channels before the window end, left-padded when the series starts late
    context_mask (N, T)      1 = observed time step, 0 = padding or a missing (NaN) observation
    future       (N, H*P, C) observed channels over the next H*P steps (H = horizon_patches, P = patch_len)
    actions      (N, H*k, A) future actions aggregated per patch (k = actions_per_patch, default 1) (mean or last)          [if action_cols]
    rewards      (N, H)      future rewards aggregated per patch (sum or mean)           [if reward_col/fn]

Missing values: an observation NaN inside the context is zeroed and masked; a window whose future (or future
actions/rewards) contains a NaN is dropped; a window whose context has no observed step at all is dropped.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np

from .arrays import ArrayDataset

_PANDAS_HINT = "pip install pandas"
_PARQUET_HINT = "pip install 'zemlya[parquet]'  (pandas + pyarrow)"


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover - exercised via monkeypatched sys.modules in tests
        raise ImportError(f"reading tables needs pandas: {_PANDAS_HINT}") from e
    return pd


class WindowedDataset(ArrayDataset):
    """An :class:`ArrayDataset` produced by windowing a logged table.

    Attributes: ``stats`` (per-column ``mean``/``std`` if ``standardize=True``, else empty) and ``meta``
    (window/episode counts, geometry). Use :meth:`to_npz` to save it for ``python -m zemlya.train --npz``.
    """

    stats: dict
    meta: dict

    def to_npz(self, path: str) -> str:
        np.savez(path, **{k: v.numpy() for k, v in self.d.items()})
        return path


def _as_list(cols) -> list:
    if cols is None:
        return []
    return [cols] if isinstance(cols, str) else list(cols)


def _standardize(obs: np.ndarray):
    n = np.sum(~np.isnan(obs), axis=0)
    mean = np.where(n > 0, np.nansum(obs, axis=0) / np.maximum(n, 1), 0.0)
    var = np.where(n > 0, np.nansum((obs - mean) ** 2, axis=0) / np.maximum(n, 1), 0.0)
    std = np.sqrt(var)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean, std


def _windows(obs, act, rew, *, T, H, P, stride, min_context, action_agg, reward_agg, counts, k=1):
    """All windows of one episode. obs (L,C), act (L,A) or None, rew (L,) or None."""
    F = H * P
    C = obs.shape[1]
    ctx_l, fut_l, mask_l, act_l, rew_l = [], [], [], [], []
    for e in range(min_context, obs.shape[0] - F + 1, stride):  # e = first future step
        fut = obs[e : e + F]
        a_h = r_h = None
        if act is not None:
            a = act[e : e + F].reshape(H * k, P // k, -1)      # k sub-patch chunks per patch
            if np.isnan(a).any():
                counts["dropped_nan"] += 1
                continue
            a_h = a.mean(axis=1) if action_agg == "mean" else a[:, -1]      # (H*k, A)
        if rew is not None:
            r = rew[e : e + F].reshape(H, P)
            if np.isnan(r).any():
                counts["dropped_nan"] += 1
                continue
            r_h = r.sum(axis=1) if reward_agg == "sum" else r.mean(axis=1)
        if np.isnan(fut).any():
            counts["dropped_nan"] += 1
            continue

        s = e - T  # context start; negative -> left padding
        pad, lo = max(0, -s), max(s, 0)
        seg = obs[lo:e]
        valid = ~np.isnan(seg).any(axis=1)
        if not valid.any():
            counts["dropped_empty"] += 1
            continue
        ctx = np.zeros((T, C), dtype=np.float32)
        mask = np.zeros(T, dtype=np.float32)
        ctx[pad:] = np.nan_to_num(seg, nan=0.0)
        mask[pad:] = valid
        counts["padded"] += int(pad > 0)

        ctx_l.append(ctx)
        mask_l.append(mask)
        fut_l.append(fut.astype(np.float32))
        if a_h is not None:
            act_l.append(a_h.astype(np.float32))
        if r_h is not None:
            rew_l.append(r_h.astype(np.float32))
    return ctx_l, fut_l, mask_l, act_l, rew_l


def from_dataframe(
    df,
    obs_cols: Union[str, Sequence[str]],
    *,
    action_cols: Union[None, str, Sequence[str]] = None,
    reward_col: Optional[str] = None,
    reward_fn: Optional[Callable] = None,
    time_col: Optional[str] = None,
    id_col: Optional[str] = None,
    context_len: int = 512,
    horizon_patches: int = 4,
    patch_len: int = 32,
    stride: Optional[int] = None,
    min_context: Optional[int] = None,
    action_agg: str = "mean",
    actions_per_patch: int = 1,
    reward_agg: str = "sum",
    standardize: bool = False,
) -> WindowedDataset:
    """Window a pandas DataFrame into a :class:`WindowedDataset`.

    obs_cols:        observed channels (C = number of columns).
    action_cols:     logged action columns (A); per-row values are aggregated per future patch.
    reward_col:      per-row reward column, or ``reward_fn(df) -> array`` giving one reward per row (not both).
    time_col:        sort rows by this column within each episode (default: file order).
    id_col:          episode id; windows never cross episodes. Default: one episode.
    context_len:     T, a multiple of patch_len (the model requires this).
    horizon_patches: H; the future spans H*patch_len rows.
    stride:          distance between window ends (default patch_len).
    min_context:     fewest observed steps a window may have before its first future step; windows with fewer
                     than context_len steps are left-padded with mask 0 (default patch_len, i.e. no padding
                     beyond one patch; set to context_len to disable padding).
    action_agg:      "mean" or "last" per action chunk.
    actions_per_patch: k; each future patch yields k actions (aggregated over patch_len / k rows each) -> actions (N, H*k, A).
    reward_agg:      "sum" or "mean" per future patch.
    standardize:     z-score each obs column with statistics over the whole table (stored in ``stats``).
    """
    obs_cols, act_cols = _as_list(obs_cols), _as_list(action_cols)
    if not obs_cols:
        raise ValueError("obs_cols must name at least one column")
    if reward_col is not None and reward_fn is not None:
        raise ValueError("pass either reward_col or reward_fn, not both")
    if action_agg not in ("mean", "last"):
        raise ValueError("action_agg must be 'mean' or 'last'")
    if reward_agg not in ("sum", "mean"):
        raise ValueError("reward_agg must be 'sum' or 'mean'")
    if patch_len < 1 or horizon_patches < 1 or context_len < patch_len or context_len % patch_len:
        raise ValueError("need horizon_patches >= 1 and context_len a positive multiple of patch_len")
    if actions_per_patch < 1 or patch_len % actions_per_patch:
        raise ValueError("actions_per_patch must be >= 1 and divide patch_len")
    stride = patch_len if stride is None else int(stride)
    min_context = patch_len if min_context is None else int(min_context)
    if stride < 1 or not 1 <= min_context <= context_len:
        raise ValueError("need stride >= 1 and 1 <= min_context <= context_len")

    needed = obs_cols + act_cols + ([reward_col] if reward_col else []) + [c for c in (time_col, id_col) if c]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {missing}")

    if time_col is not None:
        df = df.sort_values(time_col, kind="stable")
    rew_all = None
    if reward_col is not None:
        rew_all = df[reward_col].to_numpy(dtype=float)
    elif reward_fn is not None:
        rew_all = np.asarray(reward_fn(df), dtype=float).reshape(-1)
        if rew_all.shape[0] != len(df):
            raise ValueError(f"reward_fn must return one value per row ({len(df)}), got {rew_all.shape[0]}")

    obs_all = df[obs_cols].to_numpy(dtype=float)
    act_all = df[act_cols].to_numpy(dtype=float) if act_cols else None
    stats: dict = {}
    if standardize:
        mean, std = _standardize(obs_all)
        obs_all = (obs_all - mean) / std
        stats = {"mean": mean.tolist(), "std": std.tolist(), "columns": obs_cols}

    if id_col is not None:
        codes, _ = df[id_col].factorize(sort=False)
        idx = np.flatnonzero(codes >= 0)
        order = idx[np.argsort(codes[idx], kind="stable")]  # time order kept within each episode
        groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    else:
        groups = [np.arange(len(df))]

    T, H, P = context_len, horizon_patches, patch_len
    counts = {"padded": 0, "dropped_nan": 0, "dropped_empty": 0}
    parts = [[], [], [], [], []]
    n_episodes = 0
    for g in groups:
        if len(g) < min_context + H * P:
            continue
        n_episodes += 1
        out = _windows(
            obs_all[g],
            None if act_all is None else act_all[g],
            None if rew_all is None else rew_all[g],
            T=T,
            H=H,
            P=P,
            stride=stride,
            min_context=min_context,
            action_agg=action_agg,
            reward_agg=reward_agg,
            counts=counts,
            k=actions_per_patch,
        )
        for lst, new in zip(parts, out):
            lst.extend(new)

    if not parts[0]:
        raise ValueError(
            "no usable windows: each episode needs at least min_context + horizon_patches*patch_len rows, "
            "and windows containing NaN in the future are dropped"
        )
    arrays = {
        "context": np.stack(parts[0]),
        "future": np.stack(parts[1]),
        "context_mask": np.stack(parts[2]),
    }
    if act_cols:
        arrays["actions"] = np.stack(parts[3])
    if rew_all is not None:
        arrays["rewards"] = np.stack(parts[4])

    ds = WindowedDataset(**arrays)
    ds.stats = stats
    ds.meta = {
        "n_windows": len(parts[0]),
        "n_episodes": n_episodes,
        "n_padded": counts["padded"],
        "n_dropped_nan": counts["dropped_nan"],
        "n_dropped_empty": counts["dropped_empty"],
        "obs_cols": obs_cols,
        "action_cols": act_cols,
        "actions_per_patch": actions_per_patch,
        "context_len": T,
        "horizon_patches": H,
        "patch_len": P,
        "stride": stride,
        "min_context": min_context,
    }
    return ds


def from_csv(path: str, obs_cols, *, csv_kwargs: Optional[dict] = None, **kwargs) -> WindowedDataset:
    """Read a CSV with pandas and window it; ``kwargs`` are those of :func:`from_dataframe`,
    ``csv_kwargs`` are passed to ``pandas.read_csv`` (e.g. ``{"parse_dates": ["time"]}``)."""
    pd = _require_pandas()
    df = pd.read_csv(path, **(csv_kwargs or {}))
    return from_dataframe(df, obs_cols, **kwargs)


def from_parquet(path: str, obs_cols, *, parquet_kwargs: Optional[dict] = None, **kwargs) -> WindowedDataset:
    """Read a Parquet file (needs pandas and pyarrow) and window it; see :func:`from_csv`."""
    pd = _require_pandas()
    try:
        import pyarrow  # noqa: F401
    except ImportError as e:
        raise ImportError(f"reading Parquet needs pyarrow: {_PARQUET_HINT}") from e
    df = pd.read_parquet(path, **(parquet_kwargs or {}))
    return from_dataframe(df, obs_cols, **kwargs)
