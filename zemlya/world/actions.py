"""Sub-patch action granularity: ``k = cfg.actions_per_patch`` actions per patch.

Public action tensors are ``(B, H*k, A)`` (k consecutive actions per patch, time-major). Networks that work per
patch see the flattened ``(B, H, k*A)`` view (``fold``), which for k = 1 is the identity (same tensor, no copy)."""
from __future__ import annotations

import torch


def fold(actions: torch.Tensor, k: int) -> torch.Tensor:
    """(B, H*k, A) -> (B, H, k*A): concatenate each patch's k actions. Identity for k = 1."""
    if k == 1:
        return actions
    B, S, A = actions.shape
    assert S % k == 0, f"action length {S} is not a multiple of actions_per_patch={k}"
    return actions.reshape(B, S // k, k * A)


def unfold(x: torch.Tensor, k: int) -> torch.Tensor:
    """(B, H, k*A) -> (B, H*k, A). Inverse of :func:`fold`."""
    if k == 1:
        return x
    B, H, KA = x.shape
    return x.reshape(B, H * k, KA // k)
