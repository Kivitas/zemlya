"""Instance normalization, patch tokenization and patch-validity helpers."""
from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import torch


class Stats(NamedTuple):
    mean: torch.Tensor  # (B,1,C)
    std: torch.Tensor   # (B,1,C)


def normalize(x: torch.Tensor, mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Stats, torch.Tensor]:
    """Masked per-sample, per-channel instance norm (RevIN style). x:(B,T,C) mask:(B,T) 1=valid."""
    if mask is None:
        mask = torch.ones(x.shape[:2], device=x.device, dtype=x.dtype)
    m = mask.unsqueeze(-1).to(x.dtype)
    n = m.sum(1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(1, keepdim=True) / n
    var = (((x - mean) * m) ** 2).sum(1, keepdim=True) / n
    std = var.sqrt().clamp(min=1e-3)
    return ((x - mean) / std) * m, Stats(mean, std), mask


def patchify(x: torch.Tensor, mask: torch.Tensor, patch_len: int) -> torch.Tensor:
    """(B,T,C),(B,T) -> (B,C,N,2P): per-channel patch values and validity flags."""
    B, T, C = x.shape
    N = T // patch_len
    v = x.reshape(B, N, patch_len, C).permute(0, 3, 1, 2)
    m = mask.reshape(B, N, patch_len)[:, None].expand(B, C, N, patch_len).to(x.dtype)
    return torch.cat([v, m], dim=-1)


def patch_validity(mask: torch.Tensor, patch_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(B,T) step mask (1=valid) -> (valid (B,N) bool: any step valid, frac (B,N): fraction of valid steps)."""
    B, T = mask.shape
    frac = mask.reshape(B, T // patch_len, patch_len).float().mean(-1)
    return frac > 0, frac
