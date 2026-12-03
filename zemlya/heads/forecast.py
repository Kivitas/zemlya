"""Quantile forecast head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ZemlyaConfig
from ..nn.layers import MLP


class ForecastHead(nn.Module):
    """Latent -> quantile forecast of one patch (TimesFM-style probabilistic output)."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        self.net = MLP(cfg.d_model, cfg.head_hidden, cfg.patch_len * cfg.channels * len(cfg.quantiles))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, H, _ = z.shape
        c = self.cfg
        out = self.net(z).view(B, H, c.patch_len, c.channels, len(c.quantiles))
        # monotone quantiles by construction (no quantile crossing)
        return torch.cat([out[..., :1], out[..., :1] + torch.cumsum(F.softplus(out[..., 1:]), -1)], -1)
