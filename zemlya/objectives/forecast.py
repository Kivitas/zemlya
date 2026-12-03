"""Quantile (pinball) forecast objective."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .base import ForwardContext, Objective


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles) -> torch.Tensor:
    """pred:(...,Q) target:(...)"""
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype)
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


class ForecastObjective(Objective):
    """Pinball loss of the forecast head on the normalized future (``cfg.w_forecast``)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg = ctx.cfg
        q = ctx.model.forecast_head(ctx.zh)
        tgt = ctx.x_fut.reshape(ctx.B, ctx.H, cfg.patch_len, cfg.channels)
        m = pinball_loss(q, tgt, cfg.quantiles)
        return cfg.w_forecast * m, {"forecast": m}
