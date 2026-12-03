"""JEPA latent-prediction objective."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .base import ForwardContext, Objective


def latent_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 between layer-normalized latents (target is stop-grad from the EMA encoder)."""
    p = F.layer_norm(pred.float(), pred.shape[-1:])
    t = F.layer_norm(target.float(), target.shape[-1:])
    return F.smooth_l1_loss(p, t)


class LatentObjective(Objective):
    """Predicted future latents vs. EMA-target latents (``cfg.w_latent``)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        m = latent_loss(ctx.z_hat, ctx.z_tgt)
        return ctx.cfg.w_latent * m, {"latent": m}
