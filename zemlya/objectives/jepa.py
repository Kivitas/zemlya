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
        w = ctx.cfg.w_latent * (ctx.cfg.w_free if ctx.cfg.world_model == "stepwise" else 1.0)
        return w * m, {"latent": m}


class TeacherForcedObjective(Objective):
    """Stepwise world model only: next-latent prediction given the TRUE previous latent (EMA target) and the action
    (``cfg.w_tf``). The free-running multi-step loss is :class:`LatentObjective` (``w_latent * w_free``)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg = ctx.cfg
        if cfg.world_model != "stepwise" or cfg.w_tf <= 0:
            return None
        pred = ctx.model.predictor.teacher_forced(ctx.z_ctx, ctx.actions, ctx.z_tgt[:, :-1], ctx.ctx_mask)
        m = latent_loss(pred, ctx.z_tgt)
        return cfg.w_tf * m, {"latent_tf": m}
