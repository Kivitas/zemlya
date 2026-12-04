"""Action-sensitivity objectives: make the predictor's latents depend on the action.

Both are off by default (``w_inverse`` / ``w_contrast`` = 0), in which case they draw no RNG and add no parameters.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..world.actions import fold
from .base import ForwardContext, Objective


def latent_loss_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Same smooth-L1 between layer-normed latents as :func:`latent_loss`, but (B,) instead of a scalar."""
    p = F.layer_norm(pred.float(), pred.shape[-1:])
    t = F.layer_norm(target.float(), target.shape[-1:])
    return F.smooth_l1_loss(p, t, reduction="none").mean((1, 2))


class InverseDynamicsObjective(Objective):
    """g(z_prev, z_hat[h]) -> action[h] with MSE. z_prev = last context latent (stop-grad) for h = 0, else z_hat[h-1].
    The gradient reaches the predictor through z_hat but never the encoder, so z_hat must carry the action."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg = ctx.cfg
        if cfg.w_inverse <= 0 or not ctx.has_actions or ctx.model.inverse_head is None:
            return None
        zh = ctx.z_hat_dec
        if zh is None:       # predictor on stop-grad context latents: the gradient reaches the predictor, not the encoder
            zh = ctx.model.predictor(ctx.z_ctx.detach(), ctx.actions, ctx.ctx_mask)
        prev = torch.cat([ctx.z_ctx[:, -1:].detach(), zh[:, :-1]], 1)
        pred = ctx.model.inverse_head(torch.cat([prev, zh], -1))
        m = F.mse_loss(pred, fold(ctx.actions, cfg.actions_per_patch))
        return cfg.w_inverse * m, {"inverse": m}


class ActionContrastObjective(Objective):
    """Run the predictor on batch-permuted actions; require latent_loss(true) + margin < latent_loss(permuted)
    per sample (hinge). Targets are the (stop-grad) EMA latents, so the predictor must use the action to win."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg = ctx.cfg
        if cfg.w_contrast <= 0 or not ctx.has_actions or ctx.B < 2:
            return None
        B = ctx.B
        shift = int(torch.randint(1, B, ()).item())
        perm = torch.roll(torch.arange(B, device=ctx.device), shift)
        a_perm = ctx.actions[perm]
        z_perm = ctx.model.predictor(ctx.z_ctx, a_perm, ctx.ctx_mask)
        l_true = latent_loss_per_sample(ctx.z_hat, ctx.z_tgt)
        l_perm = latent_loss_per_sample(z_perm, ctx.z_tgt)
        gap = l_perm - l_true
        m = F.relu(cfg.contrast_margin - gap).mean()
        return cfg.w_contrast * m, {"contrast": m, "contrast_gap": gap.mean().detach()}
