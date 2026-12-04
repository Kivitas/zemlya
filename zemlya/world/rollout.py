"""Horizon extension: chunked autoregressive latent rollout beyond ``max_horizon_patches``.

The predictor emits at most ``max_horizon_patches`` latents per call. To go further, each chunk's
predicted latents are appended to the context latents and the next chunk is predicted with the next
actions (no retraining; accuracy degrades with horizon since errors compound)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from ..objectives.rl import symexp

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya


def rollout_latents(model: "Zemlya", z_ctx: torch.Tensor, actions: torch.Tensor,
                    ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(B,N,D),(B,H_total*k,A) -> (B,H_total,D). Identical to ``model.imagine`` when H <= max horizon."""
    M = model.cfg.max_horizon_patches
    k = model.cfg.actions_per_patch
    H = actions.shape[1] // k
    if H <= M or model.cfg.world_model == "stepwise":   # step-wise dynamics have no horizon cap
        return model.imagine(z_ctx, actions, ctx_mask)
    z, m, outs = z_ctx, ctx_mask, []
    for i in range(0, H, M):
        a = actions[:, i * k:(i + M) * k]
        pred = model.imagine(z, a, m)
        outs.append(pred)
        z = torch.cat([z, pred], 1)
        if m is not None:
            m = torch.cat([m.bool(), torch.ones(pred.shape[0], pred.shape[1], dtype=torch.bool, device=m.device)], 1)
    return torch.cat(outs, 1)


def forecast_long(model: "Zemlya", context: torch.Tensor, horizon_steps: int,
                  actions: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Like ``Zemlya.forecast`` but for any horizon. Returns (B, horizon_steps, C, Q) in original units."""
    cfg = model.cfg
    H = -(-horizon_steps // cfg.patch_len)
    z_ctx, stats, pm = model.encode(context, mask, return_mask=True)
    if actions is None:
        actions = context.new_zeros(context.shape[0], H * cfg.actions_per_patch, cfg.action_dim)
    q = model.forecast_head(rollout_latents(model, z_ctx, actions, pm))      # (B,H,P,C,Q)
    q = q.reshape(q.shape[0], H * cfg.patch_len, cfg.channels, -1)
    q = q * stats.std.unsqueeze(-1) + stats.mean.unsqueeze(-1)
    return q[:, :horizon_steps]


def score_long(model: "Zemlya", z_ctx: torch.Tensor, actions: torch.Tensor, action_cost: float = 0.0,
               pessimism: float = 1.0, ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Discounted imagined return of an action sequence of any length: (B,N,D),(B,H,A) -> (B,)."""
    cfg = model.cfg
    z_hat = rollout_latents(model, z_ctx, actions, ctx_mask)
    H = actions.shape[1] // cfg.actions_per_patch
    disc = cfg.gamma ** torch.arange(H, device=actions.device, dtype=z_hat.dtype)
    r = symexp(model.critic.reward(z_hat, actions))
    v = symexp(model.critic.value(z_hat[:, -1:]))[..., 0]
    ret = (r * disc).sum(-1) + cfg.gamma ** H * v
    total = ret.mean(0) - pessimism * ret.std(0, unbiased=False)
    if action_cost > 0:
        total = total - action_cost * actions.pow(2).mean(dim=(1, 2))
    return total


class _LongView:
    """Read-only view of a model whose ``imagine`` is the chunked rollout (everything else delegates).
    Lets ``planning.score.score`` score action sequences longer than ``max_horizon_patches``."""

    def __init__(self, model: "Zemlya"):
        self._m = model

    def imagine(self, z_ctx, actions, ctx_mask=None):
        return rollout_latents(self._m, z_ctx, actions, ctx_mask)

    def __getattr__(self, name):
        return getattr(self._m, name)


def long_view(model: "Zemlya") -> "Zemlya":
    return _LongView(model)  # type: ignore[return-value]
