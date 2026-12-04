"""Latent-space scoring of candidate action sequences."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from ..objectives.rl import symexp

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya


def cast_context(model: "Zemlya", x: torch.Tensor) -> torch.Tensor:
    """Cast an input to a half-precision model's dtype (no-op for fp32 models, so default numerics are unchanged)."""
    dt = next(model.parameters()).dtype
    return x.to(dt) if dt in (torch.bfloat16, torch.float16) and x.is_floating_point() else x


def score(model: "Zemlya", z_ctx: torch.Tensor, actions: torch.Tensor,
          risk_aversion: float = 0.0, action_cost: float = 0.0,
          goal_latents: Optional[torch.Tensor] = None, goal_weight: float = 1.0,
          pessimism: float = 1.0, return_uncertainty: bool = False,
          ctx_mask: Optional[torch.Tensor] = None,
          value_weight: float = 1.0) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Score candidate action sequences purely in latent space (MuZero-style: imagined
    discounted rewards + terminal value). (B,N,D),(B,H*k,A) -> (B,)  (k = cfg.actions_per_patch)
      pessimism      penalizes critic-ensemble disagreement (epistemic uncertainty)
      risk_aversion  penalizes forecast quantile spread (aleatoric uncertainty)
      goal_latents   (B,H,D) adds a JEPA-WM-style latent-distance tracking cost
      value_weight   scales the terminal-value bootstrap (1.0 = default; 0 = reward-only)
      ctx_mask       (B,N) bool patch validity of z_ctx (padded latents are not attended)"""
    cfg = model.cfg
    # network passes run in the latents' dtype (bf16/fp16 models); scores, bounds and penalties stay fp32
    a_net = actions.to(z_ctx.dtype)
    z_hat = model.imagine(z_ctx, a_net, ctx_mask)
    H = actions.shape[1] // cfg.actions_per_patch                       # patches (actions are (B,H*k,A))
    disc = cfg.gamma ** torch.arange(H, device=actions.device, dtype=torch.float32)
    r = symexp(model.critic.reward(z_hat, a_net).float())               # (K,B,H)
    v = symexp(model.critic.value(z_hat[:, -1:]).float())[..., 0]       # (K,B)
    ret = (r * disc).sum(-1) + value_weight * cfg.gamma ** H * v                       # (K,B)
    unc = ret.std(0, unbiased=False)
    total = ret.mean(0) - pessimism * unc
    if risk_aversion > 0:
        q = model.forecast_head(z_hat).float()
        total = total - risk_aversion * (q[..., -1] - q[..., 0]).mean(dim=(1, 2, 3))
    if goal_latents is not None:
        ph = F.layer_norm(z_hat.float(), z_hat.shape[-1:])
        gl = F.layer_norm(goal_latents.float(), z_hat.shape[-1:])
        total = total - goal_weight * (ph - gl).pow(2).mean(dim=(1, 2))
    if action_cost > 0:
        total = total - action_cost * actions.pow(2).mean(dim=(1, 2))
    return (total, unc) if return_uncertainty else total
