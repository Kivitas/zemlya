"""Decision objectives: reward, lambda-return value and behavior-policy losses, plus symlog helpers."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .base import ForwardContext, Objective


def symlog(x: torch.Tensor) -> torch.Tensor:
    """DreamerV3 symmetric log: scale-free regression targets for rewards/values."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor, limit: float = 8.0) -> torch.Tensor:
    """Inverse of symlog. The clamp (|x|<=8 -> |y|<~3000) stops bootstrapped value targets from
    feeding back on themselves exponentially (this diverged to NaN without it)."""
    x = x.clamp(-limit, limit)
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


def lambda_returns(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float):
    """rewards r_0..r_{H-1}, values V_h = value of the state after step h (both (B,H), real units).
    Returns targets R_h for V_h, h=0..H-1 (R_{H-1}=V_{H-1}), and the ctx-state target."""
    H = rewards.shape[1]
    R = [None] * H
    R[H - 1] = values[:, H - 1]
    for h in reversed(range(H - 1)):
        R[h] = rewards[:, h + 1] + gamma * ((1 - lam) * values[:, h + 1] + lam * R[h + 1])
    R = torch.stack(R, 1)
    ctx = rewards[:, 0] + gamma * ((1 - lam) * values[:, 0] + lam * R[:, 0])
    return R, ctx


def gaussian_nll(mean, log_std, target) -> torch.Tensor:
    return (log_std + 0.5 * ((target - mean) / log_std.exp()) ** 2).mean()


class RewardObjective(Objective):
    """Reward-ensemble regression in symlog space (needs real actions and rewards)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_rewards:
            return None
        r_pred = ctx.model.critic.reward(ctx.zh, ctx.actions)              # (K,B,H) symlog
        m = F.mse_loss(r_pred, symlog(ctx.rewards).expand_as(r_pred))
        return ctx.cfg.w_reward * m, {"reward": m}


class ValueObjective(Objective):
    """Value-ensemble regression onto lambda-return targets (needs real actions and rewards)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_rewards:
            return None
        cfg, critic, rewards = ctx.cfg, ctx.model.critic, ctx.rewards
        zz = torch.cat([ctx.zl[:, None], ctx.zh], 1)
        with torch.no_grad():                                              # lambda-return value targets
            v_all = symexp(critic.value(zz).mean(0))                       # (B,1+H)
            R, R_ctx = lambda_returns(rewards, v_all[:, 1:], cfg.gamma, cfg.lam)
        v_pred = critic.value(zz)                                          # (K,B,1+H)
        v_tgt = symlog(torch.cat([R_ctx[:, None], R], 1))[None].expand_as(v_pred)
        m = F.mse_loss(v_pred[..., :-1], v_tgt[..., :-1])                  # last has no signal
        return cfg.w_value * m, {"value": m}


class PolicyObjective(Objective):
    """Gaussian NLL of the logged actions under the return-conditioned policy head."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_actions:
            return None
        keep = None
        if ctx.has_rewards:
            keep = torch.rand(ctx.B, device=ctx.device) >= ctx.cfg.return_dropout
        mean, log_std = ctx.model.policy_head(ctx.zl, ctx.H, ctx.returns, keep)
        m = gaussian_nll(mean, log_std, ctx.actions)
        return ctx.cfg.w_policy * m, {"policy": m}
