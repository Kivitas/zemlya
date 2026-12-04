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


def twohot_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between softmax(logits) and a (two-hot) target distribution, mean over leading dims."""
    return -(target * F.log_softmax(logits.float(), -1)).sum(-1).mean()


class RewardObjective(Objective):
    """Reward-ensemble regression in symlog space (needs real actions and rewards)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_rewards:
            return None
        critic = ctx.model.critic
        tgt = symlog(ctx.rewards)
        if critic.twohot:
            logits = critic.reward_logits(ctx.zh_critic, ctx.actions, ctx.route)       # (K,B,H,bins)
            m = twohot_ce(logits, critic.encode_targets(tgt)[None].expand_as(logits))
        else:
            r_pred = critic.reward(ctx.zh_critic, ctx.actions, ctx.route)              # (K,B,H) symlog
            m = F.mse_loss(r_pred, tgt.expand_as(r_pred))
        return ctx.cfg.w_reward * m, {"reward": m}


class ValueObjective(Objective):
    """Value-ensemble regression onto lambda-return targets (needs real actions and rewards)."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_rewards:
            return None
        cfg, critic, rewards = ctx.cfg, ctx.model.critic, ctx.rewards
        zz = torch.cat([ctx.zl[:, None], ctx.zh_critic], 1)
        with torch.no_grad():                                              # lambda-return value targets
            v_all = symexp(critic.value(zz, ctx.route, target=cfg.value_slow_target).mean(0))  # (B,1+H)
            R, R_ctx = lambda_returns(rewards, v_all[:, 1:], cfg.gamma, cfg.lam)
        tgt = symlog(torch.cat([R_ctx[:, None], R], 1))
        if critic.twohot:
            logits = critic.value_logits(zz, ctx.route)[:, :, :-1]         # last has no signal
            m = twohot_ce(logits, critic.encode_targets(tgt[:, :-1])[None].expand_as(logits))
        else:
            v_pred = critic.value(zz, ctx.route)                           # (K,B,1+H)
            v_tgt = tgt[None].expand_as(v_pred)
            m = F.mse_loss(v_pred[..., :-1], v_tgt[..., :-1])              # last has no signal
        return cfg.w_value * m, {"value": m}


class PolicyObjective(Objective):
    """Gaussian NLL of the logged actions under the return-conditioned policy head."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not ctx.has_actions:
            return None
        keep = None
        if ctx.has_rewards:
            keep = torch.rand(ctx.B, device=ctx.device) >= ctx.cfg.return_dropout
        mean, log_std = ctx.model.policy_head(ctx.zc, ctx.H, ctx.returns, keep, ctx.ctx_mask)
        m = gaussian_nll(mean, log_std, ctx.actions)
        return ctx.cfg.w_policy * m, {"policy": m}


class ImaginationObjective(Objective):
    """DreamerV3-style imagination for the value ensemble (``cfg.imagination_weight > 0``, after
    ``model.set_step`` reaches ``imagination_start_step``).

    From the real (stop-grad) context latents the policy head's mean actions drive the predictor; predicted
    rewards and a slowly-updated value target (EMA of the value nets, ``critic_ema``) give lambda-returns of
    the imagined latents, which the value nets regress (symlog MSE / two-hot CE). Returns are scaled by a
    running 5-95 percentile range (``max(1, range)``) to keep the loss magnitude stable. Nothing here
    reaches the encoder or predictor; non-finite targets are zeroed and a non-finite loss is skipped.
    The hindsight-return :class:`ValueObjective` stays as an auxiliary."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg, model = ctx.cfg, ctx.model
        if cfg.imagination_weight <= 0 or model.step < cfg.imagination_start_step or not ctx.has_actions:
            return None
        critic = model.critic
        with torch.no_grad():
            z_ctx = ctx.z_ctx.detach()
            zl = z_ctx[:, -1]
            mean, _ = model.policy_head(z_ctx, ctx.H, None, None, ctx.ctx_mask)
            a_img = mean.clamp(cfg.action_low, cfg.action_high)
            z_img = model.predictor(z_ctx, a_img)                                      # (B,H,D)
            zz = torch.cat([zl[:, None], z_img], 1)
            r_img = symexp(critic.reward(z_img, a_img).mean(0))                        # (B,H) real units
            v_all = symexp(critic.value(zz, target=True).mean(0))                      # (B,1+H) slow target
            R, R_ctx = lambda_returns(r_img, v_all[:, 1:], cfg.gamma, cfg.lam)
            rets = torch.cat([R_ctx[:, None], R], 1)
            rets = torch.nan_to_num(rets, nan=0.0, posinf=3000.0, neginf=-3000.0)
            tgt = symlog(rets)[:, :-1]
            flat = tgt.flatten().float()
            lo, hi = torch.quantile(flat, 0.05), torch.quantile(flat, 0.95)
            model.update_return_scale((hi - lo).item(), cfg.imagination_ret_decay)
            scale = max(1.0, model.ret_scale.item())
        if critic.twohot:
            logits = critic.value_logits(zz.detach())[:, :, :-1]
            m = twohot_ce(logits, critic.encode_targets(tgt)[None].expand_as(logits))
        else:
            v_pred = critic.value(zz.detach())[..., :-1]
            m = F.mse_loss(v_pred, tgt[None].expand_as(v_pred))
        m = m / scale
        if not torch.isfinite(m):
            return None
        return cfg.imagination_weight * m, {"imag_value": m.detach(), "imag_scale": torch.tensor(scale)}
