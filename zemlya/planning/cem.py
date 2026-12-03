"""Latent-space CEM planner. One encoder pass, then all candidates are scored by the (small)
predictor in a single batched call -- no environment or decoder in the loop."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from .score import score as score_actions

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya


def refine_plan(model: "Zemlya", z_ctx: torch.Tensor, plan0: torch.Tensor, score0: Optional[torch.Tensor] = None, *,
                steps: int = 5, lr: float = 0.05, risk_aversion: float = 0.0, action_cost: float = 0.0,
                goal: Optional[torch.Tensor] = None, goal_weight: float = 1.0, pessimism: float = 1.0,
                ctx_mask: Optional[torch.Tensor] = None):
    """Adam ascent on the latent score w.r.t. the actions (clamped to the action bounds each step).
    Returns (best_plan, best_score) with best_score >= score(plan0) per row. Safe to call under no_grad."""
    lo, hi = model.cfg.action_low, model.cfg.action_high
    z = z_ctx.detach()

    def sc(a: torch.Tensor) -> torch.Tensor:
        return score_actions(model, z, a, risk_aversion, action_cost, goal, goal_weight, pessimism, ctx_mask=ctx_mask)

    with torch.enable_grad():
        x = plan0.detach().clamp(lo, hi).clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        best_plan, best_score = x.detach().clone(), None
        if score0 is not None and torch.isfinite(score0).all():
            best_score = score0.detach().clone()
        for i in range(steps + 1):
            s = sc(x)
            sd = s.detach()
            if best_score is None:
                best_score = torch.full_like(sd, float("-inf"))
            better = sd > best_score
            best_score = torch.where(better, sd, best_score)
            best_plan = torch.where(better[:, None, None], x.detach(), best_plan)
            if i == steps:
                break
            opt.zero_grad()
            g, = torch.autograd.grad(-s.sum(), x)
            x.grad = g
            opt.step()
            with torch.no_grad():
                x.clamp_(lo, hi)
    return best_plan, best_score


@torch.no_grad()
def plan(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
         horizon_patches: Optional[int] = None, num_samples: int = 128, iters: int = 4,
         elite_frac: float = 0.1, risk_aversion: float = 0.0, action_cost: float = 0.0,
         min_std: float = 0.02, goal_future: Optional[torch.Tensor] = None, goal_weight: float = 1.0,
         init_plan: Optional[torch.Tensor] = None, target_return=None, pessimism: float = 1.0,
         generator: Optional[torch.Generator] = None, policy_samples: int = 0, std_decay: float = 1.0,
         grad_steps: int = 0, grad_lr: float = 0.05, elite_weighting: str = "mean",
         temperature: float = 1.0) -> Dict[str, Any]:
    """CEM search over action sequences scored in latent space. Returns action/plan/score/uncertainty/mode.

    Options (defaults reproduce plain CEM exactly):
      policy_samples   number of candidates per iteration drawn from the policy head's Gaussian
      std_decay        multiplies the CEM std after each iteration
      grad_steps/lr    Adam ascent on the score through the differentiable predictor after CEM
                       (the best plan seen is kept, so the result is never worse than the CEM plan)
      elite_weighting  'mean' (plain elite mean/std) | 'softmax' (MPPI-style, ``temperature``)"""
    assert elite_weighting in ("mean", "softmax"), elite_weighting
    cfg = model.cfg
    H = horizon_patches or cfg.max_horizon_patches
    A, S = cfg.action_dim, num_samples
    lo, hi = cfg.action_low, cfg.action_high

    z_ctx, _, pm = model.encode(context, mask, return_mask=True)
    B = z_ctx.shape[0]
    mean, log_std = model.policy_head(z_ctx[:, -1], H, target_return)               # amortized warm start
    pol_mean = mean.clamp(lo, hi)
    pol_log_std = log_std
    if init_plan is not None:                                          # MPC warm start (shifted last plan)
        mean = init_plan[:, :H].to(mean)
    mean = mean.clamp(lo, hi)
    goal = goal_b = None
    if goal_future is not None:
        goal_b = model.encode_goal(context, goal_future, mask)[:, :H]
        goal = goal_b.repeat_interleave(num_samples, dim=0)
        H = min(H, goal.shape[1])
        mean, log_std = mean[:, :H], log_std[:, :H]
        pol_mean, pol_log_std = pol_mean[:, :H], pol_log_std[:, :H]
    std = log_std.exp().clamp(min=min_std)
    z_rep = z_ctx.repeat_interleave(S, dim=0)
    pm_rep = None if pm is None else pm.repeat_interleave(S, dim=0)

    pol_std = pol_log_std.exp().clamp(min=min_std)
    best_score = torch.full((B,), float("-inf"), device=context.device)
    best_plan = mean.clone()
    k = max(2, int(S * elite_frac))
    for _ in range(iters):
        noise = torch.randn(B, S, H, A, device=context.device, generator=generator)
        cand = (mean[:, None] + std[:, None] * noise).clamp(lo, hi)
        n_pol = min(policy_samples, S - 1)
        if n_pol > 0:                                                  # policy-sampled candidates
            pn = torch.randn(B, n_pol, H, A, device=context.device, generator=generator)
            pol = (pol_mean[:, None] + pol_std[:, None] * pn).clamp(lo, hi)
            cand = torch.cat([cand[:, :S - n_pol], pol], 1)
        cand[:, 0] = mean                                              # always re-score the mean
        score = score_actions(model, z_rep, cand.reshape(B * S, H, A), risk_aversion, action_cost, goal,
                              goal_weight, pessimism, ctx_mask=pm_rep).view(B, S)
        top = score.topk(k, dim=1).indices
        elite = torch.gather(cand, 1, top[:, :, None, None].expand(B, k, H, A))
        if elite_weighting == "softmax":
            w = torch.softmax(torch.gather(score, 1, top) / max(temperature, 1e-8), dim=1)[:, :, None, None]
            mean = (w * elite).sum(1)
            std = (w * (elite - mean[:, None]).pow(2)).sum(1).sqrt().clamp(min=min_std)
        else:
            mean, std = elite.mean(1), elite.std(1).clamp(min=min_std)
        std = (std * std_decay).clamp(min=min_std)
        b_s, b_i = score.max(1)
        improved = b_s > best_score
        best_score = torch.where(improved, b_s, best_score)
        best_plan = torch.where(improved[:, None, None], cand[torch.arange(B), b_i], best_plan)
    if grad_steps > 0:
        best_plan, best_score = refine_plan(model, z_ctx, best_plan, best_score, steps=grad_steps, lr=grad_lr,
                                            risk_aversion=risk_aversion, action_cost=action_cost, goal=goal_b,
                                            goal_weight=goal_weight, pessimism=pessimism, ctx_mask=pm)
    _, unc = score_actions(model, z_ctx, best_plan, pessimism=pessimism, return_uncertainty=True, ctx_mask=pm)
    return {"action": best_plan[:, 0], "plan": best_plan, "score": best_score, "uncertainty": unc, "mode": "plan"}
