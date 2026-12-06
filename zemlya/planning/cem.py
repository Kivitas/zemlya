"""Latent-space CEM planner. One encoder pass, then all candidates are scored by the (small)
predictor in a single batched call -- no environment or decoder in the loop."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from .score import cast_context
from .score import score as score_actions

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya


def refine_plan(model: "Zemlya", z_ctx: torch.Tensor, plan0: torch.Tensor, score0: Optional[torch.Tensor] = None, *,
                steps: int = 5, lr: float = 0.05, risk_aversion: float = 0.0, action_cost: float = 0.0,
                goal: Optional[torch.Tensor] = None, goal_weight: float = 1.0, pessimism: float = 1.0,
                ctx_mask: Optional[torch.Tensor] = None, value_weight: float = 1.0,
                prior: Optional[torch.Tensor] = None, prior_weight: float = 0.0,
                max_deviation: Optional[float] = None):
    """Adam ascent on the latent score w.r.t. the actions (clamped to the action bounds each step).
    Returns (best_plan, best_score) with best_score >= score(plan0) per row. Safe to call under no_grad."""
    lo, hi = model.cfg.action_low, model.cfg.action_high
    z = z_ctx.detach()

    def sc(a: torch.Tensor) -> torch.Tensor:
        t = score_actions(model, z, a, risk_aversion, action_cost, goal, goal_weight, pessimism, ctx_mask=ctx_mask,
                          value_weight=value_weight)
        if prior is not None and prior_weight > 0:
            t = t - prior_weight * (a - prior).pow(2).mean(dim=(1, 2))
        return t

    def project(a: torch.Tensor) -> torch.Tensor:
        if prior is not None and max_deviation is not None:
            a = torch.max(torch.min(a, prior + max_deviation), prior - max_deviation)
        return a.clamp(lo, hi)

    with torch.enable_grad():
        x = project(plan0.detach()).clone().requires_grad_(True)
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
                x.copy_(project(x))
    return best_plan, best_score


@torch.no_grad()
def plan(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
         horizon_patches: Optional[int] = None, num_samples: int = 128, iters: int = 4,
         elite_frac: float = 0.1, risk_aversion: float = 0.0, action_cost: float = 0.0,
         min_std: float = 0.02, goal_future: Optional[torch.Tensor] = None, goal_weight: float = 1.0,
         init_plan: Optional[torch.Tensor] = None, target_return=None, pessimism: float = 1.0,
         generator: Optional[torch.Generator] = None, policy_samples: int = 0, std_decay: float = 1.0,
         grad_steps: int = 0, grad_lr: float = 0.05, elite_weighting: str = "mean",
         temperature: float = 1.0, value_weight: float = 1.0, policy_prior_weight: float = 0.0,
         max_deviation: Optional[float] = None, safe_margin: Optional[float] = None,
         ctx_actions: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """CEM search over action sequences scored in latent space. Returns action/plan/score/uncertainty/mode.

    Options (defaults reproduce plain CEM exactly):
      policy_samples   number of candidates per iteration drawn from the policy head's Gaussian
      std_decay        multiplies the CEM std after each iteration
      grad_steps/lr    Adam ascent on the score through the differentiable predictor after CEM
                       (the best plan seen is kept, so the result is never worse than the CEM plan)
      value_weight     scales the terminal-value bootstrap in the score (0 = imagined rewards only)
      policy_prior_weight  subtracts w * mean((a - policy_plan)^2) from every candidate's score (soft trust region)
      max_deviation    hard trust region: candidates are clipped to policy_plan +- max_deviation
      safe_margin      safe-improvement rule: return the policy plan unless the model score (without the prior
                       penalty) of the found plan beats the policy plan's by more than this margin
      ctx_actions      (B,N*k,A) actions that produced the context patches (cfg.action_in_context models)
      elite_weighting  'mean' (plain elite mean/std) | 'softmax' (MPPI-style, ``temperature``)"""
    assert elite_weighting in ("mean", "softmax"), elite_weighting
    cfg = model.cfg
    H = horizon_patches or cfg.max_horizon_patches
    A, S = cfg.action_dim, num_samples
    kap = cfg.actions_per_patch            # actions per patch: plans/candidates are (.., H*kap, A)
    lo, hi = cfg.action_low, cfg.action_high

    context = cast_context(model, context)
    z_ctx, _, pm = model.encode(context, mask, return_mask=True, ctx_actions=ctx_actions)
    B = z_ctx.shape[0]
    mean, log_std = model.policy_head(z_ctx, H, target_return, None, pm)               # amortized warm start
    mean, log_std = mean.float(), log_std.float()                      # CEM statistics stay fp32
    pol_mean = mean.clamp(lo, hi)
    pol_log_std = log_std
    if init_plan is not None:                                          # MPC warm start (shifted last plan)
        mean = init_plan[:, :H * kap].to(mean)
    mean = mean.clamp(lo, hi)
    goal = goal_b = None
    if goal_future is not None:
        goal_b = model.encode_goal(context, cast_context(model, goal_future), mask)[:, :H]
        goal = goal_b.repeat_interleave(num_samples, dim=0)
        H = min(H, goal.shape[1])
        mean, log_std = mean[:, :H * kap], log_std[:, :H * kap]
        pol_mean, pol_log_std = pol_mean[:, :H * kap], pol_log_std[:, :H * kap]
    std = log_std.exp().clamp(min=min_std)
    z_rep = z_ctx.repeat_interleave(S, dim=0)
    pm_rep = None if pm is None else pm.repeat_interleave(S, dim=0)

    pol_std = pol_log_std.exp().clamp(min=min_std)
    best_score = torch.full((B,), float("-inf"), device=context.device)
    best_plan = mean.clone()
    k = max(2, int(S * elite_frac))
    for _ in range(iters):
        noise = torch.randn(B, S, H * kap, A, device=context.device, dtype=torch.float32, generator=generator)
        cand = (mean[:, None] + std[:, None] * noise).clamp(lo, hi)
        n_pol = min(policy_samples, S - 1)
        if n_pol > 0:                                                  # policy-sampled candidates
            pn = torch.randn(B, n_pol, H * kap, A, device=context.device, dtype=torch.float32, generator=generator)
            pol = (pol_mean[:, None] + pol_std[:, None] * pn).clamp(lo, hi)
            cand = torch.cat([cand[:, :S - n_pol], pol], 1)
        if max_deviation is not None:
            cand = torch.max(torch.min(cand, pol_mean[:, None] + max_deviation), pol_mean[:, None] - max_deviation)
            cand = cand.clamp(lo, hi)
        cand[:, 0] = mean                                              # always re-score the mean
        score = score_actions(model, z_rep, cand.reshape(B * S, H * kap, A), risk_aversion, action_cost, goal,
                              goal_weight, pessimism, ctx_mask=pm_rep, value_weight=value_weight).view(B, S)
        if policy_prior_weight > 0:
            score = score - policy_prior_weight * (cand - pol_mean[:, None]).pow(2).mean(dim=(2, 3))
        top = score.topk(k, dim=1).indices
        elite = torch.gather(cand, 1, top[:, :, None, None].expand(B, k, H * kap, A))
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
                                            goal_weight=goal_weight, pessimism=pessimism, ctx_mask=pm,
                                            value_weight=value_weight, prior=pol_mean,
                                            prior_weight=policy_prior_weight, max_deviation=max_deviation)
    if safe_margin is not None:
        raw = lambda p: score_actions(model, z_ctx, p, risk_aversion, action_cost, goal_b, goal_weight,  # noqa: E731
                                      pessimism, ctx_mask=pm, value_weight=value_weight)
        s_best, s_pol = raw(best_plan), raw(pol_mean)
        keep = (s_best - s_pol) > safe_margin
        best_plan = torch.where(keep[:, None, None], best_plan, pol_mean)
        best_score = torch.where(keep, s_best, s_pol)
    _, unc = score_actions(model, z_ctx, best_plan, pessimism=pessimism, return_uncertainty=True, ctx_mask=pm)
    return {"action": best_plan[:, 0], "plan": best_plan, "score": best_score, "uncertainty": unc, "mode": "plan"}
