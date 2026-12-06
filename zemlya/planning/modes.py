"""Operating modes: 'policy' (amortized), 'plan' (CEM) and 'auto' (policy first, search when unsure)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from .cem import plan
from .score import cast_context
from .score import score as score_actions
from .uncertainty import SIGNALS, signal

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya

_ACT_KEYS = ("horizon_patches", "target_return", "pessimism", "ctx_actions")


@dataclass
class Selector:
    """Chooses which rows of a batch get the expensive search in 'auto' mode.

    threshold  rows whose critic-ensemble uncertainty exceeds it are candidates
    budget     optional cap on the number of searched rows per call (most uncertain first)"""

    threshold: float
    budget: Optional[int] = None

    def __call__(self, uncertainty: torch.Tensor) -> torch.Tensor:
        need = uncertainty > self.threshold
        if self.budget is not None and int(need.sum()) > self.budget:
            top = torch.where(need, uncertainty, torch.full_like(uncertainty, float("-inf"))).topk(self.budget).indices
            need = torch.zeros_like(need)
            need[top] = True
        return need


@torch.no_grad()
def act(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
        horizon_patches: Optional[int] = None, target_return=None, pessimism: float = 1.0,
        ctx_actions: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """'System 1': amortized policy only. One encoder pass + one predictor pass (for uncertainty)."""
    H = horizon_patches or model.cfg.max_horizon_patches
    z_ctx, _, pm = model.encode(cast_context(model, context), mask, return_mask=True, ctx_actions=ctx_actions)
    mean, _ = model.policy_head(z_ctx, H, target_return, None, pm)
    pl = mean.float().clamp(model.cfg.action_low, model.cfg.action_high)
    sc, unc = score_actions(model, z_ctx, pl, pessimism=pessimism, return_uncertainty=True, ctx_mask=pm)
    return {"action": pl[:, 0], "plan": pl, "score": sc, "uncertainty": unc, "mode": "policy"}


def _subset_kwargs(kw: Dict[str, Any], idx: torch.Tensor, init_plan: torch.Tensor) -> Dict[str, Any]:
    sub = dict(kw)
    sub["init_plan"] = init_plan
    if sub.get("goal_future") is not None:
        sub["goal_future"] = sub["goal_future"][idx]
    if sub.get("ctx_actions") is not None:
        sub["ctx_actions"] = sub["ctx_actions"][idx]
    tr = sub.get("target_return")
    if torch.is_tensor(tr) and tr.ndim > 0:
        sub["target_return"] = tr[idx]
    return sub


def _merge(out: Dict[str, Any], idx: torch.Tensor, res: Dict[str, Any]) -> None:
    H = res["plan"].shape[1]
    out["plan"] = out["plan"].clone()
    out["plan"][idx, :H] = res["plan"]
    out["action"] = out["plan"][:, 0]
    out["score"] = out["score"].clone()
    out["score"][idx] = res["score"]
    out["uncertainty"] = out["uncertainty"].clone()
    out["uncertainty"][idx] = res["uncertainty"]


@torch.no_grad()
def decide(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
           mode: str = "plan", uncertainty_threshold: Optional[float] = None,
           search_budget: Optional[int] = None, uncertainty: str = "ensemble", **kw) -> Dict[str, Any]:
    """mode='policy' (fast, amortized) | 'plan' (CEM search, 'System 2') | 'auto'
    (policy first; search only for rows whose critic-ensemble uncertainty exceeds the threshold,
    optionally capped at ``search_budget`` rows -- adaptive compute, ideal for small models).

    ``uncertainty`` picks the signal compared with the threshold in 'auto': 'ensemble' (default, critic-ensemble std)
    | 'consistency' (score std under context perturbation) | 'latent_error' (one-step latent prediction error on the
    observed past). See docs/results/uncertainty_calibration.md: none of them is a reliable predictor of
    plan-beats-policy on the benchmark tasks. The safe-improvement gate is ``safe_margin`` (passed to ``plan``)."""
    assert uncertainty in SIGNALS, uncertainty
    if mode == "plan":
        return plan(model, context, mask, **kw)
    out = act(model, context, mask, **{k: kw[k] for k in _ACT_KEYS if k in kw})
    if mode == "policy":
        return out
    assert mode == "auto" and uncertainty_threshold is not None
    sig = signal(uncertainty, model, cast_context(model, context), mask, out)
    need = Selector(uncertainty_threshold, search_budget)(sig)
    out["searched"] = need
    if uncertainty != "ensemble":                      # default output keys are unchanged
        out["selection_signal"] = sig
    if need.any():
        idx = need.nonzero().squeeze(-1)
        sub = _subset_kwargs(kw, idx, out["plan"][idx])
        res = plan(model, context[idx], None if mask is None else mask[idx], **sub)
        _merge(out, idx, res)
    out["mode"] = "auto"
    return out
