"""Reward/value ensemble (scalar symlog regression or DreamerV3 two-hot categorical)."""
from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ZemlyaConfig
from ..nn.layers import MLP
from ..world.actions import fold

SYMLOG_LIMIT = 8.0   # bin axis range; matches the clamp in ``symexp``


class _GradScale(torch.autograd.Function):
    """Identity forward; multiplies the gradient by ``scale`` backward."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    return x if scale == 1.0 else _GradScale.apply(x, float(scale))


def twohot(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Two-hot encode symlog-space values ``x`` (...) over sorted ``bins`` (n,) -> (..., n)."""
    n = bins.numel()
    x = x.clamp(bins[0], bins[-1])
    step = (bins[-1] - bins[0]) / (n - 1)
    pos = (x - bins[0]) / step
    lo = pos.floor().clamp(0, n - 2)
    w_hi = (pos - lo).clamp(0, 1)
    lo = lo.long()
    out = torch.zeros(*x.shape, n, device=x.device, dtype=x.dtype)
    out.scatter_(-1, lo.unsqueeze(-1), (1 - w_hi).unsqueeze(-1))
    out.scatter_add_(-1, (lo + 1).unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def _zero_last(mlp: MLP) -> MLP:
    last = mlp.net[-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return mlp


class CriticHead(nn.Module):
    """Ensemble of reward models r(z,a) and value models V(z), both in symlog space (DreamerV3).
    Ensemble disagreement is the epistemic-uncertainty signal used for pessimistic planning.

    ``reward``/``value`` always return scalar symlog-space values (K,B,H); with ``critic_dist="twohot"``
    they are the expectation of the categorical distribution, ``reward_logits``/``value_logits`` give
    the (K,B,H,bins) logits. With ``decision_latent="branch"`` a zero-init residual adapter maps z to a
    'decision latent' used by every head here."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        K, d, h, A = cfg.critic_ensemble, cfg.d_model, cfg.head_hidden, cfg.action_dim * cfg.actions_per_patch
        self.k = cfg.actions_per_patch
        self.twohot = cfg.critic_dist == "twohot"
        self.grad_scale = cfg.decision_grad_scale
        o = cfg.critic_bins if self.twohot else 1
        self.rew = nn.ModuleList(MLP(d + A, h, o) for _ in range(K))
        self.val = nn.ModuleList(MLP(d, h, o) for _ in range(K))
        if self.twohot:   # uniform logits at init -> expected symlog value 0
            for m in (*self.rew, *self.val):
                _zero_last(m)
            self.register_buffer("bins", torch.linspace(-SYMLOG_LIMIT, SYMLOG_LIMIT, cfg.critic_bins),
                                 persistent=False)
        self.adapter: Optional[nn.Module] = None
        if cfg.decision_latent == "branch":
            ah = cfg.decision_hidden or h
            self.adapter = nn.Sequential(nn.Linear(d, ah), nn.SiLU(), nn.Linear(ah, d))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)
        self.val_target: Optional[nn.ModuleList] = None
        if cfg.imagination_weight > 0 or cfg.value_slow_target:   # slow EMA copy of the value nets (imagination bootstrap)
            self.val_target = copy.deepcopy(self.val).requires_grad_(False)

    # ------------------------------------------------------------------ decision latent
    def decision_latent(self, z: torch.Tensor, route: bool = False) -> torch.Tensor:
        """z + adapter(z) in branch mode (identity otherwise). ``route=True`` (training only) stops the
        gradient through the identity path and scales the one through the adapter, so the decision
        loss reaches upstream modules only via the branch."""
        if self.adapter is None:
            return z
        if route:
            return z.detach() + self.adapter(grad_scale(z, self.grad_scale))
        return z + self.adapter(z)

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        """(...,bins) logits -> expected symlog-space value (...)."""
        return (F.softmax(logits.float(), -1) * self.bins).sum(-1).to(logits.dtype)

    def encode_targets(self, x: torch.Tensor) -> torch.Tensor:
        """symlog-space targets (...) -> two-hot (...,bins)."""
        return twohot(x.float(), self.bins)

    # ------------------------------------------------------------------ outputs
    def reward_logits(self, z, a, route: bool = False) -> torch.Tensor:     # -> (K,B,H,bins)
        x = torch.cat([self.decision_latent(z, route), fold(a, self.k)], -1)     # a: (B,H*k,A) -> (B,H,k*A)
        return torch.stack([n(x) for n in self.rew])

    def value_logits(self, z, route: bool = False, target: bool = False) -> torch.Tensor:
        z = self.decision_latent(z, route)
        nets = self.val_target if target else self.val
        return torch.stack([n(z) for n in nets])

    def reward(self, z: torch.Tensor, a: torch.Tensor, route: bool = False) -> torch.Tensor:   # (K,B,H)
        out = self.reward_logits(z, a, route)
        return self.decode(out) if self.twohot else out.squeeze(-1)

    def value(self, z: torch.Tensor, route: bool = False, target: bool = False) -> torch.Tensor:  # (K,B,H)
        out = self.value_logits(z, route, target)
        return self.decode(out) if self.twohot else out.squeeze(-1)

    @torch.no_grad()
    def update_value_target(self, decay: float) -> None:
        if self.val_target is None:
            return
        for pt, p in zip(self.val_target.parameters(), self.val.parameters()):
            pt.mul_(decay).add_(p.detach(), alpha=1 - decay)
