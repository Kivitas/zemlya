"""Reward/value ensemble."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ZemlyaConfig
from ..nn.layers import MLP


class CriticHead(nn.Module):
    """Ensemble of reward models r(z,a) and value models V(z), both in symlog space (DreamerV3).
    Ensemble disagreement is the epistemic-uncertainty signal used for pessimistic planning."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        K, d, h, A = cfg.critic_ensemble, cfg.d_model, cfg.head_hidden, cfg.action_dim
        self.rew = nn.ModuleList(MLP(d + A, h, 1) for _ in range(K))
        self.val = nn.ModuleList(MLP(d, h, 1) for _ in range(K))

    def reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:   # -> (K,B,H) symlog
        x = torch.cat([z, a], -1)
        return torch.stack([n(x).squeeze(-1) for n in self.rew])

    def value(self, z: torch.Tensor) -> torch.Tensor:                      # -> (K,B,H) symlog
        return torch.stack([n(z).squeeze(-1) for n in self.val])
