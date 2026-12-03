"""EMA target network (training-only) and legacy checkpoint-key remapping."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMATarget(nn.Module):
    """Frozen exponential-moving-average copy of an encoder (training-only target network)."""

    def __init__(self, online: nn.Module):
        super().__init__()
        self.encoder = copy.deepcopy(online)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, online: nn.Module, momentum: float) -> None:
        """theta_target <- momentum * theta_target + (1 - momentum) * theta_online."""
        for pt, po in zip(self.encoder.parameters(), online.parameters()):
            pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)

    def forward(self, *args, **kwargs):
        return self.encoder(*args, **kwargs)


EMA_PREFIX = "ema."
LEGACY_EMA_PREFIX = "target_encoder."


def remap_legacy_ema_keys(state_dict, prefix, *args):
    """load_state_dict pre-hook: checkpoints written before EMATarget stored the EMA as 'target_encoder.*'."""
    old = prefix + LEGACY_EMA_PREFIX
    for k in [k for k in state_dict if k.startswith(old)]:
        state_dict[prefix + EMA_PREFIX + "encoder." + k[len(old):]] = state_dict.pop(k)
