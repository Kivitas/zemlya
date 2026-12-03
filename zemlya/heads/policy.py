"""Return-conditioned amortized policy head."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ZemlyaConfig
from ..nn.layers import MLP
from ..objectives.rl import symlog


class PolicyHead(nn.Module):
    """Amortized, return-conditioned behavior policy (WHAM's 'policy mode' + Decision-Transformer
    style hindsight conditioning). last context latent (+ desired return) -> Gaussian per patch."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        self.ret_embed = nn.Linear(1, cfg.d_model)
        self.null = nn.Parameter(torch.zeros(cfg.d_model))
        self.net = MLP(cfg.d_model, cfg.head_hidden, 2 * cfg.max_horizon_patches * cfg.action_dim)

    def forward(self, z_last: torch.Tensor, horizon: int, ret=None, keep=None):
        """ret: None | float | (B,) desired discounted return (real units); keep:(B,) bool mask of
        which rows use the return (others use the null token) -- used for conditioning dropout."""
        c, B = self.cfg, z_last.shape[0]
        null = self.null.expand(B, -1)
        if ret is None:
            e = null
        else:
            r = torch.as_tensor(ret, device=z_last.device, dtype=z_last.dtype).expand(B)
            e = self.ret_embed(symlog(r)[:, None])
            if keep is not None:
                e = torch.where(keep[:, None], e, null)
        out = self.net(z_last + e).view(-1, 2, c.max_horizon_patches, c.action_dim)[:, :, :horizon]
        return out[:, 0], out[:, 1].clamp(-5.0, 1.0)
