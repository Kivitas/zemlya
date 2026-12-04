"""Return-conditioned amortized policy head."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ZemlyaConfig
from ..nn.layers import MLP, RMSNorm
from ..objectives.rl import symlog


class _QueryPool(nn.Module):
    """One learned-query cross-attention layer: h (B,D) attends over latents z (B,N,D); zero-init output
    projection, so ``h`` passes through unchanged at initialization."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dh = n_heads, d // n_heads
        self.norm_q, self.norm_kv = RMSNorm(d), RMSNorm(d)
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h: torch.Tensor, z: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, D = z.shape
        q = self.q(self.norm_q(h) + self.query).view(B, self.h, 1, self.dh)
        k, v = self.kv(self.norm_kv(z)).view(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        am = None
        if mask is not None:
            am = mask.bool()[:, None, None, :]
            am = am | ~am.any(-1, keepdim=True)          # a fully-masked row attends everywhere (no NaN)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=am).reshape(B, D)
        return h + self.out(o)


class PolicyHead(nn.Module):
    """Amortized, return-conditioned behavior policy (WHAM's 'policy mode' + Decision-Transformer
    style hindsight conditioning). Context latents (+ desired return) -> Gaussian per action (k per patch, ``cfg.actions_per_patch``).

    ``cfg.policy_pool``: "last" reads only the last context latent; "attn" pools all context latents with
    learned-query cross-attention (zero-init residual onto the last latent). ``cfg.policy_film``: condition
    on the return with a zero-init FiLM instead of adding its embedding to the latent."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        self.ret_embed = nn.Linear(1, cfg.d_model)
        self.null = nn.Parameter(torch.zeros(cfg.d_model))
        self.net = MLP(cfg.d_model, cfg.head_hidden, 2 * cfg.max_horizon_patches * cfg.actions_per_patch * cfg.action_dim)
        self.pool = None
        self.film = None
        if cfg.policy_pool == "attn":
            nh = next(h for h in (cfg.n_heads, 4, 2, 1) if cfg.d_model % h == 0)
            self.pool = nn.ModuleList(_QueryPool(cfg.d_model, nh) for _ in range(cfg.policy_attn_layers))
        if cfg.policy_film:
            self.film = nn.Linear(cfg.d_model, 2 * cfg.d_model)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, z: torch.Tensor, horizon: int, ret=None, keep=None, ctx_mask=None):
        """z: (B,N,D) context latents (or (B,D) = just the last latent). ret: None | float | (B,) desired
        discounted return (real units); keep:(B,) bool mask of which rows use the return (others use the
        null token) -- conditioning dropout. ctx_mask: optional (B,N) bool patch validity (attn pooling)."""
        c = self.cfg
        if z.dim() == 2:
            z_last, z_all, ctx_mask = z, z[:, None], None
        else:
            z_last, z_all = z[:, -1], z
        B = z_last.shape[0]
        null = self.null.expand(B, -1)
        if ret is None:
            e = null
        else:
            r = torch.as_tensor(ret, device=z_last.device, dtype=z_last.dtype).expand(B)
            e = self.ret_embed(symlog(r)[:, None])
            if keep is not None:
                e = torch.where(keep[:, None], e, null)
        h = z_last
        if self.pool is not None:
            for layer in self.pool:
                h = layer(h, z_all, ctx_mask)
        if self.film is not None:
            g, b = self.film(e).chunk(2, -1)
            h = h * (1 + g) + b
        else:
            h = h + e
        k = c.actions_per_patch                  # (B, horizon*k, A): k sub-step actions per patch
        out = self.net(h).view(-1, 2, c.max_horizon_patches * k, c.action_dim)[:, :, :horizon * k]
        return out[:, 0], out[:, 1].clamp(-5.0, 1.0)
