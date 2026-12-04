"""Action-conditioned latent predictor (the 'P' in JEPA).

Takes context latents + a candidate action per future patch and predicts the *latent* of every
future patch in one parallel pass -- no autoregressive pixel/value decoding, which is what keeps
planning cheap enough for small models.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ZemlyaConfig
from ..nn.attention import Transformer
from .actions import fold


class LatentPredictor(nn.Module):
    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        d, dp, A = cfg.d_model, cfg.pred_d_model, cfg.action_dim * cfg.actions_per_patch   # k actions/patch, flattened
        self.in_proj = nn.Linear(d, dp)
        self.query = nn.Parameter(torch.randn(cfg.max_horizon_patches, dp) * 0.02)
        self.action_mlp = nn.Sequential(nn.Linear(A, dp), nn.SiLU(), nn.Linear(dp, dp))
        self.backbone = Transformer(dp, cfg.pred_layers, cfg.pred_heads, cfg.pred_kv_heads,
                                    cfg.ffn_mult, causal=False, rope_base=cfg.rope_base)
        self.out_proj = nn.Linear(dp, d)
        # Created last and only when enabled, so the default model's parameter init (RNG stream) is untouched.
        self.film: Optional[nn.ModuleList] = None
        if cfg.action_cond in ("film", "film_token"):
            rng = torch.get_rng_state()      # zero-init below draws nothing useful: leave the RNG stream untouched
            self.film = nn.ModuleList(nn.Linear(dp, 2 * dp) for _ in range(cfg.pred_layers))
            torch.set_rng_state(rng)
            for f in self.film:          # zero-init: starts as the action-agnostic predictor
                nn.init.zeros_(f.weight)
                nn.init.zeros_(f.bias)

    def forward(self, z_ctx: torch.Tensor, actions: torch.Tensor,
                ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """z_ctx:(B,N,D)  actions:(B,H*k,A) (k = cfg.actions_per_patch)  ctx_mask:(B,N) bool, True = valid context latent
        -> predicted future latents (B,H,D). Padded context latents are not attended to."""
        actions = fold(actions, self.cfg.actions_per_patch)            # (B,H,k*A)
        B, H, _ = actions.shape
        assert H <= self.cfg.max_horizon_patches
        ctx = self.in_proj(z_ctx)
        a_emb = self.action_mlp(actions)
        q = self.query[:H].unsqueeze(0).expand(B, -1, -1)
        if self.film is None or self.cfg.action_cond == "film_token":
            q = q + a_emb
        kpm = None
        if ctx_mask is not None:
            kpm = torch.cat([ctx_mask.bool(), torch.ones(B, H, dtype=torch.bool, device=ctx_mask.device)], 1)
        x = torch.cat([ctx, q], dim=1)
        if self.film is None:
            h = self.backbone(x, kpm)
        else:
            # per-layer adaLN-style modulation of the future-token positions only, before every block
            for blk, film in zip(self.backbone.blocks, self.film):
                scale, shift = film(a_emb).chunk(2, dim=-1)
                x = torch.cat([x[:, :-H], x[:, -H:] * (1 + scale) + shift], dim=1)
                x = blk(x, kpm)
            h = self.backbone.norm(x)
        return self.out_proj(h[:, -H:])
