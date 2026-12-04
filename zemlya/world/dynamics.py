"""Step-wise latent dynamics ``z_h = f(z_{h-1}, a_h, history)`` (RSSM-like, but deterministic and in latent space).

Same interface as :class:`LatentPredictor` (``(B,N,D), (B,H,A) -> (B,H,D)``) so ``imagine``/``score``/``forecast``/``plan``
work unchanged. The difference is the computation: future latents are produced one step at a time, each step seeing
the previous *predicted* latent and the action of that step through a causal transformer over
``[context latents | step tokens]``. A step token is ``Linear([z_{h-1}, action_emb(a_h)])`` and every block is FiLM-modulated by
``action_emb(a_h)`` on the step tokens, so the action cannot be ignored by one-shot parallel prediction of all patches.
The output is a residual: ``z_h = z_{h-1} + out(h)``.

``forward``  free-running (feeds its own predictions back; this is what planning uses)
``teacher_forced``  one parallel causal pass with the *given* previous latents (EMA targets during training)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ZemlyaConfig
from ..nn.attention import Transformer
from .actions import fold


class LatentDynamics(nn.Module):
    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        d, dp, A = cfg.d_model, cfg.pred_d_model, cfg.action_dim * cfg.actions_per_patch   # k actions/patch, flattened
        self.ctx_proj = nn.Linear(d, dp)
        self.action_mlp = nn.Sequential(nn.Linear(A, dp), nn.SiLU(), nn.Linear(dp, dp))
        self.step_proj = nn.Linear(d + dp, dp)                  # concat [z_prev, action embedding]
        self.backbone = Transformer(dp, cfg.pred_layers, cfg.pred_heads, cfg.pred_kv_heads,
                                    cfg.ffn_mult, causal=True, rope_base=cfg.rope_base)
        self.out_proj = nn.Linear(dp, d)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.film = nn.ModuleList(nn.Linear(dp, 2 * dp) for _ in range(cfg.pred_layers))
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def _steps(self, ctx_tok: torch.Tensor, kpm: Optional[torch.Tensor], prev: torch.Tensor,
               actions: torch.Tensor) -> torch.Tensor:
        """ctx_tok (B,N,dp), prev (B,S,D) previous latent per step, actions (B,S,A) -> predictions (B,S,D)."""
        S = actions.shape[1]
        a_emb = self.action_mlp(actions)
        x = torch.cat([ctx_tok, self.step_proj(torch.cat([prev, a_emb], -1))], 1)
        if kpm is not None:
            kpm = torch.cat([kpm, torch.ones(x.shape[0], S, dtype=torch.bool, device=x.device)], 1)
        for blk, film in zip(self.backbone.blocks, self.film):
            scale, shift = film(a_emb).chunk(2, dim=-1)
            x = torch.cat([x[:, :-S], x[:, -S:] * (1 + scale) + shift], 1)
            x = blk(x, kpm)
        h = self.backbone.norm(x)[:, -S:]
        return prev + self.out_proj(h)

    def _ctx(self, z_ctx: torch.Tensor, ctx_mask: Optional[torch.Tensor]):
        return self.ctx_proj(z_ctx), (None if ctx_mask is None else ctx_mask.bool())

    def forward(self, z_ctx: torch.Tensor, actions: torch.Tensor,
                ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Free-running rollout: (B,N,D),(B,H*k,A) -> (B,H,D). Any H (positions are rotary)."""
        actions = fold(actions, self.cfg.actions_per_patch)
        ctx_tok, kpm = self._ctx(z_ctx, ctx_mask)
        prevs = [z_ctx[:, -1]]
        for h in range(actions.shape[1]):
            p = self._steps(ctx_tok, kpm, torch.stack(prevs, 1), actions[:, :h + 1])[:, -1]
            prevs.append(p)
        return torch.stack(prevs[1:], 1)

    def teacher_forced(self, z_ctx: torch.Tensor, actions: torch.Tensor, z_prev_targets: torch.Tensor,
                       ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One parallel pass. ``z_prev_targets`` (B,H-1,D) are the true latents of steps 0..H-2; step 0 uses the last
        context latent. Returns the next-latent predictions (B,H,D)."""
        actions = fold(actions, self.cfg.actions_per_patch)
        ctx_tok, kpm = self._ctx(z_ctx, ctx_mask)
        prev = torch.cat([z_ctx[:, -1:], z_prev_targets], 1)
        return self._steps(ctx_tok, kpm, prev, actions)
