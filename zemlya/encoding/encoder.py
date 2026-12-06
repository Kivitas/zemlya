"""The causal context/target encoder.

Tokens live on a (channel x patch) grid. Blocks alternate TimesFM-3-style:
  * causal temporal attention along patches (per channel), and
  * cross-series (variate) attention across channels at the same patch.
Channel tokens are pooled into one joint latent per patch for the predictor/heads.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ZemlyaConfig
from ..nn.attention import Block, Transformer, VariateBlock
from ..nn.layers import RMSNorm
from .normalize import Stats


class ContextEncoder(nn.Module):
    """Used online and (as an EMA copy) as the target encoder."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        d, P, C = cfg.d_model, cfg.patch_len, cfg.channels
        self.cfg = cfg
        self.embed = nn.Sequential(nn.Linear(2 * P, d), nn.SiLU(), nn.Linear(d, d))   # shared over channels
        self.chan_embed = nn.Parameter(torch.randn(C, d) * 0.02)
        # level/scale removed by instance-norm are fed back so absolute-level rewards stay predictable
        self.stat_embed = nn.Linear(2, d)
        self.blocks = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.n_kv_heads, cfg.ffn_mult, True, cfg.rope_base) for _ in range(cfg.n_layers))
        self.variate = nn.ModuleDict({
            str(i): VariateBlock(d, cfg.n_heads, cfg.n_kv_heads)
            for i in range(cfg.n_layers) if C > 1 and (i + 1) % cfg.variate_every == 0})
        self.norm = RMSNorm(d)
        self.apply(Transformer._init)
        for b in self.blocks:
            nn.init.normal_(b.attn.o.weight, std=0.02 / (2 * cfg.n_layers) ** 0.5)
            nn.init.normal_(b.ffn.w2.weight, std=0.02 / (2 * cfg.n_layers) ** 0.5)
        # action-in-context (opt-in): embedding of the (k*A) actions that produced each context patch, added to its token
        self.act_embed: Optional[nn.Module] = None
        if cfg.action_in_context:
            self.act_embed = nn.Sequential(nn.Linear(cfg.action_dim * cfg.actions_per_patch, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.normal_(self.act_embed[2].weight, std=0.02)
            nn.init.zeros_(self.act_embed[2].bias)

    def forward(self, patches: torch.Tensor, stats: Stats,
                patch_mask: Optional[torch.Tensor] = None, ctx_actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """patches:(B,C,N,2P) -> joint latent per patch (B,N,D).
        ctx_actions:(B,Nc,k*A), Nc <= N (action_in_context only): actions that produced patches 0..Nc-1; patches beyond Nc
        (the future part of a target-encoder pass) and calls without actions get no action embedding.
        patch_mask:(B,N) bool, True = valid patch. Padded patches are excluded as attention keys and
        their output latents are zeroed (so pooling/downstream consumers see no padded content)."""
        B, C, N, _ = patches.shape
        m, s = stats.mean.squeeze(1), stats.std.squeeze(1)                           # (B,C)
        feat = torch.stack([torch.sign(m) * torch.log1p(m.abs()), torch.log(s)], -1)  # (B,C,2)
        x = self.embed(patches) + self.stat_embed(feat).unsqueeze(2) + self.chan_embed[None, :, None]
        d = x.shape[-1]
        if self.act_embed is not None and ctx_actions is not None:
            ae = self.act_embed(ctx_actions.to(x.dtype))                              # (B,Nc,d)
            if ae.shape[1] < N:
                ae = torch.cat([ae, ae.new_zeros(B, N - ae.shape[1], d)], 1)
            x = x + ae[:, None]
        kpm = None if patch_mask is None else patch_mask.bool().repeat_interleave(C, dim=0)   # (B*C,N)
        for i, blk in enumerate(self.blocks):
            x = blk(x.reshape(B * C, N, d), kpm).reshape(B, C, N, d)
            if str(i) in self.variate:
                x = self.variate[str(i)](x)
        z = self.norm(x).mean(dim=1)
        if patch_mask is not None:
            z = z * patch_mask.unsqueeze(-1).to(z.dtype)
        return z
