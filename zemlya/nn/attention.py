"""Grouped-query attention and the transformer blocks built on it."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, SwiGLU, _cached_rope, apply_rope

# SDPA gained native grouped-query support (`enable_gqa=`) in torch 2.5; older builds fall back to expand+reshape.
_TORCH_MM = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
_HAS_ENABLE_GQA = _TORCH_MM >= (2, 5)


def _build_attn_mask(key_valid: torch.Tensor, causal: bool) -> torch.Tensor:
    """(B,T) bool valid-keys -> (B,1,T,T) bool attention mask (True = may attend), optionally causal.
    The diagonal is always kept so fully-masked (padded) query rows attend to themselves, never NaN."""
    B, T = key_valid.shape
    allow = key_valid.bool()[:, None, None, :].expand(B, 1, T, T)
    if causal:
        allow = allow & torch.ones(T, T, dtype=torch.bool, device=key_valid.device).tril()
    return allow | torch.eye(T, dtype=torch.bool, device=key_valid.device)


class Attention(nn.Module):
    """Multi-head attention with GQA + RoPE. `causal=False` for the predictor."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, causal: bool, rope_base: float,
                 use_rope: bool = True):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.causal, self.rope_base = n_heads, n_kv_heads, causal, rope_base
        self.use_rope = use_rope
        self.head_dim = dim // n_heads
        self.q = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """key_padding_mask:(B,T) bool, True = valid key. None keeps the unmasked fast path."""
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            cos, sin = _cached_rope(T, self.head_dim, self.rope_base, x.device, q.dtype,
                                    torch.is_inference_mode_enabled())
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        gqa = self.n_kv_heads != self.n_heads
        attn_kw = {"is_causal": self.causal}
        if key_padding_mask is not None:
            attn_kw = {"attn_mask": _build_attn_mask(key_padding_mask, self.causal)}
        if gqa and _HAS_ENABLE_GQA:
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **attn_kw)
        else:
            if gqa:
                # query head h reads kv head h // rep (same mapping as repeat_interleave)
                rep = self.n_heads // self.n_kv_heads
                B_, _, _, D_ = k.shape
                k = k.unsqueeze(2).expand(B_, self.n_kv_heads, rep, T, D_).reshape(B_, self.n_heads, T, D_)
                v = v.unsqueeze(2).expand(B_, self.n_kv_heads, rep, T, D_).reshape(B_, self.n_heads, T, D_)
            out = F.scaled_dot_product_attention(q, k, v, **attn_kw)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, ffn_mult, causal, rope_base):
        super().__init__()
        self.n1, self.n2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = Attention(dim, n_heads, n_kv_heads, causal, rope_base)
        self.ffn = SwiGLU(dim, ffn_mult)

    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None):
        x = x + self.attn(self.n1(x), key_padding_mask)
        return x + self.ffn(self.n2(x))


class Transformer(nn.Module):
    def __init__(self, dim, n_layers, n_heads, n_kv_heads, ffn_mult, causal, rope_base):
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(dim, n_heads, n_kv_heads, ffn_mult, causal, rope_base) for _ in range(n_layers)
        )
        self.norm = RMSNorm(dim)
        self.apply(self._init)
        # depth-scaled init on residual output projections
        for b in self.blocks:
            nn.init.normal_(b.attn.o.weight, std=0.02 / (2 * n_layers) ** 0.5)
            nn.init.normal_(b.ffn.w2.weight, std=0.02 / (2 * n_layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None):
        for b in self.blocks:
            x = b(x, key_padding_mask)
        return self.norm(x)


class VariateBlock(nn.Module):
    """Cross-series attention at a fixed time step (TimesFM-3 style). Channels are an unordered
    set, so no positional encoding; attention-only (no FFN) to stay cheap."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, n_kv_heads, causal=False, rope_base=1.0, use_rope=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, N, D)
        B, C, N, D = x.shape
        y = x.permute(0, 2, 1, 3).reshape(B * N, C, D)
        y = y + self.attn(self.norm(y))
        return y.reshape(B, N, C, D).permute(0, 2, 1, 3)
