"""Deprecated import path (remove in 0.3): use ``zemlya.nn`` instead."""
from .nn.attention import _HAS_ENABLE_GQA, Attention, Block, Transformer, VariateBlock, _build_attn_mask
from .nn.layers import MLP, RMSNorm, SwiGLU, _cached_rope, apply_rope, rope_cos_sin

__all__ = ["Attention", "Block", "Transformer", "VariateBlock", "MLP", "RMSNorm", "SwiGLU", "_cached_rope",
           "_build_attn_mask", "_HAS_ENABLE_GQA", "apply_rope", "rope_cos_sin"]
