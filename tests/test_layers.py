import pytest
import torch
import torch.nn.functional as F

from zemlya.layers import Attention, _cached_rope, apply_rope, rope_cos_sin


def reference_attention(attn: Attention, x: torch.Tensor) -> torch.Tensor:
    """Plain GQA attention written out with repeat_interleave, using the module's weights.
    RoPE tables come straight from rope_cos_sin (no cache) so the reference is independent."""
    B, T, _ = x.shape
    q = attn.q(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    if attn.use_rope:
        cos, sin = rope_cos_sin(T, attn.head_dim, attn.rope_base, x.device, q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    rep = attn.n_heads // attn.n_kv_heads
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=attn.causal)
    return attn.o(out.transpose(1, 2).reshape(B, T, -1))


@pytest.fixture
def fresh_attn_and_input():
    def make(causal: bool):
        torch.manual_seed(0)
        attn = Attention(dim=64, n_heads=8, n_kv_heads=2, causal=causal, rope_base=10000.0)
        x = torch.randn(3, 17, 64, generator=torch.Generator().manual_seed(1))
        return attn, x
    return make


@pytest.mark.parametrize("causal", [True, False])
def test_gqa_matches_repeat_interleave_reference(fresh_attn_and_input, causal):
    attn, x = fresh_attn_and_input(causal)
    attn.eval()
    with torch.no_grad():
        got = attn(x)
        want = reference_attention(attn, x)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)


@pytest.mark.parametrize("causal", [True, False])
def test_gqa_matches_reference_with_grad(fresh_attn_and_input, causal):
    attn, x = fresh_attn_and_input(causal)
    x_a = x.clone().requires_grad_(True)
    x_b = x.clone().requires_grad_(True)
    attn(x_a).sum().backward()
    grads_got = attn.k.weight.grad, x_a.grad
    attn.zero_grad(set_to_none=True)
    reference_attention(attn, x_b).sum().backward()
    grads_want = attn.k.weight.grad, x_b.grad
    for g, w in zip(grads_got, grads_want):
        torch.testing.assert_close(g, w, atol=1e-6, rtol=0)


def test_rope_cache_returns_same_tables_and_is_reused():
    _cached_rope.cache_clear()
    a = _cached_rope(24, 16, 10000.0, torch.device("cpu"), torch.float32, False)
    b = _cached_rope(24, 16, 10000.0, torch.device("cpu"), torch.float32, False)
    assert a[0] is b[0] and a[1] is b[1]
    c = rope_cos_sin(24, 16, 10000.0, torch.device("cpu"), torch.float32)
    torch.testing.assert_close(a[0], c[0], atol=0, rtol=0)
    torch.testing.assert_close(a[1], c[1], atol=0, rtol=0)


def test_attention_works_across_sequence_lengths():
    torch.manual_seed(0)
    attn = Attention(dim=64, n_heads=8, n_kv_heads=2, causal=True, rope_base=10000.0)
    for T in (5, 16, 5):
        x = torch.randn(2, T, 64)
        torch.testing.assert_close(attn(x), reference_attention(attn, x), atol=1e-6, rtol=0)
