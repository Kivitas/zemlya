"""Phase 3c: attention-pooled / FiLM policy head and long-horizon public API."""
from __future__ import annotations

import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset


def _cfg(**kw):
    return ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, **kw)


def _batch(cfg, B=3, H=4):
    ds = SyntheticControlDataset(B, cfg.context_len, H, cfg.patch_len, cfg.channels, cfg.action_dim, seed=1)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


def test_defaults_have_no_extra_params():
    m = Zemlya(_cfg())
    assert m.policy_head.pool is None and m.policy_head.film is None
    assert not any("pool" in k or "film" in k for k in m.policy_head.state_dict())


def test_attn_starts_equal_to_last_and_grads_flow():
    torch.manual_seed(0)
    base = Zemlya(_cfg()).eval()
    torch.manual_seed(0)
    m = Zemlya(_cfg(policy_pool="attn", policy_film=True)).eval()
    # copy the shared policy weights; the new modules are zero-init residual / FiLM
    m.policy_head.load_state_dict(base.policy_head.state_dict(), strict=False)
    z = torch.randn(2, 4, m.cfg.d_model)
    a, _ = base.policy_head(z, 3, None)   # FiLM ignores the return at init (null embed is zeros)
    b, _ = m.policy_head(z, 3, 1.0)
    assert torch.allclose(a, b, atol=1e-6)
    m.train()
    loss, mets = m(_batch(m.cfg))
    loss.backward()
    ph = m.policy_head
    assert ph.pool[0].out.weight.grad is not None and ph.film.weight.grad is not None
    # zero-init output projection: its own grad is non-zero (the downstream grads wake up on the next step)
    assert ph.pool[0].out.weight.grad.abs().sum() > 0 or ph.film.weight.grad.abs().sum() > 0
    assert torch.isfinite(loss)


def test_attn_mask_and_2d_input():
    m = Zemlya(_cfg(policy_pool="attn", policy_attn_layers=2)).eval()
    with torch.no_grad():
        for p in m.policy_head.pool.parameters():
            p.normal_(0, 0.1)
    z = torch.randn(2, 4, m.cfg.d_model)
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.bool)
    a, _ = m.policy_head(z, 2, None, None, mask)
    z2 = z.clone()
    z2[1, :2] = 99.0                                    # masked latents must not matter
    b, _ = m.policy_head(z2, 2, None, None, mask)
    assert torch.allclose(a, b, atol=1e-5)
    c, _ = m.policy_head(z[:, -1], 2, None)             # (B,D) input still works
    assert c.shape == a.shape


def test_attn_param_overhead_small():
    base = Zemlya(ZemlyaConfig.preset("nano")).param_counts()["deployable"]
    m = Zemlya(ZemlyaConfig.preset("nano", policy_pool="attn", policy_film=True)).param_counts()["deployable"]
    assert 0 < m - base < 0.2 * base


def test_decide_with_attn_policy():
    m = Zemlya(_cfg(policy_pool="attn", policy_film=True)).eval()
    ctx = torch.randn(2, 128, 1)
    out = m.decide(ctx, mode="policy", horizon_patches=2)
    assert torch.isfinite(out["action"]).all()


def test_forecast_long():
    cfg = _cfg()
    m = Zemlya(cfg).eval()
    ctx = torch.randn(2, 128, 1)
    cap = cfg.max_horizon_patches * cfg.patch_len
    q = m.forecast(ctx, cap)
    assert q.shape == (2, cap, 1, len(cfg.quantiles))
    long = m.forecast_long(ctx, cap + 40)
    assert long.shape == (2, cap + 40, 1, len(cfg.quantiles)) and torch.isfinite(long).all()
    assert torch.equal(m.forecast(ctx, cap + 40), long)
    # first cap steps of a long forecast equal the within-cap forecast (first chunk is the same call)
    assert torch.allclose(long[:, :cap], q, atol=1e-4, rtol=1e-4)


def test_score_long_flag():
    cfg = _cfg()
    m = Zemlya(cfg).eval()
    z, _, pm = m.encode(torch.randn(2, 128, 1), None, return_mask=True)
    a = torch.zeros(2, 6, cfg.action_dim)
    s = m.score(z, a, long=True, ctx_mask=pm)
    assert s.shape == (2,) and torch.isfinite(s).all()
    a4 = a[:, :4]
    assert torch.equal(m.score(z, a4, ctx_mask=pm), m.score(z, a4, long=True, ctx_mask=pm))
