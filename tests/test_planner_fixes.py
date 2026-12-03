"""Default-off planner options: trust region, policy prior, value weight, safe-improvement fallback."""
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.planning.score import score


def _setup():
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=64, max_horizon_patches=2, channels=1, action_dim=2)
    return Zemlya(cfg).eval(), cfg, torch.randn(3, 64, 1)


def _plan(m, ctx, **kw):
    g = torch.Generator().manual_seed(5)
    return m.decide(ctx, mode="plan", horizon_patches=2, num_samples=8, iters=2, generator=g, **kw)


def test_new_defaults_unchanged():
    m, _, ctx = _setup()
    a = _plan(m, ctx)
    b = _plan(m, ctx, value_weight=1.0, policy_prior_weight=0.0, max_deviation=None, safe_margin=None)
    assert torch.equal(a["plan"], b["plan"]) and torch.equal(a["score"], b["score"])


def test_max_deviation_is_hard_trust_region():
    m, cfg, ctx = _setup()
    pol = m.decide(ctx, mode="policy", horizon_patches=2)["plan"]
    for kw in (dict(), dict(grad_steps=3, grad_lr=0.5), dict(policy_samples=3)):
        o = _plan(m, ctx, max_deviation=0.05, **kw)
        assert (o["plan"] - pol).abs().max() <= 0.05 + 1e-6, kw
        assert o["plan"].min() >= cfg.action_low and o["plan"].max() <= cfg.action_high


def test_huge_prior_weight_stays_near_policy():
    m, _, ctx = _setup()
    pol = m.decide(ctx, mode="policy", horizon_patches=2)["plan"]
    free = _plan(m, ctx)["plan"]
    tied = _plan(m, ctx, policy_prior_weight=1e6)["plan"]
    assert (tied - pol).abs().mean() <= (free - pol).abs().mean() + 1e-6


def test_safe_margin_falls_back_to_policy():
    m, _, ctx = _setup()
    pol = m.decide(ctx, mode="policy", horizon_patches=2)["plan"]
    o = _plan(m, ctx, safe_margin=1e9)
    assert torch.equal(o["plan"], pol)
    o0 = _plan(m, ctx, safe_margin=-1e9)  # never falls back
    assert torch.equal(o0["plan"], _plan(m, ctx)["plan"])
    # the returned score is never below the policy plan's score under safe mode
    z, _, pm = m.encode(ctx, None, return_mask=True)
    s_pol = score(m, z, pol, ctx_mask=pm)
    assert (_plan(m, ctx, safe_margin=0.0)["score"] >= s_pol - 1e-5).all()


def test_value_weight_zero_is_reward_only():
    m, _, ctx = _setup()
    z, _, pm = m.encode(ctx, None, return_mask=True)
    a = torch.rand(3, 2, 2) * 2 - 1
    full, nov = score(m, z, a, ctx_mask=pm), score(m, z, a, ctx_mask=pm, value_weight=0.0)
    assert torch.isfinite(nov).all() and not torch.equal(full, nov)
    assert torch.equal(full, score(m, z, a, ctx_mask=pm, value_weight=1.0))
