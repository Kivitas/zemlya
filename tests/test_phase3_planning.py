"""Phase 3 planner options and long-horizon rollout."""
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.world.rollout import forecast_long, rollout_latents, score_long


def _setup(A=2):
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=64, max_horizon_patches=2, channels=1, action_dim=A)
    return Zemlya(cfg).eval(), cfg, torch.randn(2, 64, 1)


def _plan(m, ctx, **kw):
    g = torch.Generator().manual_seed(5)
    return m.decide(ctx, mode="plan", horizon_patches=2, num_samples=8, iters=2, generator=g, **kw)


def test_defaults_unchanged():
    m, _, ctx = _setup()
    a = _plan(m, ctx)
    b = _plan(m, ctx, policy_samples=0, std_decay=1.0, grad_steps=0, elite_weighting="mean")
    assert torch.equal(a["plan"], b["plan"]) and torch.equal(a["score"], b["score"])


def test_options_run_and_bounds():
    m, cfg, ctx = _setup()
    base = _plan(m, ctx)
    for kw in (dict(policy_samples=3), dict(std_decay=0.7), dict(elite_weighting="softmax", temperature=0.5)):
        o = _plan(m, ctx, **kw)
        assert torch.isfinite(o["plan"]).all() and o["plan"].shape == base["plan"].shape
        assert o["plan"].min() >= cfg.action_low and o["plan"].max() <= cfg.action_high


def test_grad_refine_not_worse():
    m, cfg, ctx = _setup()
    base = _plan(m, ctx)
    ref = _plan(m, ctx, grad_steps=4, grad_lr=0.1)
    assert (ref["score"] >= base["score"] - 1e-6).all()
    assert ref["plan"].min() >= cfg.action_low and ref["plan"].max() <= cfg.action_high
    alone = m.decide(ctx, mode="plan", horizon_patches=2, iters=0, grad_steps=3)
    z, _, pm = m.encode(ctx, None, return_mask=True)
    s0 = m.score(z, m.policy_head(z[:, -1], 2, None)[0].clamp(cfg.action_low, cfg.action_high), ctx_mask=pm)
    assert (alone["score"] >= s0 - 1e-6).all()


def test_rollout():
    m, cfg, ctx = _setup()
    z, stats, pm = m.encode(ctx, None, return_mask=True)
    a = torch.randn(2, 2, cfg.action_dim)
    assert torch.equal(rollout_latents(m, z, a), m.imagine(z, a))
    a5 = torch.randn(2, 5, cfg.action_dim)
    with torch.no_grad():
        zl = rollout_latents(m, z, a5)
        assert zl.shape == (2, 5, cfg.d_model) and torch.isfinite(zl).all()
        assert torch.equal(zl[:, :2], m.imagine(z, a5[:, :2]))
        f = forecast_long(m, ctx, 5 * cfg.patch_len - 3, actions=a5)
        assert f.shape[:3] == (2, 5 * cfg.patch_len - 3, 1) and torch.isfinite(f).all()
        assert torch.allclose(forecast_long(m, ctx, 2 * cfg.patch_len, actions=a), m.forecast(ctx, 2 * cfg.patch_len, actions=a))
        s = score_long(m, z, a5)
        assert s.shape == (2,) and torch.isfinite(s).all()
