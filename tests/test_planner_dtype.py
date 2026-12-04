"""Planner / act / decide on half-precision models converted by zemlya.export.to_half."""
from __future__ import annotations

import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.export import to_half

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)
    m = Zemlya(cfg).eval()
    return m, torch.randn(3, 128, 1).cumsum(1)


def _plan(m, x, **kw):
    g = torch.Generator().manual_seed(5)
    return m.decide(x, mode="plan", num_samples=32, iters=2, generator=g, **kw)


@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 0.25), (torch.float16, 0.05)])
def test_half_plan_decide(setup, dtype, tol):
    m, x = setup
    ref = _plan(m, x)
    h = to_half(m, dtype)
    for xx in (x, x.to(dtype)):                       # fp32 or model-dtype context both work
        out = _plan(h, xx)
        assert out["action"].dtype == torch.float32
        for k in ("plan", "score", "uncertainty"):
            assert torch.isfinite(out[k]).all(), k
        lo, hi = m.cfg.action_low, m.cfg.action_high
        assert out["plan"].min() >= lo and out["plan"].max() <= hi
    scale = ref["score"].abs().mean().clamp_min(1e-3)
    assert ((out["score"] - ref["score"]).abs().mean() / scale) < tol    # score within tolerance
    pol = h.decide(x.to(dtype), mode="policy")
    assert torch.isfinite(pol["plan"]).all()
    auto = h.decide(x.to(dtype), mode="auto", uncertainty_threshold=-1.0, num_samples=16, iters=1)
    assert auto["searched"].all() and torch.isfinite(auto["plan"]).all()


def test_half_gradient_refine(setup):
    m, x = setup
    h = to_half(m, torch.bfloat16)
    out = h.decide(x.bfloat16(), mode="plan", num_samples=16, iters=1, grad_steps=2, policy_samples=4)
    assert torch.isfinite(out["plan"]).all()
