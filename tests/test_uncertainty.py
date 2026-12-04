"""Uncertainty signals for decide(mode='auto')."""
from __future__ import annotations

import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.planning.uncertainty import SIGNALS

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    m = Zemlya(ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)).eval()
    return m, torch.randn(4, 128, 1).cumsum(1)


def test_default_is_ensemble(setup):
    m, x = setup
    a = m.decide(x, mode="auto", uncertainty_threshold=-1.0, num_samples=8, iters=1,
                 generator=torch.Generator().manual_seed(0))
    b = m.decide(x, mode="auto", uncertainty="ensemble", uncertainty_threshold=-1.0, num_samples=8, iters=1,
                 generator=torch.Generator().manual_seed(0))
    assert torch.equal(a["plan"], b["plan"]) and a["searched"].all()


@pytest.mark.parametrize("name", [n for n in SIGNALS if n != "ensemble"])
def test_signals_select_rows(setup, name):
    m, x = setup
    kw = dict(mode="auto", uncertainty=name, num_samples=8, iters=1, horizon_patches=2)
    none = m.decide(x, uncertainty_threshold=float("inf"), **kw)
    allr = m.decide(x, uncertainty_threshold=-1.0, **kw)
    sig = none["selection_signal"]
    assert sig.shape == (4,) and torch.isfinite(sig).all() and (sig >= 0).all()
    assert not none["searched"].any() and allr["searched"].all()
    thr = sig.median().item()
    part = m.decide(x, uncertainty_threshold=thr, **kw)
    assert part["searched"].sum() < 4


def test_unknown_signal(setup):
    m, x = setup
    with pytest.raises(AssertionError):
        m.decide(x, mode="auto", uncertainty="nope", uncertainty_threshold=0.0)
