import pytest
import torch

from benchmarks.context_study import forecast_channels, ntk_base, set_rope_base, window_context
from zemlya.config import ZemlyaConfig
from zemlya.model import Zemlya


def test_window_context_clamps_to_whole_patches():
    x = torch.arange(200.0).view(1, 200, 1)
    assert window_context(x, 128).shape[1] == 128
    assert torch.equal(window_context(x, 128), x[:, -128:])
    assert window_context(x, 100).shape[1] == 96          # rounded down to a multiple of the patch length
    assert window_context(x, 512) is x                    # shorter than the limit: unchanged


def test_ntk_base_identity_and_growth():
    assert ntk_base(10000.0, 64, 1.0) == pytest.approx(10000.0)
    assert ntk_base(10000.0, 64, 4.0) > 4 * 10000.0 > 10000.0


@pytest.fixture(scope="module")
def model():
    cfg = ZemlyaConfig.preset("nano", channels=3, context_len=64, n_layers=2)
    return Zemlya(cfg).eval()


def test_set_rope_base_roundtrip_and_effect(model):
    x = torch.randn(2, 96, 3)
    ref = model.forecast(x, 32)
    old = set_rope_base(model, 1e6)
    assert old == model.cfg.rope_base
    changed = model.forecast(x, 32)
    set_rope_base(model, old)
    assert not torch.allclose(ref, changed)
    assert torch.equal(ref, model.forecast(x, 32))        # restored exactly


def test_forecast_channels_identity_and_shapes(model):
    x = torch.randn(2, 64, 3)
    assert torch.equal(forecast_channels(model, x, 32), model.forecast(x, 32))
    for cp in (1, 2, 5):
        q = forecast_channels(model, torch.randn(2, 64, cp), 32)
        assert q.shape == (2, 32, cp, len(model.cfg.quantiles))
    q = forecast_channels(model, x, 32, order=[2, 0, 1])
    assert q.shape == (2, 32, 3, len(model.cfg.quantiles))


def test_raw_model_rejects_other_channel_count(model):
    with pytest.raises(Exception):
        model.forecast(torch.randn(2, 64, 2), 32)         # chan_embed is (C, d): C'=2 cannot broadcast against C=3
