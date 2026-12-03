"""Export / deployment helpers: half precision, compile fallback, int8, ONNX."""
from __future__ import annotations

import warnings

import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.export import (
    OnnxUnavailable,
    compile_for_inference,
    export_onnx,
    forecast_error,
    quantize_dynamic_int8,
    to_half,
)

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)
    return Zemlya(cfg).eval()


@pytest.fixture(scope="module")
def ctx():
    torch.manual_seed(1)
    return torch.randn(2, 128, 1).cumsum(1)


@pytest.mark.parametrize("dtype,rel", [(torch.bfloat16, 0.02), (torch.float16, 0.005)])
def test_half_close_to_fp32(model, ctx, dtype, rel):
    err = forecast_error(model, to_half(model, dtype), ctx, 128, dtype)
    print(f"{dtype} forecast error: {err}")
    assert err["rel_mean"] < rel   # mean |err| relative to the forecast scale


def test_export_for_inference_identical(model, ctx):
    assert model.ema is not None
    inf = model.export_for_inference()
    assert inf.ema is None and model.ema is not None
    assert torch.equal(model.forecast(ctx, 128), inf.forecast(ctx, 128))
    torch.manual_seed(3)
    a = model.decide(ctx, mode="policy")
    torch.manual_seed(3)
    b = inf.decide(ctx, mode="policy")
    assert torch.equal(a["action"], b["action"])


def test_int8_runs_and_close(model, ctx):
    q = quantize_dynamic_int8(model)
    err = forecast_error(model, q, ctx, 128)
    print(f"int8 forecast error: {err}")
    assert err["rel_mean"] < 0.05
    assert q.decide(ctx, mode="policy")["action"].shape == (2, 1)


def test_compile_fallback(model, ctx, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(torch, "compile", boom)
    with pytest.warns(RuntimeWarning):
        m = compile_for_inference(model)
    assert torch.equal(m.forecast(ctx, 128), model.forecast(ctx, 128))


def test_compile_matches_eager(model, ctx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = compile_for_inference(model)
        assert forecast_error(model, m, ctx[:1], 128)["max_abs"] < 1e-3


def test_onnx_export(model, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    try:
        r = export_onnx(model, str(tmp_path / "nano.onnx"), horizon_patches=4)
    except OnnxUnavailable as e:
        pytest.skip(str(e))
    sess = ort.InferenceSession(r["path"])
    c, a = r["example_inputs"]
    out = sess.run(None, {"context": c.numpy(), "actions": a.numpy()})[0]
    assert abs(out - r["reference"].numpy()).max() < 1e-3
